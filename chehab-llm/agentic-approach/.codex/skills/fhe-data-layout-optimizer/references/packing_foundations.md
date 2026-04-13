# FHE Data Layout Optimization Reference for VecLang

## Scope: Spatial Arrangement · Channel Arrangement · Replication · Gap/Interleaving

---

## Preamble: Purpose and Scope

This document is a reference for a **code agent** that analyzes VecLang IR expressions and selects the best **data layout strategy** to apply before further optimization passes.

### What this document covers

- How to detect the current layout of a VecLang expression
- How to recognize layout problems (wasted slots, misaligned channels, unnecessary gaps)
- Which layout transformation to apply, described as a rewrite of the `(Vec ...)` packing

### What this document does NOT cover

- Rotation count reduction (separate optimization pass)
- Noise budget / multiplicative depth management (separate pass)
- Scheduling or operation fusion (separate pass)

### The four layout dimensions targeted

| Dimension                     | Question it answers                                                           |
| ----------------------------- | ----------------------------------------------------------------------------- |
| **Spatial arrangement** | In what order do pixel / feature-map positions appear inside the slot vector? |
| **Channel arrangement** | Where do different channels reside — contiguous, interleaved, or separated?  |
| **Replication**         | How many redundant copies of the same value are present, and where?           |
| **Gap / Interleaving**  | Which slots are intentionally empty or spaced, and why?                       |

Every layout decision must be expressed as a concrete rewrite of the `(Vec e0 e1 ... en)` packing expression. All other VecLang operators are downstream of the layout choice.

---

## Section 1: VecLang Layout Primitives

The only VecLang construct that **defines** a data layout is:

```lisp
(Vec e0 e1 e2 ... en)
```

The position of a symbol `in_r_c` or `cN` inside `Vec` IS the layout. Changing which symbol goes in which lane IS a layout transformation.

### Notation used in this document

- `in_r_c` — input value at row `r`, column `c` (spatial element)
- `in_r_c_ch` — input value at row `r`, column `c`, channel `ch`
- `0` — a literal zero (gap / padding slot)
- `*x` — a replicated copy of value `x` (same value, different slot)
- `?` — a slot whose value is valid but will not be read (dead / nonzero bubble)

### Slot validity states (agent must track these)

| State          | Symbol used in Vec | Meaning                                         |
| -------------- | ------------------ | ----------------------------------------------- |
| `LIVE`       | `in_r_c`, `cN` | Valid data, will be consumed downstream         |
| `ZERO`       | `0`              | Padding zero — slot is empty by construction   |
| `DEAD`       | `?`              | Valid number but not needed in final output     |
| `REPLICATED` | `*x`             | Copy of a live value; redundant but intentional |

The agent must maintain a slot-validity map for every `Vec` expression and update it through operations. Layout decisions are made based on this map.

---

## Section 2: Layout Problem Detection

Before selecting a strategy, the agent must **diagnose** the layout. Apply these checks in order:

### Check 1 — Slot Utilization

Count `LIVE` slots. If `LIVE / total_slots < 0.5`, the layout is **underutilized**. → Candidates: L4 (Gap Elimination), L5 (Compaction), L6 (Zero-Bubble Fill)

### Check 2 — Spatial Order

Are spatially adjacent pixels in adjacent slots?

- Row-major: `in_0_0, in_0_1, in_0_2, ...` → adjacent pixels are neighbors ✓
- Column-major: `in_0_0, in_1_0, in_2_0, ...` → adjacent rows are neighbors ✓
- Scrambled: no predictable adjacency → spatial mismatch, likely caused by a prior stride or reshape

→ If a convolution follows and spatial neighbors must be aligned: apply L1 or L2

### Check 3 — Channel Placement

Are values from different channels mixed or separated?

- **Contiguous channels**: `[ch0_px0, ch0_px1, ch1_px0, ch1_px1]` — each channel occupies a block
- **Interleaved channels**: `[ch0_px0, ch1_px0, ch0_px1, ch1_px1]` — channels alternate per pixel
- **Separated channels**: different channels are in entirely separate `Vec` expressions (different ciphertexts)

→ If a cross-channel operation (sum over channels) follows: apply L3

### Check 4 — Replication

Are any values repeated across slots without a clear purpose?

- Intentional replication: for broadcasting a weight or enabling a log-step accumulation → L7
- Accidental replication: left over from a prior operation, consuming slots with no benefit → remove

### Check 5 — Gaps from Stride

After a strided operation, are there regular zero slots at stride intervals?

- Pattern: `[v, 0, v, 0, v, 0, ...]` with period = stride value → Apply L5 (stride gap compaction) or L6 (fill with other data)

---

## Section 3: Layout Strategy Catalogue

Each entry has:

- **Definition**: what the layout looks like and why it is used
- **Trigger**: the pattern in the current `Vec` that calls for this layout
- **Effect on the four dimensions**: how each of spatial / channel / replication / gap changes
- **VecLang rewrite**: concrete before → after transformation of `(Vec ...)`
- **Constraints**: when this layout is not valid or not profitable

---

### L1 — Row-Major Spatial Layout

**Definition:**
Pixels are packed in reading order: left-to-right, top-to-bottom. For a feature map of height H and width W, slot index = `row × W + col`. This is the default spatial baseline.

**Trigger:**

- The next operation is a 1D or 2D convolution with stride 1
- Or the next operation is an element-wise op that requires matching spatial positions

**Effect on layout dimensions:**

| Dimension   | Before                | After                                     |
| ----------- | --------------------- | ----------------------------------------- |
| Spatial     | Undefined / scrambled | Row-major:`in_0_0, in_0_1, ..., in_H_W` |
| Channel     | Unchanged             | Unchanged                                 |
| Replication | None                  | None                                      |
| Gap         | May have gaps         | None (dense if H×W fills ciphertext)     |

**VecLang rewrite:**

```lisp
; Before: scrambled or column-major
(Vec in_0_0 in_1_0 in_2_0 in_0_1 in_1_1 in_2_1 0 0)

; After: row-major
(Vec in_0_0 in_0_1 in_0_2 in_1_0 in_1_1 in_1_2 0 0)
```

For a 2×3 feature map packed into 8 slots (2 gap slots at end):

```lisp
(Vec in_0_0 in_0_1 in_0_2 in_1_0 in_1_1 in_1_2 0 0)
;    row0                   row1                  gaps
```

**Constraints:**

- Requires H×W ≤ slot count; pad with `0` if not aligned
- Downstream convolution must expect row-major input; if it expects column-major, use L2 instead
- Not suitable for interleaved multi-channel convolution (use L3)

---

### L2 — Column-Major Spatial Layout

**Definition:**
Pixels are packed column-first: top-to-bottom, then left-to-right. Slot index = `col × H + row`. Preferred when the dominant operation scans vertically (column-wise convolutions, vertical pooling) or when the next operation expects column-major input.

**Trigger:**

- The next operation is a vertical convolution or scan
- A prior row-major result must feed a column-major consumer without a logical permutation

**Effect on layout dimensions:**

| Dimension   | Before                 | After                                                |
| ----------- | ---------------------- | ---------------------------------------------------- |
| Spatial     | Row-major or scrambled | Column-major:`in_0_0, in_1_0, in_2_0, in_0_1, ...` |
| Channel     | Unchanged              | Unchanged                                            |
| Replication | None                   | None                                                 |
| Gap         | May have gaps          | None (dense if H×W fills ciphertext)                |

**VecLang rewrite:**

For a 3×2 feature map (3 rows, 2 cols):

```lisp
; Row-major (L1):
(Vec in_0_0 in_0_1 in_1_0 in_1_1 in_2_0 in_2_1 0 0)

; Column-major (L2):
(Vec in_0_0 in_1_0 in_2_0 in_0_1 in_1_1 in_2_1 0 0)
;    col0                   col1
```

**Constraints:**

- Same slot count constraints as L1
- Switching between L1 and L2 is free if done at the `Vec` packing stage (re-ordering symbols)
- Once encrypted, switching requires rotations — perform layout selection before encryption

---

### L3 — Contiguous Channel Layout (Channel-Aligned, CA)

**Definition:**
All spatial positions of channel 0 are packed first, then all of channel 1, etc. Within each channel block, pixels follow a consistent spatial order (row-major or column-major). This is the `{C, H, W}` arrangement. Cross-channel operations (summing over input channels to produce one output channel) are performed by summing the corresponding spatial slots across channel blocks.

**Trigger:**

- Multi-channel convolution where channel count is the primary axis of parallelism
- The next operation is a cross-channel sum (accumulation over C input channels)
- Prior layer output is already in CA format

**Effect on layout dimensions:**

| Dimension   | Before                       | After                                                             |
| ----------- | ---------------------------- | ----------------------------------------------------------------- |
| Spatial     | Mixed with channel dimension | Consistent within each channel block                              |
| Channel     | Interleaved or scattered     | Contiguous blocks: `[ch0_all_pixels                               |
| Replication | None                         | None                                                              |
| Gap         | None                         | Possible at end of each channel block if H×W is not a power of 2 |

**VecLang rewrite:**

For 2 channels × 2 pixels each (4 total values, 8-slot vector):

```lisp
; Before: interleaved channels (bad for cross-channel sum)
(Vec in_0_0_ch0 in_0_0_ch1 in_0_1_ch0 in_0_1_ch1 0 0 0 0)

; After: contiguous channels (CA layout)
(Vec in_0_0_ch0 in_0_1_ch0 in_0_0_ch1 in_0_1_ch1 0 0 0 0)
;    channel 0 block         channel 1 block        gaps
```

Cross-channel sum (after packing, using VecAdd on separate channel ciphertexts):

```lisp
; Channel 0 ciphertext:
(Vec in_0_0_ch0 in_0_1_ch0 0 0)
; Channel 1 ciphertext:
(Vec in_0_0_ch1 in_0_1_ch1 0 0)
; Output: element-wise sum of both = one output channel
(VecAdd
  (Vec in_0_0_ch0 in_0_1_ch0 0 0)
  (Vec in_0_0_ch1 in_0_1_ch1 0 0))
```

**Constraints:**

- Slot count must fit `C × H × W`; if not, split into multiple ciphertexts (one per channel, or blocks)
- Efficient when `C` is large (many channel blocks, each needing one `VecMul` with weights)
- For alternating layers, pairs with L4-RA (see L8 for the hybrid scheme)

---

### L4 — Interleaved Channel Layout (Channel-Interleaved, CI)

**Definition:**
Channels are interleaved per pixel: `[ch0_px0, ch1_px0, ch2_px0, ch0_px1, ch1_px1, ...]`. Slot index = `pixel_index × C + channel`. This layout naturally aligns all channels of a single pixel in consecutive slots, making per-pixel cross-channel operations (e.g., depthwise sums, per-pixel norms) efficient via short-range rotations.

**Trigger:**

- The operation requires all channels of the same pixel to be co-located
- Depthwise convolutions or per-pixel operations follow
- The number of channels C is small (interleaving is inexpensive)

**Effect on layout dimensions:**

| Dimension   | Before                       | After                                            |
| ----------- | ---------------------------- | ------------------------------------------------ |
| Spatial     | Contiguous by channel block  | Interleaved: spatial stride = C slots            |
| Channel     | Contiguous blocks (CA)       | Interleaved per pixel                            |
| Replication | None                         | None                                             |
| Gap         | Possible at block boundaries | Possible at the end of the last pixel's channels |

**VecLang rewrite:**

For 2 channels × 2 pixels:

```lisp
; Before: contiguous channels (L3/CA)
(Vec in_0_0_ch0 in_0_1_ch0 in_0_0_ch1 in_0_1_ch1)

; After: interleaved channels (CI)
(Vec in_0_0_ch0 in_0_0_ch1 in_0_1_ch0 in_0_1_ch1)
;    pixel 0: [ch0, ch1]    pixel 1: [ch0, ch1]
```

**Constraints:**

- Spatial stride becomes C (not 1), which affects any downstream spatial convolution
- Not suitable when C is large (spatial access becomes too spread out)
- Best for depthwise or per-pixel operations; for standard convolutions prefer L3

---

### L5 — Stride-Gap Compaction

**Definition:**
After a strided convolution or strided pooling with stride `s`, the output has valid values at every `s`-th slot and zeros in between: `[v, 0, v, 0, ...]`. This wastes `(s-1)/s` of all slots. Compaction removes the gaps by repacking only the valid values into a dense sequence, eliminating the stride-induced holes in the layout.

**Trigger:**

- A prior operation had stride `s > 1`
- The current `Vec` contains a regular pattern of `0` slots at stride intervals
- Pattern detectable as: `LIVE, ZERO×(s-1), LIVE, ZERO×(s-1), ...`

**Effect on layout dimensions:**

| Dimension   | Before                      | After                               |
| ----------- | --------------------------- | ----------------------------------- |
| Spatial     | Stride-s sampling with gaps | Dense: all valid pixels contiguous  |
| Channel     | Unchanged                   | Unchanged                           |
| Replication | None                        | None                                |
| Gap         | Regular gaps every s slots  | No gaps (or moved to end of vector) |

**VecLang rewrite:**

Stride-2 output (4 valid pixels from an 8-pixel input, 8-slot vector):

```lisp
; Before: stride-2 gaps (slots 1,3,5,7 are dead zeros)
(Vec in_0_0 0 in_0_2 0 in_0_4 0 in_0_6 0)

; After: compacted (only valid stride-2 samples, gaps moved to end)
(Vec in_0_0 in_0_2 in_0_4 in_0_6 0 0 0 0)
```

Stride-3 output (3 valid pixels, 9-slot vector segment):

```lisp
; Before:
(Vec in_0_0 0 0 in_0_3 0 0 in_0_6 0 0)

; After:
(Vec in_0_0 in_0_3 in_0_6 0 0 0 0 0 0)
```

**Constraints:**

- This is a layout-level change; the spatial meaning of slot index changes after compaction
- Downstream operations must be aware of the new (denser) spatial stride = 1 in the repacked vector
- If the valid values can be filled by data from another ciphertext (see L6), prefer L6 over this

---

### L6 — Zero-Bubble Fill (Gap Injection)

**Definition:**
When a ciphertext has `ZERO` slots (gaps), and another ciphertext has `LIVE` data in exactly those positions (and zeros where the first has live data), the two can be **merged** into one fully-packed ciphertext by changing the `Vec` packing: combine the non-zero elements from both into a single `Vec`. This eliminates the need for two separate ciphertexts entirely.

**Trigger:**

- Two `Vec` expressions `v1` and `v2` exist where:
  - `v1` has `LIVE` in positions P and `ZERO` in positions Q
  - `v2` has `ZERO` in positions P and `LIVE` in positions Q
  - P ∪ Q covers all (or most) slots
  - P ∩ Q = ∅ (no conflict)

**Effect on layout dimensions:**

| Dimension   | Before                            | After                        |
| ----------- | --------------------------------- | ---------------------------- |
| Spatial     | Two half-filled vectors           | One fully-packed vector      |
| Channel     | Possibly in different ciphertexts | Co-located in one ciphertext |
| Replication | None                              | None                         |
| Gap         | Complementary gaps in v1 and v2   | No gaps (or minimal)         |

**VecLang rewrite:**

```lisp
; Before: two complementary sparse vectors
; v1: LIVE in slots 0-1, ZERO in slots 2-3
(Vec in_a0 in_a1 0 0)
; v2: ZERO in slots 0-1, LIVE in slots 2-3
(Vec 0 0 in_b0 in_b1)

; After: single dense packing (no Vec operator needed — merge at pack time)
(Vec in_a0 in_a1 in_b0 in_b1)
```

For non-aligned data (v2 data must be placed at an offset):

```lisp
; v1 = [a, b, 0, 0], v2 = [c, d, 0, 0] but c,d must go in slots 2,3
; Layout-level fix: simply construct the merged Vec directly
(Vec in_a0 in_a1 in_b0 in_b1)
; At the VecAdd level this becomes: (VecAdd v1 (<< v2 2))
; But the DATA LAYOUT decision is: assign in_b0 to slot 2, in_b1 to slot 3
```

**Constraints:**

- Slot conflict (P ∩ Q ≠ ∅) makes this illegal — always verify before applying
- Both tensors must be at the same logical "level" (same layer, same operation scope)
- If gaps are `DEAD` (nonzero bubbles, not zero), this strategy requires masking first — see L9

---

### L7 — Replication Layout

**Definition:**
A single value (or a small set of values) is **replicated** across multiple slots of a ciphertext. This is used when a downstream operation needs to broadcast a scalar to all positions (e.g., applying a single weight to all pixels) or when an accumulation algorithm needs multiple copies to enable a log-step tree reduction without re-reading the same ciphertext multiple times.

**Sub-types:**

- **Full replication**: the same single value fills all N slots
- **Block replication**: a block of K values is repeated `N/K` times across the vector
- **Partial replication**: specific slots hold copies; others hold independent values

**Trigger:**

- A scalar weight must be broadcast across all spatial positions
- A log-step reduction (to be applied in a later pass) requires replicated structure
- The input tensor is smaller than the ciphertext capacity (under-utilization)

**Effect on layout dimensions:**

| Dimension   | Before                        | After                                          |
| ----------- | ----------------------------- | ---------------------------------------------- |
| Spatial     | Single value or small tensor  | Value broadcast to all positions               |
| Channel     | Unchanged                     | Weight replicated across all channel positions |
| Replication | None                          | Factor =`N / original_size`                  |
| Gap         | Gaps due to under-utilization | No gaps — replication fills them              |

**VecLang rewrite:**

Full replication of scalar weight `c1` across 4 slots:

```lisp
; Before: scalar weight, only 1 slot used
(Vec c1 0 0 0)

; After: full replication
(Vec c1 c1 c1 c1)
```

Block replication of 2-element weight `[c0, c1]` across 8 slots:

```lisp
; Before: only first 2 slots used
(Vec c0 c1 0 0 0 0 0 0)

; After: block replication × 4
(Vec c0 c1 c0 c1 c0 c1 c0 c1)
```

Replication for weight broadcasting in a convolution:

```lisp
; Input pixels:
(Vec in_0_0 in_0_1 in_0_2 in_0_3)
; Weight w0 applied to all positions (replicated):
(Vec w0 w0 w0 w0)
; Result via VecMul:
(VecMul
  (Vec in_0_0 in_0_1 in_0_2 in_0_3)
  (Vec w0 w0 w0 w0))
```

**Constraints:**

- Replication increases slot utilization at the cost of storing redundant data
- Only valid when the replicated value is a constant/plaintext (known at compile time for the weight)
- Replication factor must divide the slot count evenly for clean block replication
- Downstream operations must account for replicated slots (they will all receive the same value)

---

### L8 — Hybrid CA/RA Alternation (Cross-Layer Layout Compatibility)

**Definition:**
When two or more consecutive convolution layers are present, assign them **alternating** packing formats: Channel-Aligned (CA, see L3) for one layer, Replication-Aligned (RA) for the next. The key property is that the **output layout of layer L is already the correct input layout for layer L+1**, requiring zero re-packing between layers.

In RA format (`{R, H, W, C}`), the image is replicated `R` times in the outermost dimension, with channels in the inner dimension. This is the structural complement of CA format, so CA output → RA input and RA output → CA input without slot movement.

**Trigger:**

- Two or more consecutive convolution layers exist in the expression
- Currently, an explicit re-packing or rotation is needed between layers
- The network structure is known in advance (global layout planning)

**Effect on layout dimensions:**

| Dimension   | Layer L (CA)                      | Layer L+1 (RA)                   |
| ----------- | --------------------------------- | -------------------------------- |
| Spatial     | H×W pixels in each channel block | H×W pixels per replica          |
| Channel     | Contiguous channel blocks         | Channels in inner dimension      |
| Replication | None (R=1)                        | R replicas of the image          |
| Gap         | None                              | None if R×H×W fills ciphertext |

**VecLang rewrite:**

Layer L output in CA format (2 channels × 2 pixels):

```lisp
; CA: channel blocks are contiguous
(Vec in_0_0_ch0 in_0_1_ch0 in_0_0_ch1 in_0_1_ch1)
;    [ch0 block             ][ch1 block             ]
```

Layer L+1 input in RA format (same data, replication factor R=2):

```lisp
; RA: image replicated in outer dimension, channels inner
(Vec in_0_0_ch0 in_0_0_ch1 in_0_1_ch0 in_0_1_ch1
     in_0_0_ch0 in_0_0_ch1 in_0_1_ch0 in_0_1_ch1)
;    [replica 0: pixels×channels         ]
;                                          [replica 1: same  ]
```

The agent should plan this alternation globally: assign CA to even-indexed conv layers and RA to odd-indexed conv layers (or vice versa), so that the `Vec` packing emitted for each layer's output is directly usable as the next layer's input.

**Constraints:**

- Requires whole-network (global) layout planning — cannot be decided layer by layer
- Replication factor R is bounded by `floor(slot_count / (H × W × C))`
- If a non-conv operation (activation, pooling) appears between convolutions, verify that its output preserves the expected input format of the subsequent conv layer
- At downsampling layers, H and W shrink — R can be increased accordingly (see L9)

---

### L9 — 2D Gap Packing for Downsampling (Stride-Aware Dense Repacking)

**Definition:**
At downsampling layers (stride > 1), the spatial dimensions H and W are halved, but the ciphertext capacity remains the same. Instead of accepting that half the slots become empty, use the gap parameter pair `(m, d)` to fill the stride-induced voids with data from a compatible source (adjacent channels, deeper features, or replicated values). At each downsampling layer, both `m` and `d` are doubled to maintain invariant slot density.

**m** controls how many values are packed horizontally into gaps.
**d** controls the vertical gap-filling depth.

**Trigger:**

- A strided convolution with stride `s > 1` is present
- The output tensor has spatial dimensions `H/s × W/s` — slot utilization drops by `s²`
- Subsequent layers would inherit the sparse layout

**Effect on layout dimensions:**

| Dimension   | Before downsampling                    | After L9                                            |
| ----------- | -------------------------------------- | --------------------------------------------------- |
| Spatial     | H×W pixels, stride gaps every s slots | `(H/s) × (W/s)` pixels, dense                    |
| Channel     | Same                                   | More channels or features packed into vacated slots |
| Replication | Same                                   | May increase to fill vacated slots                  |
| Gap         | `(s²-1)/s²` of slots are empty     | Near-zero gaps                                      |

**VecLang rewrite:**

Before downsampling (stride=2, 4-pixel input → 1 valid output, 4-slot vector):

```lisp
; After stride-2 conv: valid only at even positions
(Vec in_0_0 0 in_0_2 0)
;         ↑   ↑
;       gaps from stride
```

After L9 (m=1,d=2): fill gaps with the next-layer input or adjacent channel data:

```lisp
; Fill stride gaps with deeper features (ch1 data)
(Vec in_0_0_ch0 in_0_0_ch1 in_0_2_ch0 in_0_2_ch1)
;    stride-0 pixel: [ch0, ch1]   stride-2 pixel: [ch0, ch1]
```

After next downsampling (m=2,d=4 — doubled at each downsampling):

```lisp
; Even denser packing: 4 channels per spatial position now fit where 1 used to be
(Vec in_0_0_ch0 in_0_0_ch1 in_0_0_ch2 in_0_0_ch3)
```

**Constraints:**

- `m × d` must be quadrupled at each downsampling layer — this is an invariant
- The data used to fill gaps must come from the same logical scope (same input, different channel)
- Incompatible with a layout that requires spatial gaps to remain empty (e.g., certain boundary conditions)
- If no compatible data exists to fill the gaps, fall back to L5 (compaction without fill)

---

### L10 — Intentional Interleaving for Convolution Windows

**Definition:**
Instead of packing spatial positions contiguously, insert controlled gaps (strides) between values so that a convolution's sliding window is already aligned in the ciphertext. The interleave stride equals the convolution's kernel step, so each rotation by 1 slot moves the window by exactly 1 kernel position — no additional alignment rotations are needed.

This is distinct from accidental gaps (L5/L6): here, the gaps are **put there on purpose** and are part of the layout contract for the downstream operation.

**Trigger:**

- A convolution with kernel size K > 1 follows
- Without interleaving, the convolution would require explicit slot-alignment rotations for each kernel position
- The ciphertext has spare capacity to accommodate the interleave gaps

**Effect on layout dimensions:**

| Dimension   | Before            | After                                            |
| ----------- | ----------------- | ------------------------------------------------ |
| Spatial     | Contiguous pixels | Pixels spaced by interleave stride δ            |
| Channel     | Unchanged         | Unchanged                                        |
| Replication | None              | None                                             |
| Gap         | None              | Regular gaps of size `δ-1` between each pixel |

**VecLang rewrite:**

For a 1D input with 4 pixels, convolution kernel of size 2, interleave stride δ=2:

```lisp
; Before: contiguous (rotation needed to align second kernel position)
(Vec in_0_0 in_0_1 in_0_2 in_0_3 0 0 0 0)

; After: interleaved with δ=2 (second kernel position now 1 slot away = 1 rotation)
(Vec in_0_0 0 in_0_1 0 in_0_2 0 in_0_3 0)
;           ↑          ↑
;     intentional gap  gap

; The convolution sliding window at position i sees:
;   kernel[0] × slot[2i]  (the pixel)
;   kernel[1] × slot[2i+1]  (the next pixel, offset by 1 rotation)
; → only 1 rotation needed per kernel tap
```

For 2D convolution with δ=3 (to align a 3×3 kernel):

```lisp
; Row of pixels, interleaved with δ=3
(Vec in_0_0 0 0 in_0_1 0 0 in_0_2 0)
;   px0  gap gap  px1 gap gap  px2 ...
```

**Constraints:**

- Interleaving increases the number of slots used by a factor of δ — requires `N × δ ≤ slot_count`
- Must be planned before packing; cannot be applied cheaply after encryption
- Only beneficial when the convolution kernel size and the interleave stride are matched
- For large kernels (K > 5), the slot overhead of interleaving typically outweighs the benefit

---

## Section 4: Layout Selection Rules

### Rule 1 — Layout is set at the `Vec` packing stage

The layout of a ciphertext is determined by the order of symbols in `(Vec ...)`. Once packed, changing layout requires rotations (expensive). Always resolve layout questions at the packing level, not at the operation level.

### Rule 2 — Match the consumer, not the producer

Choose the layout of a `Vec` based on what the **downstream operation** needs, not based on what is convenient to produce. If a convolution expects row-major pixels (L1), the `Vec` must be row-major regardless of how the data was generated.

### Rule 3 — Prefer dense over sparse

A layout with `LIVE / total_slots < 0.5` is always a candidate for improvement. Apply L5, L6, or L9 to increase density before any other optimization.

### Rule 4 — Channel layout depends on operation type

| Downstream operation                     | Preferred channel layout |
| ---------------------------------------- | ------------------------ |
| Standard convolution (cross-channel sum) | L3 — Contiguous CA      |
| Depthwise convolution (per-channel)      | L4 — Interleaved CI     |
| Consecutive conv layers (global plan)    | L8 — CA/RA alternation  |
| Broadcast weight to all pixels           | L7 — Replication        |

### Rule 5 — Interleaving is an investment

Applying L10 (intentional interleaving) makes the current `Vec` sparser, but eliminates alignment rotations in downstream ops. Only apply when: `cost(added gaps) < cost(alignment rotations that would be needed without it)`

### Rule 6 — At downsampling, proactively pack

Every stride-2 downsampling halves spatial area. Apply L9 immediately at the downsampling layer — do not wait until the sparse layout propagates further.

### Rule 7 — Replication fills under-utilization

If the tensor is smaller than ciphertext capacity, replicate (L7) rather than leaving zeros. This amortizes the fixed cost of the ciphertext operation across more useful data values.

---

## Section 5: Slot Validity Update Rules

The agent must update the slot validity map as it processes each expression. Use these rules to track `LIVE`, `ZERO`, `DEAD`, `REPLICATED` states.

| Expression                                   | Update rule                                                                  |
| -------------------------------------------- | ---------------------------------------------------------------------------- |
| `(Vec a b 0 c)`                            | a→LIVE, b→LIVE, slot2→ZERO, c→LIVE                                       |
| `(Vec x x x x)` where x is the same symbol | all slots→REPLICATED                                                        |
| `(VecAdd v1 v2)`                           | slot[i] = LIVE if either v1[i] or v2[i] is LIVE; ZERO only if both are ZERO  |
| `(VecMul v1 v2)`                           | slot[i] = LIVE if both are LIVE; ZERO if either is ZERO; DEAD if one is DEAD |
| `(<< v k)`                                 | rotate all slot states left by k positions (cyclically)                      |
| After stride-s conv                          | every s-th slot → LIVE; others → ZERO (L5 applicable)                      |
| After log-step reduction                     | slot[0] → LIVE; slots[1..N-1] → DEAD (L6 applicable)                       |
| After block replication                      | all slots → REPLICATED                                                      |

**Conflict check before L6 (Zero-Bubble Fill):**
For each slot i: `v1[i] == LIVE AND v2[i] == LIVE` → CONFLICT → L6 is illegal at slot i.

---

## Section 6: Quick Reference

### Strategy selection by symptom

| Symptom in `Vec`                              | Strategy                                  |
| ----------------------------------------------- | ----------------------------------------- |
| Slots in wrong spatial order for consumer       | L1 or L2 (reorder symbols in Vec)         |
| Channels in wrong arrangement for conv          | L3 (CA) or L4 (CI)                        |
| Multiple conv layers, re-packing between them   | L8 (CA/RA alternation)                    |
| Regular zero gaps from stride                   | L5 (compact) or L6 (fill with other data) |
| Two complementary sparse Vecs exist             | L6 (merge into one Vec)                   |
| Under-utilized ciphertext (tensor < slot count) | L7 (replicate)                            |
| Downsampling layer reduces spatial density      | L9 (2D gap packing, double m×d)          |
| Convolution needs per-tap alignment             | L10 (intentional interleaving)            |

### Layout dimensions affected by each strategy

| Strategy                   | Spatial          | Channel         | Replication  | Gap                  |
| -------------------------- | ---------------- | --------------- | ------------ | -------------------- |
| L1 Row-Major               | ✓ reorder       | —              | —           | —                   |
| L2 Column-Major            | ✓ reorder       | —              | —           | —                   |
| L3 Contiguous CA           | —               | ✓ block        | —           | minor                |
| L4 Interleaved CI          | ✓ stride=C      | ✓ interleave   | —           | —                   |
| L5 Stride-Gap Compact      | ✓ dense         | —              | —           | ✓ remove            |
| L6 Zero-Bubble Fill        | ✓ merge         | ✓ merge        | —           | ✓ remove            |
| L7 Replication             | —               | ✓ broadcast    | ✓ add       | ✓ remove            |
| L8 CA/RA Alternation       | —               | ✓ alternate    | ✓ add in RA | —                   |
| L9 2D Gap Packing          | ✓ at downsample | ✓ fill with ch | ✓ possible  | ✓ remove            |
| L10 Intentional Interleave | ✓ insert gaps   | —              | —           | ✓ add intentionally |

---

_End of Reference_ _This document covers data layout decisions only. Rotation optimization, noise budget management,_ _and operation scheduling are handled by separate optimization passes._

```

```
