# Data Layout in FHE

This reference explains why data layout is a primary backend optimization target
for FHE and how to reason about layout decisions in this skill.

Read after:

1. [packing_foundations.md](packing_foundations.md)

Then continue with:

1. [slot_assignment.md](slot_assignment.md)
2. [verification_contracts.md](verification_contracts.md)

## 1) Packing and Layout

Packing is the mapping from logical tensor elements to ciphertext slots.

A layout fixes:

1. ordering of positions,
2. ordering of channels or groups,
3. replication,
4. gap or interleaving structure,
5. ciphertext boundaries and offsets.

This skill treats layout as an optimization variable unless the user explicitly
asks for a fixed observed layout.

## 2) Why Layout Matters More in FHE

A ciphertext contains many SIMD slots. Homomorphic operations act slotwise over
all lanes at once. Performance depends on where values are placed in slots.

A poor layout causes:

1. many expensive slot realignments (rotations),
2. low slot utilization (empty/gap slots),
3. extra conversion/repacking chains across layers,
4. avoidable runtime and noise pressure.

A good layout:

1. keeps adjacent stages layout-compatible,
2. minimizes rotations and conversion steps,
3. preserves high slot utilization for useful values.

## 3) Two Main Packing Modes

### A) Across-inference batching (data-level)

Each slot corresponds to a different input/client for the same model position.
This is easy to schedule but weak for single-client private inference.

### B) Within-inference packing (model-level)

Slots encode positions/channels/features of one input.
This is more powerful but requires sophisticated layout and rotation planning.

## 4) Why Layout Degrades Across a Graph

Operations like strided convolutions, pooling, transposes, and reductions can
produce incompatible slot organizations between producer and consumer stages.

Symptoms:

1. gaps (wasted slots),
2. repeated realignment rotations,
3. increased conversion overhead,
4. depth/noise side effects from additional operations.

## 5) Fusion and Layout

Fusion combines logical steps to reduce homomorphic overhead.
Fusion is only effective when slot alignment constraints are satisfied.

Practical implication:

1. fusion and layout must be co-designed,
2. a locally good rewrite may become globally bad if it breaks downstream
   layout compatibility.

## 6) Rotation as a Layout Side-Effect

Costly rotations are often a consequence of earlier layout choices.
Treat rotation count and rotation pattern as layout-quality diagnostics, not as
a separate optimization target.

Recommended layout diagnostics:

1. total rotation count,
2. number of distinct shift values,
3. conversion chains between adjacent stages.

## 7) Strategy Reference To Reuse

Use [Packing Strategies for FHE](packing_foundations.md) as the single detailed
strategy reference.

For contract rules, see [verification_contracts.md](verification_contracts.md).
For runtime protocol, see [mcp_workflow.md](mcp_workflow.md).

## See Also

1. [../SKILL.md](../SKILL.md)
2. [packing_foundations.md](packing_foundations.md)
3. [slot_assignment.md](slot_assignment.md)
4. [verification_contracts.md](verification_contracts.md)
5. [fhe_optimization_principles.md](fhe_optimization_principles.md)
6. [metrics.md](metrics.md)
