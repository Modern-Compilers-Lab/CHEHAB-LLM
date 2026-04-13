# Slot Assignment for Layout-Aware FHE

This reference defines how to assign ciphertext slots so downstream stages stay
compatible and end-to-end execution improves.

## 1) Objective

Given a VecLang computation graph, choose slot mappings so that:

1. producer-consumer stages stay layout-compatible,
2. conversion/repacking pressure is minimized,
3. runtime/noise behavior improves under valid semantics.

Slot occupancy is not an isolated objective. It is part of a larger
compatibility and runtime tradeoff.

## 2) Slot-Design Dimensions

Track these dimensions explicitly:

1. position ordering,
2. channel/group arrangement,
3. replication factor,
4. gap/interleaving pattern,
5. expected downstream consumer shape.

## 3) Strategy Types

Slot assignment should be expressed through strategy types, not source labels.

### A) Dense contiguous packing

Pack as many meaningful values as possible into contiguous lanes.

Best when:

1. adjacent stages consume similar lane organization,
2. conversion boundaries are limited,
3. high occupancy does not force extra downstream layout work.

### B) Controlled-gap packing

Keep selected lanes empty or staged to simplify future compatibility.

Best when:

1. downstream consumers need sparse/interleaved access,
2. deliberate gaps prevent repeated repacking,
3. small occupancy loss yields measurable runtime gains.

### C) Replication packing

Repeat selected values across lanes when later multiplies or reductions become
cheaper than moving the original layout repeatedly.

Best when:

1. one operand must be broadcast many times,
2. rotate-and-sum style accumulation is dominant,
3. replication cost is amortized over several downstream ops.

### D) Window-aligned or interleaved packing

Choose lane order so neighborhoods or diagonals are already aligned for later
convolution or matrix-vector work.

Best when:

1. sliding windows dominate cost,
2. diagonal or Toeplitz-style schedules are available,
3. later rotations can be replaced by earlier structured packing.

### E) Post-encryption compaction or fusion

Treat sparse intermediate ciphertexts as layout opportunities and merge them
when legality and profitability both hold.

Best when:

1. reductions or padding create sparse live-slot sets,
2. multiple ciphertexts repeat the same downstream expensive ops,
3. a small amount of realignment saves much more later work.

## 4) Compatibility-First Rules

1. Preserve stable relative lane positions for reused values.
2. Prefer globally compatible plans over locally dense but brittle plans.
3. Keep conversion boundaries explicit and limited.
4. Use replication only when it removes more downstream work than it adds.
5. Prefer strategy-specific slot meanings over ad hoc lane shuffles.

## 5) Candidate Generation Procedure

For each baseline:

1. profile current layout boundaries,
2. generate one dense contiguous candidate when likely beneficial,
3. generate one controlled-gap candidate when diagnostics justify it,
4. optionally generate replicated, interleaved, or fusion-oriented candidates
   when structure supports them,
5. verify semantics with allowed contracts,
6. evaluate runtime/noise under fixed context,
7. keep the best non-dominated candidates.

## 6) Decision Rules

1. Prefer lower measured runtime over higher occupancy.
2. Accept controlled gaps when they reduce total layout overhead.
3. Keep dense layouts when they preserve compatibility without extra conversion.
4. Reject candidates that improve proxies but regress measured runtime.

## 7) Anti-Patterns

1. forcing dense packing in every stage,
2. adding synthetic gaps without downstream evidence,
3. optimizing a local stage while ignoring neighboring compatibility,
4. accepting weak semantic contracts to justify a faster but different output,
5. mixing strategy assumptions without a clear bottleneck rationale.

## See Also

1. [data_layout.md](data_layout.md)
2. [verification_contracts.md](verification_contracts.md)
3. [mcp_workflow.md](mcp_workflow.md)
4. [metrics.md](metrics.md)
5. [../SKILL.md](../SKILL.md)
