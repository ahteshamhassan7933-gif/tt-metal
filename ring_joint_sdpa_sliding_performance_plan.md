# Ring-Joint SDPA Sliding-Window Performance Plan

## Scope

This plan covers the next three performance workstreams for causal, balanced,
sliding-window `ring_joint_scaled_dot_product_attention`:

1. Replace the dense K/V all-gather with a balanced sliding-window halo exchange.
2. Process and finalize each Q chunk once, without accumulator spill/restore through DRAM.
3. Reuse each K/V window across the grouped-query heads that share it.

The workstreams are ordered dependencies. Each must land as an independently testable
commit or short commit series, with the previous stage remaining a valid fallback.
Non-sliding ring-joint SDPA, existing chunked-prefill variants, cross attention, joint tensors,
and Minimax coverage must retain their current code paths and behavior. The separately added
GPT-OSS 5K-Q/55K-KV CI case is an explicit chunked sliding-window variant; it does not change
the existing MiniMax cases.

All device tests must run through `scripts/run_safe_pytest.sh`. Do not use watcher for
these tests. The wrapper's timeout and `tt-triage` flow are the required hang-detection
and diagnosis mechanism.

## Current baseline

Baseline commit: `b61e9b1363a` and its ancestors.

### Shapes

Production GPT-OSS sliding shape:

- Blackhole Galaxy topology: TP8/SP4, batch 1.
- Global Q heads: 64; global K/V heads: 8; Q heads per K/V head: 8.
- Per-chip heads: 8 Q and 1 K/V.
- Global sequence: 131,072 tokens; per-SP-chip sequence: 32,768 tokens.
- Head dimension: 64; BF16 Q/K/V.
- Causal sliding window: 128 tokens.
- Current local tuning winner on TP1/SP8: q64/k64. The production TP8/SP4 winner is
  intentionally not committed until it is measured on Galaxy.

Local sliding debug shape:

- TP1/SP8 on eight Blackhole devices, batch 1.
- It exercises the same global head counts without TP sharding, so it has four times the
  production per-chip Q-head rows and K/V-head rows. It is a correctness and regression
  platform, not a workload-equivalent production performance model.

### Measurements to preserve

- Local 128K sliding q64/k64 median before ring-iteration pruning: 12.213 ms.
- Local 128K sliding q64/k64 median after pruning: 12.163 ms. Treat the difference as noise.
- Historical CI 5K-Q/55K-KV chunked, dense per-chip simulation: 1.722 ms and 29.59% modeled
  utilization. The newly added GPT-OSS case now intentionally uses a 128-token sliding window;
  existing dense chunked-prefill and MiniMax cases remain the regression guards.
- Sparse sliding correctness: PCC 0.9999192, RMSE 0.002479.
- Balanced sink correctness: PCC 0.9999169, RMSE 0.002244.

### Measurement rules for all three workstreams

Before changing a stage, record a fresh baseline on the same checkout and machine:

1. Warm up the exact program configuration at least once.
2. Collect at least 10 realtime-profiler samples for the selected configuration.
3. Report median, minimum, maximum, and p95 device duration.
4. Report topology, batch, Q/K chunk sizes, firmware, clock, and commit.
5. Compare identical tensor allocations and persistent-buffer behavior.
6. Add profiler zones or counters that separate transport, SDPA reader, compute, and
   accumulator save/restore. End-to-end timing alone is insufficient for bottleneck claims.

Performance gates below use medians. A change also fails if p95 regresses by more than 10%,
even when the median passes.

---

## 1. Balanced sliding-window K/V halo exchange

### Goal

Stop moving complete K/V shards for a 128-token window. Exchange only the tail of each
balanced local half that can be attended by Q rows on another device.

For q64/k64 and a 128-token causal window, the transport extent is the window reach rounded
up to K-chunk granularity:

```text
left_window_tokens = window_size - 1
halo_tokens = round_up(left_window_tokens, k_chunk_size)
```

With the production shape, each chip owns two balanced sequence halves. Each half needs one
`halo_tokens` tail. For one BF16 K/V head with D=64, the total K+V boundary payload is:

```text
2 balanced halves * 128 tokens * 64 elements * 2 bytes * (K + V) = 64 KiB/chip
```

The current dense all-gather materializes approximately 24 MiB of remote K/V per production
chip. The transport target is therefore 64 KiB of useful payload plus bounded packet/header
overhead, with no full-shard gathered-buffer traffic in the sliding specialization.

### Recommended design

Implement a sliding-only two-neighbor halo exchange instead of extending the current
ring-attention all-gather protocol.

The failed two-range all-gather experiment demonstrated that the existing collective assumes
one contiguous page interval per worker and couples that interval to CB and fabric phases.
Changing it in place risks both sliding and dense/chunked modes. A dedicated halo transport
has a simpler contract:

1. Derive the two local balanced halves using the existing balanced global-tile mapping.
2. For K and V, read only the final `halo_tokens` of each half from local DRAM.
3. Send the early-half tail to the device owning the next early coarse region.
4. Send the late-half tail to the device owning the next late coarse region. Depending on
   balanced ordering, this is the opposite physical ring direction.
5. Write received data into a compact, explicit halo buffer rather than into holes in a
   full-sequence gathered tensor.
6. Publish one completion signal per direction only after K and V are visible in the halo buffer.
7. Teach the SDPA reader to select one of three sources: full local K/V, forward halo, or
   backward halo. It must never address an unmaterialized full gathered shard in sliding mode.
8. Keep the existing dense all-gather and gathered-buffer layout unchanged for every non-sliding
   specialization.

Define one shared host/device `SlidingHaloLayout` containing:

- halo extent in tiles and tokens;
- source local offsets for both balanced halves;
- compact destination offsets for K and V;
- logical owner/ring ID for each received halo;
- forward/backward neighbor mapping;
- valid-tile count for partial logical sequence tails;
- per-direction completion semaphore IDs.

The layout must support ring sizes 1, 2, 4, and 8. Ring size 1 must compile to no CCL traffic.
If `halo_tokens` covers at least a complete half, fall back to dense transport initially rather
than creating overlapping halo regions.

### Implementation stages

1. Add pure host/device geometry helpers and exhaustive host unit tests.
2. Add the compact halo buffers and a standalone halo transport test using deterministic page
   IDs. Verify exact source-to-destination placement before integrating SDPA.
3. Integrate transport completion with the fused operation, while leaving the current SDPA ring
   iteration structure intact.
4. Switch the sliding reader's remote source from `gathered_k/gathered_v` to the compact halo.
5. Compile the dense all-gather out of sliding specializations.
6. Add transport byte counters and profiler zones.

### Accuracy and safety tests

Host geometry tests must cover:

- ring sizes 1, 2, 4, and 8;
- window sizes 1, 31, 32, 127, 128, 129, and a window larger than one K chunk;
- q chunks 32, 64, 128, and 256;
- k chunks 32, 64, 128, 256, and 512;
- first global Q row, both balanced-half boundaries, every device boundary, and final Q row;
- partial logical-N tails and exact tile/chunk boundaries;
- both physical ring directions and wraparound devices.

Standalone device transport tests must initialize every K/V page with a unique value and verify:

- every expected halo page arrives at the documented compact offset;
- no page outside either halo is written;
- K and V cannot be exchanged or signaled in different phases;
- repeated dispatches and program-cache hits repatch buffer addresses correctly;
- ring size 1 performs no remote transfer;
- two consecutive executions do not consume stale halo data.

Integrated tests:

```text
GPT_OSS_RING_SINK_DEBUG_NATIVE_MESH=1 scripts/run_safe_pytest.sh \
  tests/nightly/blackhole/sdpa/test_ring_joint_sdpa.py::test_ring_joint_attention_sink_gpt_oss_sparse_reader_chain_bypass -s

GPT_OSS_RING_SINK_DEBUG_NATIVE_MESH=1 scripts/run_safe_pytest.sh \
  tests/nightly/blackhole/sdpa/test_ring_joint_sdpa.py::test_ring_joint_attention_sink_gpt_oss_balanced_accuracy -s

GPT_OSS_RING_SINK_DEBUG_NATIVE_MESH=1 scripts/run_safe_pytest.sh \
  tests/nightly/blackhole/sdpa/test_ring_joint_sdpa.py::test_ring_joint_attention_sink_gpt_oss_determinism -s
```

Also run the existing non-sliding GPT-OSS CI perf test, Minimax accuracy/perf tests, indexed-cache
coverage, and program-cache repatching tests to prove the dense collective is unchanged.

### Acceptance goals

Accuracy:

- No reduction in existing PCC thresholds.
- Sparse-reader RMSE must remain at or below 0.003.
- Three repeated executions must be bit-exact for the determinism case.
- All host halo-geometry tests must be exact, not tolerance based.

Traffic:

- Production q64/k64/window128 remote K+V payload: at most 64 KiB/chip, excluding bounded
  headers and synchronization packets.
- No DRAM read or write of full gathered K/V shards in the sliding specialization.
- Measured payload must be no more than 1.10 times the geometry-derived payload.

Performance:

- Local TP1/SP8 128K q64/k64 median must improve by at least 20% from the fresh dense baseline.
- On TP8/SP4 Galaxy, halo transport must improve end-to-end sliding latency by at least 15%
  from the fresh dense baseline.
- The isolated halo transport zone should be at most 0.25 ms on TP8/SP4 for the production shape.
- Non-sliding CI and Minimax medians must remain within 3% of their fresh baselines.

Rollback gate:

- Any hang, phase mismatch, dense-mode regression, or inability to prove exact bytes blocks landing.
  Keep the dense all-gather fallback available until Galaxy validation passes.

---

## 2. Q-once execution and per-Q finalization

### Goal

Once local and halo K/V are available, process each Q chunk exactly once and normalize/write it
immediately. Sliding mode must not save an output/max/sum accumulator to DRAM merely because a
different Q chunk needs a later remote region.

The final implementation should remove the sliding specialization's dependency on the device-wide
last active ring iteration. It should also remove sliding accumulator restore/prefetch scheduling
from the writer.

### Recommended design

Build this on the compact halo layout from workstream 1. Do not preserve the dense ring-major
execution order merely to reuse the existing deferred writer.

Create a sliding-only Q work plan. Each work item is identified by `(batch, q_head, q_chunk)` and
contains a small ordered source list:

```text
local range 0
optional backward-halo range
optional forward-halo range
local range 1, when the balanced mapping requires it
```

The ranges are already clipped to the causal window and expressed in K-chunk units. A Q work item
then executes as follows:

1. Wait only for the halo direction(s) referenced by that Q chunk.
2. Read Q once.
3. Initialize accumulators once.
4. Consume each local/halo K/V range in global causal order.
5. Fold the attention sink exactly once.
6. Normalize once.
7. Write the final output once.
8. Release Q, K/V, and accumulator CB state before advancing to the next Q work item.

The sliding writer must not call `issue_restore_reads`, `complete_restore`,
`save_accumulators_with_trid`, or the cross-ring prefetch path. Those paths remain compiled for
dense/chunked specializations.

Use a shared `SlidingQWorkPlan` helper in reader, compute, writer, and host tests. Avoid three
independent interpretations of whether a Q chunk is complete. The plan should provide:

- ordered K/V source ranges;
- whether each range is local, forward halo, or backward halo;
- exact first and last valid K chunk;
- per-range lightweight-mask requirements;
- whether a halo completion wait is required;
- the single final-normalization point.

Prefer direct begin/end loops generated from the work plan. A prior generic range-object rewrite
regressed the local winner by 3.3%, so inspect generated kernel size and benchmark control overhead
before landing abstractions in the hot loop.

### Implementation stages

1. Add host reference generation for `SlidingQWorkPlan` and compare it exhaustively with a brute-force
   token-level causal-window oracle.
2. Add a reader/compute dry-run test that records `(q_chunk, source, k_chunk)` consumption and proves
   every expected pair occurs exactly once.
3. Add the sliding Q-once reader and compute loop behind a compile-time specialization.
4. Add a simple sliding final-output writer with no deferred accumulator protocol.
5. Remove sliding branches from the dense deferred writer only after all sliding tests use the new path.
6. Add counters for Q reads, accumulator saves/restores, sink reads, and output writes.

### Accuracy and safety tests

The brute-force work-plan oracle must cover the complete geometry matrix from workstream 1, plus:

- Q chunks whose windows are entirely local;
- Q chunks crossing one device/coarse boundary;
- windows spanning multiple devices when the configured window is enlarged;
- Q chunks at the first and last logical sequence positions;
- Q and K chunk sizes that are unequal;
- logical padding at the final K chunk;
- attention sink enabled and disabled.

Device tests must include:

- existing sparse-reader, balanced-accuracy, sampled 128K accuracy, determinism, and cache-repatch tests;
- a test that poisons the accumulator staging buffers and proves sliding output is unchanged;
- a test that asserts the sliding program does not issue accumulator staging DRAM transactions;
- q-per-core values 1, 2, and greater than 2;
- enough Q chunks to cross core scheduling and zigzag boundaries;
- ring sizes 2, 4, and 8.

Run non-sliding deferred-writer tests unchanged. The new specialization must not alter their kernel
arguments, CB sizing, or save/restore order.

### Acceptance goals

Accuracy:

- Existing PCC and RMSE gates remain unchanged.
- Determinism remains bit-exact across three executions.
- Token-level work-plan oracle has exact pair coverage with no missing or duplicate K chunk.
- Sink-on and sink-off results match their references at the existing thresholds.

Traffic and execution:

- Exactly one Q DRAM read per real `(batch, q_head, q_chunk)` work item.
- Zero sliding accumulator DRAM saves and zero sliding accumulator DRAM restores.
- Exactly one final output write per Q tile.
- Exactly one attention-sink fold per Q row.
- No wait on an unrelated halo direction.

Performance:

- Improve local 128K median by at least 15% relative to the accepted halo-only implementation.
- Improve TP8/SP4 production median by at least 10% relative to halo-only.
- Accumulator save/restore profiler zones must disappear entirely in sliding mode.
- Non-sliding CI and Minimax medians remain within 3% of fresh baselines.

Rollback gate:

- If the Q-once loop requires a persistent device-wide barrier between every Q chunk, or if it
  increases p95 by more than 10%, keep the halo-only implementation and redesign scheduling before
  landing.

---

## 3. Sliding grouped-GQA K/V reuse

### Goal

Download each K/V window once per `(batch, kv_head, q_chunk)` and reuse it across all Q heads in
that GQA group. GPT-OSS has eight Q heads per K/V head, so independent readers can generate up to
eight copies of the same K/V DRAM traffic.

This workstream starts only after the Q-once source order and halo protocol are stable. It must not
reintroduce a dense per-core phase or dummy K/V traffic.

### Recommended design

Schedule sliding work in grouped units:

```text
(batch, kv_head, q_chunk) -> [q_head_0 ... q_head_7]
```

All heads in the unit share the same K/V source ranges and halo waits. Two implementation options
should be prototyped and measured:

1. **Grouped multicast, preferred initial path**
   - One injector reads each local or halo K/V chunk.
   - It multicasts that chunk to the cores computing the Q heads in the group.
   - Every receiver follows the same source and chunk schedule, eliminating the per-core sparse
     phase mismatch that caused earlier chain deadlocks.
   - K/V is popped only after all receiver computations have acknowledged consumption.

2. **Same-core retained K/V, fallback**
   - Assign all Q heads in a group to one core/work unit.
   - Hold the small K/V window in L1 while processing the eight Q heads.
   - Use this only if grouped multicast synchronization costs more than it saves or if L1 capacity
     and core occupancy remain acceptable.

Do not restore the old generic K/V forwarding chain for sliding. The grouped protocol must be
defined directly in terms of the uniform `SlidingQWorkPlan` and compact halo sources.

The scheduler should distribute `(batch, kv_head, q_chunk)` groups across the grid and then map Q
heads within a group to a stable core row or compact core set. For the production shape there are
512 q64 chunks per local sequence and one K/V head per chip, providing enough independent groups
to occupy the 100-core grid even though heads are grouped.

Add explicit group metadata:

- injector core and receiver core set;
- batch, K/V head, first Q head, and group size;
- maximum real receivers, with no padded receiver handshake in sliding mode;
- K/V source-range count and exact shared phase count;
- per-chunk ready and consumed semaphore values;
- fallback reason when multicast is not legal.

### Implementation stages

1. Change only the host scheduler and add tests for complete, duplicate-free assignment of Q heads.
2. Add a synthetic uniform-phase grouped multicast test using local L1 payloads, without DRAM or SDPA.
3. Add local-DRAM K/V injection and verify one read reaches every receiver exactly once.
4. Add halo-buffer injection and verify identical behavior for local and remote sources.
5. Integrate SDPA compute and retain the independent-reader path as a compile-time fallback.
6. Sweep group layout, injector placement, Q/K chunks, and multicast rectangle shape.
7. Commit the measured winner separately from the correctness implementation.

### Accuracy and safety tests

Scheduler tests must cover:

- GQA ratios 1, 2, 4, 8, and non-power-of-two legal ratios;
- Q-head groups crossing core-row boundaries;
- fewer groups than cores and more groups than cores;
- q-per-core values 0, 1, 2, and greater than 2;
- incomplete final work distribution without padded multicast participants;
- ring sizes 2, 4, and 8;
- batch 1 and batch greater than 1.

Device multicast tests must verify:

- exactly one injector DRAM read per shared K or V chunk;
- every real receiver gets identical K/V bits;
- no receiver waits for a padded or nonexistent participant;
- halo and local sources use the same receiver phase count;
- repeated dispatch and program-cache reuse reset semaphore phases correctly;
- forced independent-reader fallback remains correct.

Integrated accuracy must compare grouped and independent-reader outputs bitwise where operation
order is unchanged, and against the existing reference PCC/RMSE otherwise. Run the entire GPT-OSS
sliding suite, GQA smoke coverage, Minimax GQA coverage, and the fixed non-sliding CI performance test.

### Acceptance goals

Accuracy and safety:

- Existing PCC/RMSE gates remain unchanged.
- Determinism remains bit-exact across three executions.
- No hang in 100 consecutive compact-shape dispatches.
- Grouped and independent paths agree bitwise when they use the same math order.
- Program-cache address repatching and semaphore reset tests pass.

Traffic:

- One K read and one V read per `(batch, kv_head, q_chunk, k_chunk)` source, independent of GQA ratio.
- For GPT-OSS ratio 8, measured K/V reader DRAM bytes must fall by at least 6 times from the
  independent-reader Q-once baseline. The target is 8 times; the 6-times gate permits alignment
  and injector overhead.
- No dummy K/V payload and no full gathered-buffer traffic in sliding mode.

Performance:

- Improve local 128K median by at least 15% relative to the accepted Q-once implementation.
- Improve TP8/SP4 production median by at least 15% relative to Q-once.
- Group synchronization overhead must consume less than 20% of the saved reader time.
- GQA ratio 1 must remain within 3% of the independent-reader path.
- Non-sliding CI and Minimax medians remain within 3% of fresh baselines.

Rollback gate:

- Any multicast phase padding, reader/receiver mismatch, or inability to reset semaphores across
  cache hits blocks grouped mode. Retain independent Q-once readers as the fallback.

---

## Combined completion criteria

The three workstreams are complete only when all of the following are true:

1. Sliding mode has no dense K/V all-gather and moves only geometry-derived halo payloads.
2. Sliding mode has no accumulator save/restore DRAM traffic.
3. GPT-OSS grouped sliding reads each K/V chunk once per K/V head rather than once per Q head.
4. Existing accuracy, RMSE, determinism, cache-repatch, and non-sliding regression gates pass.
5. Exact TP8/SP4 Galaxy performance is recorded for the selected Q/K chunks.
6. `GPT_OSS_TP8_SP4_BEST_CHUNKS` and the production sliding expected-duration gate are committed
   only after the final combined sweep on Galaxy.
7. The production test reports both end-to-end duration and separated transport/reader/compute/
   writer durations, so the remaining bottleneck is evidence-based.

Combined stretch goal after all three stages:

- At least 2 times faster TP8/SP4 production sliding latency than the current dense-all-gather
  implementation, with no accuracy or non-sliding performance regression.

## Required handoff data for every stage

Each pull request or handoff must include:

- commit and exact diff scope;
- topology and shape;
- safe-pytest commands and results;
- PCC, RMSE, and determinism results;
- median/min/max/p95 durations and raw samples;
- profiler-zone breakdown;
- measured DRAM and fabric bytes versus theoretical bytes;
- selected Q/K chunks and sweep table;
- any `tt-triage` report from failed or hung experiments;
- explicit fallback behavior and remaining risks.

---

## Implementation status (2026-07-16)

The three local workstreams are implemented and pushed on
`pjosipovic/ring-joint-sdpa-attention-sinks`. The dense collective and deferred
writer remain the compile-time fallback for every non-sliding specialization.
Production TP8/SP4 constants remain deliberately unset until the Galaxy run. The
implementation is functional, but the complete plan is not yet accepted: the final balanced
retained-GQA schedule passes the 15% local target, while the TP8/SP4 gates still require Galaxy.

### Landed implementation

At the user's request, the development series is represented by one squashed branch commit
over `origin/main`; use `git log origin/main..HEAD` for the authoritative commit ID. Its scope
is the shared halo/work-plan geometry, Q-once scheduling, grouped-GQA multicast, compact
directional halo transport, profiler/traffic proof, and the GPT-OSS sliding tests. The latest
audit also moved grouped-mode eligibility and Q-chunk distribution into shared pure helpers so
the host tests exercise the same decisions as the program factory.

Workstream results:

1. Sliding K/V uses compact directional halo buffers. The reader never addresses a
   full gathered shard, and unrelated per-core halo waits are removed.
2. Each Q work item is read, finalized, and written once. Sliding writer code has no
   save/restore path; max/sum/output staging CB slots alias existing live CBs instead of
   reserving another 64 KiB/core at q128.
3. Production 8Q:1KV grouped GQA now selects between two measured schedules. Short shapes use
   one injector per shared K/V schedule; twelve complete 8-core blocks can occupy 96/100 workers
   without padded receivers. Long shapes with at least one complete GQA work group per core use
   the faster same-core schedule. Its contiguous group-major ranges balance all Q work within one
   item per core while retaining the two-chunk K/V window across each local run of shared heads.
   Multi-batch work is partitioned between complete multicast blocks, so the native-SP8 B2
   workload-equivalent CI case no longer falls back to independent readers.

### Local topology and measurements

Hardware was eight Blackhole P150 devices in a native TP1/SP8 1D ring, firmware
`19.8.1`, at approximately 1.35 GHz. Device tests used `scripts/run_safe_pytest.sh`;
the release build used `./build_metal.sh --release`.

Production-equivalent per-chip CI case (8 Q heads, 1 K/V head, 32,768 local tokens,
q128/k128, sink enabled), ten realtime-profiler samples:

```text
samples_ns = [524235, 563333, 560697, 564124, 562656,
              564282, 562682, 561931, 562208, 566787]
median = 0.563 ms
min    = 0.524 ms
max    = 0.567 ms
p95    = 0.567 ms
CI upper gate = 0.660 ms
theoretical required FPU operations total    = 68,702,830,592
theoretical required FPU operations max chip =  8,589,934,592
```

That measurement used the original ten-row/80-core grouped schedule. Packing twelve complete
groups into 96 cores, preferring compact rectangles, and preparing K/V readiness together
produced the previous multicast winner:

```text
samples_ns = [490841, 495221, 490697, 520081, 521657,
              541107, 505490, 492309, 500671, 547698]
median = 0.503 ms
min    = 0.491 ms
max    = 0.548 ms
p95    = 0.548 ms
```

A same-build forced-independent run measured 0.555 ms median from
`[540513, 567958, 556010, 554596, 555344, 553853, 553167, 555787, 554497, 554130]` ns.
The multicast path is therefore 10.7% faster than the old 0.563 ms 80-core grouped median and
9.4% faster than the independent-reader median. Removing only the paired K/V readiness optimization
measured 0.518 ms, so it saves approximately 2.1% in that layout.

The measured same-core fallback was then promoted to the long-sequence default. It recycles the
unchanged double-buffered K/V window through all eight Q heads and removes multicast handshakes.
Three independent 10-sample runs measured medians of 0.482, 0.478, and 0.498 ms. Aggregating all
30 samples avoids selecting the fastest process:

```text
30-sample median = 0.483 ms
min    = 0.448 ms
max    = 0.520 ms
p95    = 0.504 ms
theoretical required FPU operations max chip = 8,589,934,592
modeled math utilization = 6.43%
```

This is 4.0% faster than the 0.503 ms multicast winner and 13.0% faster than the 0.555 ms
independent-reader median. Assigning only whole ratio-8 groups caused a 16/24 work-item split
across the 100-core grid. The final retained scheduler instead partitions the flat group-major
stream evenly: 48 cores receive 21 items and 52 receive 20. Three independent ten-sample runs
measured medians of 0.417, 0.418, and 0.436 ms. Across all 30 samples:

```text
30-sample median = 0.418 ms
min    = 0.389 ms
max    = 0.447 ms
p95    = 0.445 ms
CI upper gate = 0.462 ms
theoretical required FPU operations max chip = 8,589,934,592
modeled math utilization = 7.43%
```

This is 13.4% faster than whole-group retention and 24.6% faster than the 0.555 ms independent
baseline, clearing the plan's 15% local gate. Core boundaries add retained K/V segments, but the
production stream has only 324 segments for 256 groups and remains above the 6x traffic gate.

Recycling each grouped core's scalar sink tile through its one-entry CB removed repeated sink
DRAM reads without changing the compute protocol. The follow-up production-equivalent run measured
0.505 ms median from `[485722, 505869, 539352, 501278, 504823, 494270, 561497,
500992, 513577, 540124]` ns. This is within the existing 0.503-0.509 ms range, so the change
is a traffic reduction rather than a measurable end-to-end speedup on the local topology.

An identical-geometry forced-independent-reader calibration measured:

```text
grouped GQA samples_ns = [530973, 578993, 561936, 563540, 563572,
                          562317, 564558, 562794, 562947, 564705]
grouped median         = 0.563 ms
independent samples_ns = [540093, 571070, 559587, 552201, 555833,
                          559300, 556178, 558436, 555186, 555299]
independent median     = 0.556 ms
grouped delta          = +1.3%
```

The original 80-core grouped schedule was performance-neutral despite removing seven eighths
of K/V reader traffic; that identified worker occupancy, rather than reader bytes alone, as
the immediate local limit. The 96-core schedule converts the traffic saving into an approximately 9-11%
end-to-end win over independent readers. Separated Galaxy timing remains required to determine
the benefit under TP8/SP4 contention.

The native full-head 128K debug load at q128/k128 measured:

```text
sink disabled: median 2.076 ms, samples [2.058, 2.076, 2.091] ms
sink enabled:  median 2.024 ms, samples [2.008, 2.025, 2.024] ms
```

Before scalar sink broadcast, sink-enabled median was 2.349 ms and sink-disabled was
2.084 ms. The scalar representation therefore removed the 12.7% sink regression and
improved the sink-enabled median by 13.8%. Relative to the original 12.163 ms local
q64/k64 dense-all-gather baseline, the selected local q128/k128 implementation is 6.0x
faster, although the chunk sizes differ and the Galaxy comparison must use identical
configurations.

The calibration-only `TT_RING_JOINT_FORCE_SLIDING_DENSE_FALLBACK=1` selector now makes that
identical-configuration comparison possible on one checkout. It requires full-sequence persistent
K/V buffers and is changed only between test processes. On the same native full-head 128K
q128/k128 load, ten dense-all-gather samples measured:

```text
samples_ns = [4381230, 4410135, 4405922, 4403447, 4403108,
              4413331, 4412495, 4415457, 4433541, 4410118]
median = 4.410 ms
min    = 4.381 ms
max    = 4.434 ms
p95    = 4.434 ms
```

The corresponding selected compact-halo run now uses the production gate's final ten-sample
reporting path:

```text
sink disabled: median/min/max/p95 = 2.100/2.047/2.111/2.111 ms
sink enabled:  median/min/max/p95 = 2.033/2.010/2.063/2.063 ms
modeled math utilization = 9.55%
```

At identical q128/k128 geometry, the selected path is therefore 53.9% faster in median and
53.5% faster at p95 than the same-checkout dense fallback. The forced-dense 16K correctness
case also passed at PCC `0.9999556644`, RMSE `0.002198`, proving that the calibration selector
executes a valid fallback rather than relying on an obsolete allocation contract.

The unchanged non-sliding 5K-Q/55K-KV q128/k640 CI case measured 1.716 ms and 29.70%
modeled math utilization, versus the 1.722 ms / 29.59% baseline.

The newly scheduled GPT-OSS chunked case is intentionally different: 5,120 Q tokens over a
56,320-token logical K/V allocation with a 128-token causal sliding window, q128/k128. On the
native SP8 workload-equivalent run, B2 now maps its ten real work groups to ten complete
8-core multicast blocks instead of selecting the independent fallback. The final ten samples
were `[45225, 61660, 67173, 55617, 57470, 48277, 49721, 59363, 51365, 48381]` ns:
median 0.053 ms, min 0.045 ms, max/p95 0.067 ms, 80 active cores, and 2.84% theoretical math
utilization. A same-build forced-independent run measured 0.051 ms, so grouped reuse is
latency-neutral within noise on this very short case even though it removes redundant K/V DRAM
reads. A fresh 20-candidate sweep retained q128/k128 as the winner. After the balanced long-shape
change, the unchanged short-shape CI path remeasured at 0.051 ms median, 0.042 ms minimum,
0.062 ms max/p95, and 3.00% modeled math utilization. The compact local-plus-predecessor-halo
path does not download the full 55K K/V allocation.

After making one-hop payload readiness dispatch-local and adding three-call cache-hit replay
coverage, the scheduled case measured 0.055 ms median (0.042 ms minimum, 0.080 ms max/p95)
and 2.75% theoretical math utilization. An immediately preceding isolated run measured
0.047 ms median and 3.23%, so the readiness fix remains within the existing short-kernel noise
band and introduces no material regression.

### Exact traffic proof

The profiler-counter test used the production 8Q:1KV GQA ratio on a 16K global sequence
with q64/k128. It passed these exact totals:

```text
Q DRAM reads                 = 2,048 work items / 16,777,216 bytes
sink DRAM reads              =   768 work items /  1,572,864 bytes
final normalizations         = 2,048
sink folds                   = 2,048
output writes                = 2,048 work items / 8,192 tiles
accumulator save work/bytes  = 0 / 0
accumulator restore work/bytes = 0 / 0
K reader bytes               = 7,897,088 local + 458,752 halo
V reader bytes               = 7,897,088 local + 458,752 halo
compact gather local DRAM    = 458,752 bytes (exact geometry oracle)
full-shard forward DRAM      = 0 bytes
fabric payload               = 458,752 bytes (exact geometry oracle)
```

The 768 sink reads are exactly one per active grouped worker: twelve complete 8-core blocks
on each of eight chips. The independent fallback remained unchanged at 2,048 sink reads and
4,194,304 bytes. Both paths still performed all 2,048 sink folds.

The K/V total equals the token-level oracle for 510 shared K chunks per tensor and is
independent of the eight Q heads in the GQA group. The gather payload also equals its
geometry-derived oracle, and no full-shard gathered-buffer traffic remains.

The same profiler test, in a separate process with the independent-reader fallback forced,
passed the corresponding 4,080-chunk oracle:

```text
                              grouped GQA    independent readers    reduction
K reader bytes/tensor           8,355,840             66,846,720         8.0x
V reader bytes/tensor           8,355,840             66,846,720         8.0x
compact gather local DRAM         458,752                458,752    unchanged
```

This exceeds the plan's 6x minimum and reaches the 8x target. The unchanged gather payload
also proves that the comparison changes only on-chip reader reuse, not halo geometry or DRAM
transport into the compact halo.

The same compact test forced through the final balanced same-core scheduler passed its exact
token-level oracle:

```text
K reader bytes/tensor = 28,311,552 local + 1,605,632 halo = 29,917,184
V reader bytes/tensor = 28,311,552 local + 1,605,632 halo = 29,917,184
K/V chunk reads       = 1,826 per tensor
multicast waits       = 0 receiver / 0 injector
```

This 16K shape has only 32 local groups, so forcing them over 100 cores deliberately trades reuse
for balance and is not the automatically selected path. Compact short shapes continue to use the
exact 8x multicast path. At production length the exact scheduler oracle is 5,190 retained K/V
chunk reads versus 32,760 independent reads, or 6.31x less traffic; the host test derives both
counts from the same range partition and asserts the reduction remains at least 6x.

The same one-dispatch profiler slice now requires complete start/end pairs for transport,
SDPA reader, compute, and writer. On the 16K exact-traffic case at approximately 1.35 GHz,
the maximum per-core intervals were:

```text
compact gather reader = 48,631 cycles = 0.036 ms
compact gather writer =  6,079 cycles = 0.005 ms
SDPA reader           = 77,021 cycles = 0.057 ms
SDPA compute          = 81,437 cycles = 0.060 ms
SDPA writer           = 81,584 cycles = 0.060 ms
```

The compact halo payload is independent of local sequence length for the fixed 128-token
window, so its 0.036 ms critical interval is representative of the production-per-chip halo.
It is about 7.2% of the 0.503 ms production-equivalent end-to-end median. Locally, the op is
therefore not CCL-bound; worker occupancy and the overlapped SDPA pipeline dominate.

The reader now records receiver delivery waits and injector readiness waits separately in
profiler-only counters. Receiver waits include the useful K/V payload delivery dependency and
are not treated as added synchronization overhead. On identical instrumented runs, grouped
reader duration was 75.337 us versus 80.721 us for independent readers, saving 5.384 us. The
maximum injector readiness wait was 1,191 cycles, or 0.882 us at 1.35 GHz. Added group
synchronization therefore consumed 16.4% of the saved reader time and passed the plan's 20%
gate. The maximum receiver delivery wait was 88,332 cycles (65.431 us), which identifies the
remaining grouped reader critical path without conflating it with handshake overhead.

The production phase-breakdown harness was also exercised on the native full-head 128K q128/k128
debug load. It rejects missing or unmatched phase markers and measured:

```text
compact gather reader = 0.086 ms
compact gather writer = 0.017 ms
SDPA reader           = 2.010 ms
SDPA compute          = 2.021 ms
SDPA writer           = 2.021 ms
retained GQA waits    = 0 receiver / 0 injector
```

The local compact-halo interval passes the 0.25 ms production gate. The TP8/SP4 result remains
required because the local phase durations do not model Galaxy fabric contention.

### Accuracy, safety, and regression results

- Full 128K sampled GPT-OSS output: PCC `0.9999062531`, RMSE `0.002313`.
- Balanced output: PCC `0.9999170581`, RMSE `0.002242`.
- Sparse boundary output: PCC `0.9999194417`, RMSE `0.002475`.
- Grouped-GQA output: PCC `0.9999677536`, RMSE `0.002200`.
- Multi-batch grouped chunked output: PCC `0.9997970982`, RMSE `0.004729`.
- Forced independent-reader output: PCC `0.9999677536`, RMSE `0.002200`.
- Program-cache sink repatch: PCC `0.9999526244` and `0.9999877727` for two sink buffers.
- Full 128K determinism passed; grouped-GQA remained bit-exact across 100 dispatches.
- Exact compact-halo placement, untouched padding, and cache repatching passed.
- Host halo/work-plan/scheduler geometry: 21/21 tests passed. The scheduler matrix now includes
  legal power-of-two and non-power-of-two GQA ratios, ratio-1 exact fallback, batch and multi-KV-head
  fallback, multi-batch block partitioning, retained-path selection boundaries, q-per-core
  0/1/2/>2, incomplete distributions, and row-crossing compact blocks.
- Minimax unchanged accuracy passed three chunks with PCC at least `0.9996865508` and
  RMSE at most `0.006160`. Its ring4 perf item correctly skipped on this SP8 host.
- The complete post-change Blackhole nightly file passed through `scripts/run_safe_pytest.sh`:
  50 passed, 75 skipped, and zero failed in 11:09. The skips are the expected CI-disabled performance
  sweeps, topology-mismatched ring4/Galaxy cases, and profiler-only captures.
- Release build passed. An earlier attempt to leave the sink CB permanently fronted was rejected
  after `scripts/run_safe_pytest.sh` detected a stall and invoked `tt-triage`; the final recycled-CB
  design passed grouped and independent profiler-counter runs without a hang.
- A deliberately repeated device-profiler phase capture completed all timed kernels but its
  export aborted on unmatched firmware-scope markers after profiler-buffer overflow. The
  single-dispatch gated capture passes; phase collection must drain between dispatches.

### Remaining validation

The functional and traffic invariants are proven locally, but the complete performance plan is
not signed off. The balanced long-sequence retained-GQA path improves the independent baseline by
24.6% and passes the 15% local target; the short 5K/55K grouped case remains latency-neutral
locally. Isolated multicast-injector readiness
instrumentation passes the synchronization-overhead gate at 16.4% of saved reader time. Ratio 1
is proven to select the exact independent specialization rather than merely meeting a noisy
runtime tolerance.

The production-dependent work requires a 32-chip Blackhole Galaxy:

The `Blaze - Ring Joint SDPA perf checks` `bh_galaxy` lane now invokes
`test_ring_joint_attention_sink_gpt_oss_tp8_sp4_calibration` through
`scripts/run_safe_pytest.sh`. One run screens all 16 legal Q/K pairs, collects ten samples for
each of four finalists, remeasures sink-off and sink-on, compares identical-geometry independent
Q-once and dense fallbacks, captures the separated phase profile, and prints the three exact
constant assignments below. The same lane also runs the exact GPT-OSS 5,120-Q/56,320-KV
128-token sliding-window perf check, followed by the non-sliding, ring-MLA, and unchanged MiniMax
Galaxy perf gates even if calibration fails. Matrix selection, the 60-minute job timeout, and the
aggregate 331/470-minute models/bh_galaxy budget validate locally. On this TP1/SP8 host the
calibration target safely skips before opening a device with an explicit 32-device reason.

1. Record a fresh identical-config dense fallback baseline on TP8/SP4 with
   `TT_RING_JOINT_FORCE_SLIDING_DENSE_FALLBACK=1`; the selector and correctness test now pass locally.
2. Run the final sink-enabled TP8/SP4 Q/K sweep and commit
   `GPT_OSS_TP8_SP4_BEST_CHUNKS` only from that result.
3. Collect ten sink-disabled and ten sink-enabled samples for the winner and commit
   `GPT_OSS_TP8_SP4_EXPECTED_SINK_DURATION_NS` from its median plus
   `GPT_OSS_TP8_SP4_EXPECTED_SINK_P95_NS` from its p95. The test now gates median and p95.
4. Report Galaxy median/min/max/p95 using the now-validated separated transport, reader,
   compute, and writer phase harness.
5. Confirm compact halo duration is at most 0.25 ms and non-sliding/Minimax Galaxy
   medians remain within their 3% gates.
6. Confirm the selected long-sequence retained-GQA path has zero receiver/injector multicast waits.
   If a future Galaxy sweep selects multicast instead, reapply the original less-than-20%-of-saved-
   reader-time gate; the local multicast result is 16.4%.

The local evidence shows only 64 KiB/chip of production q128 compact K+V halo payload and
zero full-shard forward DRAM traffic, so CCL bandwidth is not expected to be the dominant
limit. That remains an inference until the TP8/SP4 phase timings are collected.
