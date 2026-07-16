# Blackhole SFPU — COMPLEX-bucket SFPI conversion analysis

Companion analysis for issue [#49796](https://github.com/tenstorrent/tt-metal/issues/49796)
(*SFPU BH cleanup master issue*) and PR
[#49926](https://github.com/tenstorrent/tt-metal/pull/49926)
(*Convert Blackhole complex SFPU kernels to SFPI*).

This document audits **every kernel in the COMPLEX bucket** of #49796, records which
are now **100% SFPI** on branch `ldjurovic/bh_sfpu_complex`, and gives a concrete
conversion strategy (or the blocker) for the ones that are not.

---

## 1. What "100% SFPI" means here

A kernel is counted as **100% SFPI** when *all executable compute and init code* is
written with the sfpi C++ intrinsic library — `vFloat` / `vInt` / `vUInt`,
`dst_reg[]`, `l_reg[]`, `v_if` / `v_elseif` / `v_else`, `lut` / `lut2`,
`.mode<…>()`, `vConst*Prgm*`, etc. — and does **not** use any of the following raw
hardware paths:

| Marker | What it is | Why it blocks "pure SFPI" |
| --- | --- | --- |
| `TTI_*` / `TT_SFP*` | Hand-emitted SFPU microcode instructions | Bypasses the sfpi compiler abstraction |
| `SFPLOADMACRO` + `SFPCONFIG` | Load/compute/store macro pipelining | sfpi cannot schedule the macro units |
| `lltt::record` / `lltt::replay` / `TTI_REPLAY` / `load_replay_buf` | Recorded-microcode replay buffers | No sfpi replay primitive |
| `TTI_SFPTRANSP` | Cross-lane transpose | No sfpi transpose primitive |
| `TTI_SFPSWAP` | Compare-exchange / vector min-max / sort | No sfpi swap-network primitive |
| `TTI_SFPMUL24` | 24-bit integer multiply unit | No sfpi wrapper |
| `_sfpu_load_imm16_` / `_sfpu_load_imm32_` / `_sfpu_load_config32_` | Raw `TT_SFPLOADI` LReg / config loaders (`ckernel_sfpu_load_config.h`) | Replaceable by `l_reg[] = vUInt(...)` for LUT coeffs; **not** replaceable for config regs |

**Caveat — `__builtin_rvtt_*`:** a handful of otherwise-sfpi kernels (`expm1`,
`trigonometry`, the `tanh` accurate path, …) reach for a compiler builtin such as
`__builtin_rvtt_sfpmad` to hand-place one MAD. These are the same compiler
intrinsics sfpi is built on (not TTI microcode / replay), and #49796 already
classifies these kernels as `sfpi`. This audit follows that convention and treats
`__builtin_rvtt_*` as sfpi-tier, flagging it only as a minor purity caveat.

**Method:** repo-wide grep for the markers above across both layers
(`tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/` and
`tt_metal/tt-llk/tt_llk_blackhole/common/inc/sfpu/`), followed by a per-file read of
every kernel that still had matches to separate real code from comments / `#include`s.

---

## 2. Scoreboard (all 67 COMPLEX kernels)

| Status | Count |
| --- | --- |
| ✅ 100% SFPI | 42 |
| 🟡 Partial (some paths sfpi, some raw) | 11 |
| 🔴 Fully raw | 13 |
| ⚙️ Infra header (not a compute kernel) | 1 |

### ✅ Already 100% SFPI (40)

**metal (33):** `atan2`, `binary`, `binary_fmod`, `binary_pow`, `binary_remainder`,
`cbrt`, `digamma`, `div_int32_floor`, `erf`, `erfc`, `exp2`, `expm1`, `fmod`, `i1`,
`lgamma`, `log`, `log1p`, `piecewise_rational`, `polygamma`, `remainder`,
`snake_beta`, `softplus`, `sqrt`, `sqrt_custom`, `tanhshrink`, `trigonometry`,
`unary_power`, `xielu`, **`add_top_row`\***, **`comp`\***, **`gelu`\***,
**`sigmoid_appx`\***, **`shift`\***, **`tanh`\***, **`tanh_derivative`\***

**tt-llk (7):** `cdf`, `expm1_cw`, `rsqrt_compat`, `silu`, **`rounding_ops`\***,
**`sigmoid`\***, **`tanh`\***

\* = converted on this branch (PR #49926). `add_top_row` dropped its replay buffers
for an sfpi sub-face remap; `comp`/`binary_comp` rewrote the fp32 total-order +
int32 paths; `gelu`/`sigmoid_appx`/tt-llk `sigmoid`/tt-llk `tanh`/metal `tanh`/`tanh_derivative`
moved LUT init from `_sfpu_load_imm*` to `l_reg[] = vUInt(...)`; `shift` was a full
sfpi rewrite; `rounding_ops` (`trunc`/`floor`/`ceil`) went sfpi. (metal `tanh` /
`tanh_derivative` were the §3 quick wins — now done.)

### 🟡 Partial (13)

**metal (8):** `binary_comp`, `exp`, `recip`, `signbit`, `unary_max_min`, `quant`,
`reduce`, `typecast`

**tt-llk (3):** `welfords`, `ema`, `generalized_moe_gate_topk_single_face`

### 🔴 Fully raw (13)

**metal (7):** `cumsum`, `gcd`, `lcm`, `max_pool_indices`, `mul_int32`,
`reshuffle_rows`, `binary_max_min`

**tt-llk (6):** `binary_bcast`, `mul_int`, `reduce_custom`, `where`, `topk`, `topk_xl`

### ⚙️ Infra (1)

**tt-llk:** `load_config` — defines `_sfpu_load_imm16_/32_`, `_sfpu_load_config32_`,
`_init_sfpu_config_reg`. It is the leaf hardware-config primitive consumed by the
other kernels, not a compute kernel; it stays raw by design.

---

## 3. Quick wins (trivial, no perf risk) — ✅ DONE

These were already sfpi in their compute loop; only the **LUT-init** still called the
raw `_sfpu_load_imm16_` loader. Fixed with the exact pattern already landed on this
branch for `sigmoid_appx` / `gelu` / tt-llk `sigmoid` / tt-llk `tanh`:

```cpp
// before (raw imm loader into LReg)
_sfpu_load_imm16_(0, imm0);
_sfpu_load_imm16_(1, imm1);
_sfpu_load_imm16_(2, imm2);

// after (pure sfpi; vUInt(uint16_t) emits the same imm16 into the LReg)
sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vUInt(static_cast<std::uint16_t>(imm0));
sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vUInt(static_cast<std::uint16_t>(imm1));
sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vUInt(static_cast<std::uint16_t>(imm2));
```

| Kernel | Location | Change | Status |
| --- | --- | --- | --- |
| metal `ckernel_sfpu_tanh.h` | `tanh_init` | replaced 3× `_sfpu_load_imm16_` (imm `0x1DFF`, `0x481A`, `0xFF00`) with `l_reg[] = vUInt(...)` | ✅ done |
| metal `ckernel_sfpu_tanh_derivative.h` | `tanh_derivative_init` | replaced the same 3-entry tanh LUT load with `l_reg[] = vUInt(...)` | ✅ done |

The entire metal `tanh` / `tanh_derivative` families are now 100% SFPI (the `lut()`
compute path and the `sech²` path were already sfpi; the accurate path uses a
`__builtin_rvtt_sfpmad`, which is sfpi-tier per §1). The remaining
`#include "ckernel_sfpu_load_config.h"` is now unused by these two files but left in
place; an include alone does not count against "100% SFPI" (same as `comp.h`).
Suggested verification: the existing `test_sfpu_unary` tanh coverage on both the
default and `--disable-sfploadmacro` builds.

---

## 4. Partial kernels — conversion analysis

### 4.1 `binary_comp` (metal) — *finishable with effort*

Converted on this branch: the fp32 total-order (`eq`/`ne`/`lt`/`gt`/`le`/`ge`) and the
dispatched **int32** signed path (`.mode<I32>()`). What remains raw is **ttnn-only**
and *not* instantiated by the tt-llk / metal dispatch:

- `calculate_binary_comp_uint` (~L212–261): UInt32 uses an MSB-fold
  (`SFPSETSGN`+`SFPIADD`+`XOR`/`OR`+`SFPSHFT`) to emulate unsigned order on the
  sign-magnitude Dest; UInt16 uses `TTI_SFPLE`/`TTI_SFPGT`.
- `calculate_binary_eq_int` (~L266–298): int eq/ne via `TTI_SFPXOR` + `SFPSETCC` store.

**Strategy**
- **UInt16 (easy):** mirror `calculate_comp_uint16` in `ckernel_sfpu_comp.h` —
  `vUInt` with `.mode<U16>()` and direct `v_if` compares (sfpi row stride 32).
- **int eq/ne (medium):** mirror `calculate_binary_comp_int32` — `v_if((a ^ b) == 0)`
  or a `vInt` equality select.
- **UInt32 ordering (hard):** replicate the MSB-fold with sfpi bit ops
  (`setsgn`/subtract/`xor`/`or`/arithmetic shift). Not a hard sfpi limitation, but a
  naive signed `vInt` compare is *wrong* on sign-magnitude Dest, so the fold (or an
  equivalent bit-twiddle) must be preserved and ttnn-validated.

### 4.2 `signbit` (metal) — *sfpi fallback already exists*

`#ifndef DISABLE_SFPLOADMACRO` keeps the 1-cycle/row `SFPLOADMACRO` fast path;
`#ifdef DISABLE_SFPLOADMACRO` is **already a complete sfpi implementation** (float:
`shft(as<vUInt>(in), -31)` + cast; int32: logical right-shift by 31). Going 100% sfpi
is a one-line policy choice (always take the fallback) at the cost of ~1 → ~4–6
cycles/row. Recommendation: keep the macro path as default for perf; the sfpi path is
the reference/portable build.

### 4.3 `unary_max_min` (metal) — *float done, int32 blocked*

- **float:** `calculate_unary_max_min_float_body` is 100% sfpi
  (`v_if(scalar > a)` select); the `DISABLE_SFPLOADMACRO` path already uses it.
  Default path uses `SFPLOADMACRO` for 2 c/row.
- **int32/uint32 (blocked):** the body is raw `TTI_SFPSWAP` + `TTI_SFPNOT` even in the
  fallback. min/max on the **sign-magnitude** int Dest needs the bit-inversion trick;
  sfpi has no `SFPSWAP` wrapper and emulating it with `v_if` + manual sign-magnitude
  handling is complex and slow. Leave raw until sfpi exposes int swap/min-max.

### 4.4 `exp` / `recip` (metal) — *sfpi math exists, perf paths raw*

Both have **sfpi reference math** (`_sfpu_exp_*` fp32-accurate bodies;
`sfpu_reciprocal_iter`) plus **raw throughput paths** built on `SFPLOADMACRO`,
`lltt::replay`, `TTI_SFPARECIP`, and `SFPCONFIG` init. The `DISABLE_SFPLOADMACRO`
fallbacks are *slower plain-TTI loops, not sfpi*. Full sfpi conversion is *functionally*
possible for the fast paths but regresses throughput heavily (e.g. exp Schraudolph
~2.5 → ~8+ c/elem; recip loses 1/3/5-cycle macro scheduling) and `recip` additionally
needs the `SFPARECIP` seed which has no direct sfpi loop equivalent. Treat the macro
paths as intentionally raw.

### 4.5 `quant` (metal) — *partially feasible*

Compute is `SFPMAD` + `SFP_STOCH_RND` + `SFPCAST` recorded into `lltt::replay` slots,
with runtime-address `TT_SFPLOAD/STORE`. **Quick win:** replace
`_sfpu_load_imm32_(LREG2, zero_point)` with `vConstFloatPrgm*`/sfpi constant load. A
pure-sfpi fp32→fp32 `a*scale+zp` body is possible, but int8/uint8 output needs the
hardware `SFP_STOCH_RND` rounding and the sign-magnitude cast — both raw-only today —
so full conversion is blocked.

### 4.6 `typecast` (metal) — *mostly raw; several casts permanently raw*

Big mixed file. sfpi is already used for init constants (`vConstIntPrgm*`). Blockers:
`SFP_STOCH_RND` (rounding/saturation), lane condition-codes, `SFPEXEXP`/`SFPEXMAN`
bit-surgery casts, and `SFPSTORE_MODE_SWAP_HI_LO16`. A few casts (`fp32→fp16b`,
`uint32→uint16`) are **intentionally** raw for correctness (#46231/#46751 — masked
FP32 store), and the `int/uint↔fp` casts need the sign-magnitude fixup pipeline. Not a
practical full-conversion target without new sfpi intrinsics.

### 4.7 `reduce` (metal) — *~99% raw, minimal sfpi already*

Uses sfpi only for programmable constants (`vConstFloatPrgm0`, `vConstIntPrgm0`).
Everything else is `SFPTRANSP` + `SFPSHFT2` (cross-lane), `SFPSWAP` (branchless
max/min), `lltt::replay` (tree reduce), and `SFPLOADMACRO` column MAX/MIN. All of
these lack sfpi equivalents — blocked (see §6). Only trivially element-wise reduce
cases could ever move, and those don't exist here.

### 4.8 tt-llk `welfords`, `ema` — *math convertible, structure blocked*

The arithmetic (Welford MAD chain; `α·old + β·in` EMA) maps cleanly to `vFloat` /
`l_reg`, **but** both depend on `SFPTRANSP` to convert the face-major Dest layout to
row order, and `welfords` uses `lltt::replay` to avoid code bloat across the 24 recorded
row-variants. Without sfpi transpose these cannot go fully sfpi; low ROI.

### 4.9 tt-llk `generalized_moe_gate_topk_single_face` — *tail already sfpi*

The bitonic top-k sort core is raw (`SFPSWAP`/`SFPTRANSP`/`SFPCONFIG` index-tracking),
but the **normalization / softmax tail is already sfpi** (`vFloat`+`l_reg` reciprocal +
scale, `dst_reg` + `_sfpu_exp_21f_bf16_`). Next step is only to widen the sfpi coverage
of the sum+recip+mul tail; the sort core stays raw.

---

## 5. Fully raw kernels — conversion analysis

All of these are algorithmically built on hardware features sfpi does not expose, so
they are **blocked** for 100% SFPI today. Grouped by dominant blocker:

| Kernel | Layer | Dominant blocker(s) | Feasibility |
| --- | --- | --- | --- |
| `cumsum` | metal | `SFPTRANSP` (columnar prefix) + `lltt::replay` prefix chain | Blocked (hard) |
| `reshuffle_rows` | metal | `SFPTRANSP` row-select from 4-row group + runtime scatter addressing | Blocked (hard) |
| `reduce_custom` | tt-llk | `SFPSWAP` + `SFPTRANSP` + `lltt::replay` + RWC/addrmod control | Blocked (hard) |
| `binary_bcast` | tt-llk | sub-vector ROR broadcast (`SFPSHFT2`) + `SFPTRANSP` + replay | Blocked (hard) |
| `gcd` | metal | `TTI_REPLAY` ~30× iteration + CC negate/swap + `SFPLZ` + var-shift | Blocked (hard) |
| `lcm` | metal | GCD replay (above) + Newton reciprocal (`SFPMAD`/`EXEXP`/`SETEXP`) + `SFPMUL24` + `STOCH_RND` | Blocked (hard) |
| `mul_int32` | metal | **`SFPMUL24`** (no sfpi wrapper) + `SFPLOADMACRO` | Blocked (needs new intrinsic) |
| `mul_int` | tt-llk | **`SFPMUL24`** + `SFPLOADMACRO`/`SFPCONFIG` pipelining | Blocked (needs new intrinsic) |
| `binary_max_min` | metal | `SFPSWAP` + sign-magnitude int32 fixup (`SFPSETCC`) + `lltt::replay` | Blocked (sfpi conversion was tried and reverted on this branch) |
| `max_pool_indices` | metal | index-tracking `SFPCONFIG` + `SFPTRANSP`+`SFPSWAP` sort network + replay | Blocked (hard) |
| `where` | tt-llk | `SFPLOADMACRO` + lane-enable `SFPSETCC`/`SFPENCC` select pipeline | Blocked (perf); `v_if` semantics exist but not the scheduling |
| `topk` | tt-llk | full bitonic `SFPSWAP`+`SFPTRANSP` network + `SFPCONFIG` polarity + replay | Blocked (hard) |
| `topk_xl` | tt-llk | as `topk`, plus multi-window replay + MOP expander + lane-direction `SFPCONFIG` | Blocked (hard) |

Notes:
- `binary_max_min`: the sfpi conversion was attempted and **reverted** on this branch —
  the full-range UInt32 (`IS_UNSIGNED`) path could not preserve unsigned ordering on
  sign-magnitude Dest without bitwise `vInt` ops. tt-llk max/min *test coverage* was
  added instead (see PR commit 3).
- `where` is the closest to feasible: its logic is a conditional select that `v_if`
  expresses cleanly; only the macro/lane-enable *scheduling* is lost, so a
  correctness-equivalent (slower) sfpi version is possible if a portable fallback is
  wanted.

---

## 6. Cross-cutting blockers → the sfpi feature gaps

The same short list of missing sfpi primitives blocks the majority of the remaining
kernels. Ranked by how many kernels it would unblock:

1. **`SFPTRANSP` (cross-lane transpose)** — `cumsum`, `reduce`, `reduce_custom`,
   `reshuffle_rows`, `binary_bcast`, `ema`, `welfords`, `max_pool_indices`, `topk*`, MoE gate.
2. **`SFPSWAP` (compare-exchange / vector min-max / sort)** — `reduce`, `reduce_custom`,
   `unary_max_min` (int), `binary_max_min`, `max_pool_indices`, `topk*`, MoE gate.
3. **`lltt` replay / recorded microcode** — `cumsum`, `gcd`, `lcm`, `quant`, `reduce`,
   `reduce_custom`, `welfords`, `where`, `binary_bcast`, `topk*`, `exp`, `recip`.
4. **`SFPLOADMACRO` + `SFPCONFIG` scheduling** — `exp`, `recip`, `signbit`,
   `unary_max_min`, `typecast`, `mul_int`, `where`, `reduce`, `binary_max_min`.
5. **`SFPMUL24` (24-bit int multiply)** — `mul_int32`, `mul_int`, `lcm`.
6. **`SFP_STOCH_RND` (hardware stochastic/round-to-int)** — `quant`, `typecast`, `lcm`.
7. **Lane condition-codes (`SFPSETCC`/`SFPENCC`) & `SFPCONFIG` index-tracking** — `where`,
   `gcd`, `reduce` (signed avg), `max_pool_indices`, `topk*`.

If sfpi gained `transpose()`, a swap/compare-exchange primitive, and replay
record/replay wrappers, the bulk of the "fully raw" reduction/sort/broadcast kernels
would become convertible. Until then they are correctly categorized as
**performance-scheduled raw microcode** and should stay raw.

---

## 7. Recommended next steps (in priority order)

1. ~~**Land the quick wins** — sfpi LUT init for metal `tanh` + `tanh_derivative`
   (§3).~~ ✅ **Done.** Zero perf risk, closed two kernels using the pattern already
   proven on this branch.
2. **Finish `binary_comp`** — convert the ttnn-only UInt16 and int eq/ne raw paths
   (easy/medium); attempt the UInt32 MSB-fold in sfpi with ttnn validation (§4.1).
3. **Widen `quant`** — replace `_sfpu_load_imm32_` zero-point with an sfpi constant and
   sfpi-ify the fp32→fp32 body; leave int8/uint8 `STOCH_RND` raw (§4.5).
4. **Widen MoE-gate tail** — extend sfpi over the sum/recip/mul normalization; keep the
   sort core raw (§4.9).
5. **Document the rest as intentionally raw** — everything in §5 plus the macro fast
   paths in §4.4/§4.6/§4.7 depends on the sfpi gaps in §6. Track those as sfpi feature
   requests rather than per-kernel conversions.

---

*Generated from a full audit of the COMPLEX bucket on branch
`ldjurovic/bh_sfpu_complex`. Line numbers are indicative and refer to the state of the
files on this branch.*
