// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2025 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

// Truncate toward zero purely in sfpi: reuse _round_even_'s 2**23 trick to round |v|, then
// step back toward zero. |v| >= 2**23 and NaN have no fractional part and pass through; copysgn
// preserves sign, so +/-0 and negatives are handled correctly.

#pragma once

#include <array>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "sfpi.h"

namespace ckernel
{
namespace sfpu
{

// Truncate toward zero, purely in sfpi. Mirror _round_even_'s 2**23 exponent trick to
// round |v| to the nearest integer, then step back toward zero so |result| <= |v|. Every
// fp32 with |v| < 2**23 is covered exactly (unlike an int16/int32 round-trip, which caps
// the representable magnitude and silently passes non-integers back unchanged). Values with
// |v| >= 2**23 (including +/-inf) already have no fractional part, and NaN (exp == 128)
// lands in the same pass-through branch, so both are returned unchanged; copysgn preserves
// the sign of +/-0 and negative results.
sfpi_inline sfpi::vFloat _trunc_body_(sfpi::vFloat v)
{
    sfpi::vFloat mag = sfpi::setsgn(v, 0); // |v|

    // For all 0 <= x < 2**23, (x + 2**23) - 2**23 rounds x to the nearest integer.
    sfpi::vFloat tmp = mag;
    tmp += 0x1.p23f;
    sfpi::vInt exp = sfpi::exexp(v);
    tmp += -0x1.p23f;

    // Round-to-nearest may overshoot the magnitude; step back down toward zero.
    v_if (tmp > mag)
    {
        tmp = tmp - 1.0f;
    }
    v_endif;

    // |v| >= 2**23 (incl. +/-inf) and NaN have no fractional part -> pass through unchanged.
    sfpi::vFloat result = v;
    v_if (exp < 23)
    {
        result = sfpi::copysgn(tmp, v);
    }
    v_endif;

    return result;
}

// Floor: round toward -inf. Equal to trunc for non-negative inputs; for negative
// non-integers trunc rounds up (toward zero), so subtract one.
sfpi_inline sfpi::vFloat _floor_body_(sfpi::vFloat v)
{
    sfpi::vFloat t      = _trunc_body_(v);
    sfpi::vFloat result = t;
    v_if (t > v)
    {
        result = t - 1;
    }
    v_endif;
    return result;
}

// Ceil: round toward +inf. Equal to trunc for non-positive inputs; for positive
// non-integers trunc rounds down (toward zero), so add one.
sfpi_inline sfpi::vFloat _ceil_body_(sfpi::vFloat v)
{
    sfpi::vFloat t      = _trunc_body_(v);
    sfpi::vFloat result = t;
    v_if (t < v)
    {
        result = t + 1;
    }
    v_endif;
    return result;
}

inline constexpr std::array<float, 84> PRECOMPUTED_POW10_TABLE = {
    1e-45F, 1e-44F, 1e-43F, 1e-42F, 1e-41F, 1e-40F, 1e-39F, 1e-38F, 1e-37F, 1e-36F, 1e-35F, 1e-34F, 1e-33F, 1e-32F, 1e-31F, 1e-30F, 1e-29F,
    1e-28F, 1e-27F, 1e-26F, 1e-25F, 1e-24F, 1e-23F, 1e-22F, 1e-21F, 1e-20F, 1e-19F, 1e-18F, 1e-17F, 1e-16F, 1e-15F, 1e-14F, 1e-13F, 1e-12F,
    1e-11F, 1e-10F, 1e-9F,  1e-8F,  1e-7F,  1e-6F,  1e-5F,  1e-4F,  1e-3F,  1e-2F,  1e-1F,  1e0F,   1e1F,   1e2F,   1e3F,   1e4F,   1e5F,
    1e6F,   1e7F,   1e8F,   1e9F,   1e10F,  1e11F,  1e12F,  1e13F,  1e14F,  1e15F,  1e16F,  1e17F,  1e18F,  1e19F,  1e20F,  1e21F,  1e22F,
    1e23F,  1e24F,  1e25F,  1e26F,  1e27F,  1e28F,  1e29F,  1e30F,  1e31F,  1e32F,  1e33F,  1e34F,  1e35F,  1e36F,  1e37F,  1e38F,
};

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
sfpi_inline void _calculate_floor_()
{
    for (int d = 0; d < ITERATIONS; d++)
    {
        sfpi::dst_reg[0] = _floor_body_(sfpi::dst_reg[0]);
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
sfpi_inline void _calculate_ceil_()
{
    for (int d = 0; d < ITERATIONS; d++)
    {
        sfpi::dst_reg[0] = _ceil_body_(sfpi::dst_reg[0]);
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
sfpi_inline void _calculate_trunc_()
{
    for (int d = 0; d < ITERATIONS; d++)
    {
        sfpi::dst_reg[0] = _trunc_body_(sfpi::dst_reg[0]);
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
sfpi_inline void _calculate_frac_()
{
    for (int d = 0; d < ITERATIONS; d++)
    {
        sfpi::vFloat x   = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = x - _trunc_body_(x);
        sfpi::dst_reg++;
    }
}

sfpi_inline sfpi::vFloat _round_even_(sfpi::vFloat v)
{
    // Create a temporary copy tmp = abs(v).
    sfpi::vFloat tmp = sfpi::setsgn(v, 0);
    // For all 0 ≤ x < 2**23, x + 2**23 will shift out the fractional part with round-to-nearest-even.
    tmp += 0x1.p23f;
    // Hide SFPNOP; extract exponent.
    sfpi::vInt exp = sfpi::exexp(v);
    // Subtract 2**23 to restore exponent.
    tmp += -0x1.p23f;
    // Hide SFPNOP; check exponent.  If x ≥ 2**23, then there is no fractional part.
    v_if (exp < 23)
    {
        // v.{Exp,Man}=tmp.{Exp,Man}; retaining original sign.
        v = sfpi::copysgn(tmp, v);
    }
    v_endif;
    return v;
}

template <bool APPROXIMATE, int ITERATIONS = 8>
void _calculate_round_(const int decimals)
{
    const auto exp10i = [](int n)
    {
        if (n > 38) // 38 is max decimal places float32 can store for positive values
        {
            return 1.0F / 0.0F;
        }

        if (n < -45) // 45 is max decimal places float32 can store for negative values
        {
            return 0.0F;
        }

        return PRECOMPUTED_POW10_TABLE[n + 45];
    };

    const sfpi::vFloat coeff   = exp10i(decimals);
    const sfpi::vFloat inverse = exp10i(-decimals);

    for (int d = 0; d < ITERATIONS; ++d)
    {
        sfpi::vFloat v      = sfpi::dst_reg[0];
        sfpi::vFloat result = inverse * _round_even_(v * coeff);
        sfpi::dst_reg[0]    = result;
        sfpi::dst_reg++;
    }
}

// Performs stochastic rounding of values in DST from fp32 to fp16b format.
template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
sfpi_inline void _calculate_stochastic_round_()
{
#pragma GCC unroll ITERATIONS
    for (int d = 0; d < ITERATIONS; d++)
    {
        sfpi::vFloat x   = sfpi::dst_reg[0];
        x                = sfpi::convert<sfpi::vFloat16b>(x, sfpi::RoundMode::NearestStochastic);
        sfpi::dst_reg[0] = x;
        sfpi::dst_reg++;
    }
}

} // namespace sfpu
} // namespace ckernel
