// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>

namespace ttnn::operations::transformer::sdpa::ring_joint {

// Balanced storage places natural coarse chunks [device, 2 * ring_size - 1 - device]
// in the first and second halves of each local sequence shard.
constexpr uint32_t balanced_global_tile(
    uint32_t local_tile, uint32_t device_index, uint32_t local_tile_rows, uint32_t ring_size) {
    const uint32_t half_tile_rows = local_tile_rows / 2;
    return local_tile < half_tile_rows
               ? device_index * half_tile_rows + local_tile
               : (2 * ring_size - 1 - device_index) * half_tile_rows + local_tile - half_tile_rows;
}

enum class SlidingKVSourceKind : uint8_t {
    LocalEarly,
    BackwardHalo,
    ForwardHalo,
    LocalLate,
    DenseRemote,
};

struct SlidingKVSourceRange {
    SlidingKVSourceKind source_kind = SlidingKVSourceKind::DenseRemote;
    uint32_t source_ring_id = 0;
    uint32_t first_k_chunk = 0;
    uint32_t last_k_chunk = 0;
    bool requires_lightweight_mask = false;
    bool requires_halo_wait = false;

    constexpr uint32_t k_chunk_count() const { return last_k_chunk - first_k_chunk; }
};

struct SlidingKChunkRef {
    uint32_t source_ring_id = 0;
    uint32_t source_k_chunk = 0;
};

// Shared host/device work plan for one balanced Q chunk. Besides the exact
// causal interval, populated plans contain the K-chunk ranges in natural
// sequence order. The fixed capacity covers every coarse region at the
// supported SP8 geometry without putting a dynamic container in device code.
struct SlidingQWorkPlan {
    static constexpr uint32_t max_source_ranges = 16;

    uint32_t global_q_start_tile = 0;
    uint32_t window_start_tile = 0;
    uint32_t window_end_tile = 0;
    std::array<SlidingKVSourceRange, max_source_ranges> source_ranges{};
    uint32_t source_range_count = 0;
    uint32_t total_k_chunk_count = 0;
    bool source_ranges_valid = false;

    constexpr bool k_chunk_intersects(
        uint32_t k_local_start_tile,
        uint32_t k_chunk_tile_rows,
        uint32_t k_device_index,
        uint32_t k_local_tile_rows,
        uint32_t ring_size) const {
        const uint32_t global_k_start_tile =
            balanced_global_tile(k_local_start_tile, k_device_index, k_local_tile_rows, ring_size);
        return global_k_start_tile < window_end_tile && global_k_start_tile + k_chunk_tile_rows > window_start_tile;
    }

    constexpr SlidingKChunkRef k_chunk_at(uint32_t work_index) const {
        for (uint32_t range_index = 0; range_index < source_range_count; ++range_index) {
            const auto& range = source_ranges[range_index];
            if (work_index < range.k_chunk_count()) {
                return SlidingKChunkRef{
                    .source_ring_id = range.source_ring_id,
                    .source_k_chunk = range.first_k_chunk + work_index,
                };
            }
            work_index -= range.k_chunk_count();
        }
        return {};
    }

    constexpr bool normalizes_after(uint32_t range_index) const {
        return source_range_count > 0 && range_index + 1 == source_range_count;
    }
};

constexpr SlidingQWorkPlan build_sliding_q_work_plan(
    uint32_t q_local_start_tile,
    uint32_t q_chunk_tile_rows,
    uint32_t q_device_index,
    uint32_t q_local_tile_rows,
    uint32_t ring_size,
    uint32_t sliding_window_tokens,
    uint32_t tile_height,
    uint32_t k_local_tile_rows = 0,
    uint32_t k_chunk_tile_rows = 0,
    uint32_t logical_k_tile_rows = 0) {
    const uint32_t global_q_start_tile =
        balanced_global_tile(q_local_start_tile, q_device_index, q_local_tile_rows, ring_size);
    const uint32_t left_window_tokens = sliding_window_tokens > 0 ? sliding_window_tokens - 1 : 0;
    const uint32_t left_window_tile_rows = tile_height == 0 ? 0 : (left_window_tokens + tile_height - 1) / tile_height;
    SlidingQWorkPlan plan;
    plan.global_q_start_tile = global_q_start_tile;
    plan.window_start_tile =
        global_q_start_tile > left_window_tile_rows ? global_q_start_tile - left_window_tile_rows : 0;
    plan.window_end_tile = global_q_start_tile + q_chunk_tile_rows;

    if (k_local_tile_rows == 0 || k_chunk_tile_rows == 0 || ring_size == 0) {
        return plan;
    }

    const uint32_t q_half_tile_rows = q_local_tile_rows / 2;
    const uint32_t k_half_tile_rows = k_local_tile_rows / 2;
    const bool q_chunk_crosses_balanced_half =
        q_local_start_tile < q_half_tile_rows && q_local_start_tile + q_chunk_tile_rows > q_half_tile_rows;
    if (q_half_tile_rows == 0 || k_half_tile_rows == 0 || k_half_tile_rows % k_chunk_tile_rows != 0 ||
        q_chunk_crosses_balanced_half) {
        return plan;
    }

    const uint32_t padded_k_tile_rows = ring_size * k_local_tile_rows;
    const uint32_t logical_end =
        logical_k_tile_rows == 0 || logical_k_tile_rows > padded_k_tile_rows ? padded_k_tile_rows : logical_k_tile_rows;
    const uint32_t clipped_window_start = plan.window_start_tile < logical_end ? plan.window_start_tile : logical_end;
    const uint32_t clipped_window_end = plan.window_end_tile < logical_end ? plan.window_end_tile : logical_end;
    plan.source_ranges_valid = true;
    if (clipped_window_start >= clipped_window_end) {
        return plan;
    }

    const uint32_t first_coarse_region = clipped_window_start / k_half_tile_rows;
    const uint32_t last_coarse_region = (clipped_window_end - 1) / k_half_tile_rows;
    for (uint32_t coarse_region = first_coarse_region; coarse_region <= last_coarse_region; ++coarse_region) {
        if (plan.source_range_count == SlidingQWorkPlan::max_source_ranges) {
            plan.source_ranges_valid = false;
            plan.source_range_count = 0;
            plan.total_k_chunk_count = 0;
            return plan;
        }

        const bool early_region = coarse_region < ring_size;
        const uint32_t source_ring_id = early_region ? coarse_region : 2 * ring_size - 1 - coarse_region;
        const uint32_t source_local_base = early_region ? 0 : k_half_tile_rows;
        const uint32_t coarse_global_start = coarse_region * k_half_tile_rows;
        const uint32_t range_global_start =
            clipped_window_start > coarse_global_start ? clipped_window_start : coarse_global_start;
        const uint32_t coarse_global_end = coarse_global_start + k_half_tile_rows;
        const uint32_t range_global_end =
            clipped_window_end < coarse_global_end ? clipped_window_end : coarse_global_end;
        const uint32_t range_local_start = source_local_base + range_global_start - coarse_global_start;
        const uint32_t range_local_end = source_local_base + range_global_end - coarse_global_start;
        const uint32_t first_k_chunk = range_local_start / k_chunk_tile_rows;
        const uint32_t last_k_chunk = (range_local_end + k_chunk_tile_rows - 1) / k_chunk_tile_rows;

        SlidingKVSourceKind source_kind = SlidingKVSourceKind::DenseRemote;
        if (source_ring_id == q_device_index) {
            source_kind = early_region ? SlidingKVSourceKind::LocalEarly : SlidingKVSourceKind::LocalLate;
        } else if (source_ring_id + 1 == q_device_index) {
            source_kind = SlidingKVSourceKind::BackwardHalo;
        } else if (source_ring_id == q_device_index + 1) {
            source_kind = SlidingKVSourceKind::ForwardHalo;
        }

        const uint32_t first_chunk_global_start =
            coarse_global_start + first_k_chunk * k_chunk_tile_rows - source_local_base;
        const uint32_t last_chunk_global_end =
            coarse_global_start + last_k_chunk * k_chunk_tile_rows - source_local_base;
        auto& range = plan.source_ranges[plan.source_range_count++];
        range = SlidingKVSourceRange{
            .source_kind = source_kind,
            .source_ring_id = source_ring_id,
            .first_k_chunk = first_k_chunk,
            .last_k_chunk = last_k_chunk,
            .requires_lightweight_mask = first_chunk_global_start < plan.window_start_tile ||
                                         last_chunk_global_end > plan.window_end_tile ||
                                         last_chunk_global_end > logical_end,
            .requires_halo_wait = source_ring_id != q_device_index,
        };
        plan.total_k_chunk_count += range.k_chunk_count();
    }
    return plan;
}

// Chunked prefill stores each global Q-sized group as one local slab per ring
// device, with consecutive groups packed back-to-back in each device's cache:
//
//   global K tile = group * (ring_size * q_local_tile_rows)
//                 + device * q_local_tile_rows + tile_within_slab
//
// The current Q group is the final complete group ending at logical_k_tile_rows.
// Unlike balanced full prefill, a causal window can therefore need only the
// local slab and the cyclic predecessor's tail (device 0 consumes the final
// device's tail from the preceding group).
constexpr SlidingQWorkPlan build_chunked_sliding_q_work_plan(
    uint32_t q_local_start_tile,
    uint32_t q_chunk_tile_rows,
    uint32_t q_device_index,
    uint32_t q_local_tile_rows,
    uint32_t ring_size,
    uint32_t sliding_window_tokens,
    uint32_t tile_height,
    uint32_t k_local_tile_rows,
    uint32_t k_chunk_tile_rows,
    uint32_t logical_k_tile_rows) {
    SlidingQWorkPlan plan;
    if (q_local_tile_rows == 0 || ring_size == 0 || k_chunk_tile_rows == 0 ||
        q_local_tile_rows % k_chunk_tile_rows != 0) {
        return plan;
    }

    const uint32_t q_group_tile_rows = ring_size * q_local_tile_rows;
    if (logical_k_tile_rows < q_group_tile_rows || q_local_start_tile + q_chunk_tile_rows > q_local_tile_rows) {
        return plan;
    }

    const uint32_t current_q_group_start = logical_k_tile_rows - q_group_tile_rows;
    plan.global_q_start_tile = current_q_group_start + q_device_index * q_local_tile_rows + q_local_start_tile;
    const uint32_t left_window_tokens = sliding_window_tokens > 0 ? sliding_window_tokens - 1 : 0;
    const uint32_t left_window_tile_rows = tile_height == 0 ? 0 : (left_window_tokens + tile_height - 1) / tile_height;
    plan.window_start_tile =
        plan.global_q_start_tile > left_window_tile_rows ? plan.global_q_start_tile - left_window_tile_rows : 0;
    plan.window_end_tile = plan.global_q_start_tile + q_chunk_tile_rows;

    const uint32_t clipped_window_start =
        plan.window_start_tile < logical_k_tile_rows ? plan.window_start_tile : logical_k_tile_rows;
    const uint32_t clipped_window_end =
        plan.window_end_tile < logical_k_tile_rows ? plan.window_end_tile : logical_k_tile_rows;
    plan.source_ranges_valid = true;
    if (clipped_window_start >= clipped_window_end) {
        return plan;
    }

    const uint32_t first_slab = clipped_window_start / q_local_tile_rows;
    const uint32_t last_slab = (clipped_window_end - 1) / q_local_tile_rows;
    for (uint32_t slab = first_slab; slab <= last_slab; ++slab) {
        if (plan.source_range_count == SlidingQWorkPlan::max_source_ranges) {
            plan.source_ranges_valid = false;
            plan.source_range_count = 0;
            plan.total_k_chunk_count = 0;
            return plan;
        }

        const uint32_t source_ring_id = slab % ring_size;
        const uint32_t source_group = slab / ring_size;
        const uint32_t slab_global_start = slab * q_local_tile_rows;
        const uint32_t range_global_start =
            clipped_window_start > slab_global_start ? clipped_window_start : slab_global_start;
        const uint32_t slab_global_end = slab_global_start + q_local_tile_rows;
        const uint32_t range_global_end = clipped_window_end < slab_global_end ? clipped_window_end : slab_global_end;
        const uint32_t source_local_base = source_group * q_local_tile_rows;
        const uint32_t range_local_start = source_local_base + range_global_start - slab_global_start;
        const uint32_t range_local_end = source_local_base + range_global_end - slab_global_start;
        if (range_local_start >= k_local_tile_rows) {
            continue;
        }
        const uint32_t clipped_range_local_end =
            range_local_end < k_local_tile_rows ? range_local_end : k_local_tile_rows;
        if (range_local_start >= clipped_range_local_end) {
            continue;
        }

        const uint32_t first_k_chunk = range_local_start / k_chunk_tile_rows;
        const uint32_t last_k_chunk = (clipped_range_local_end + k_chunk_tile_rows - 1) / k_chunk_tile_rows;
        const bool source_is_local = source_ring_id == q_device_index;
        auto& range = plan.source_ranges[plan.source_range_count++];
        range = SlidingKVSourceRange{
            .source_kind = source_is_local ? SlidingKVSourceKind::LocalEarly : SlidingKVSourceKind::BackwardHalo,
            .source_ring_id = source_ring_id,
            .first_k_chunk = first_k_chunk,
            .last_k_chunk = last_k_chunk,
            .requires_lightweight_mask = first_k_chunk * k_chunk_tile_rows < range_local_start ||
                                         last_k_chunk * k_chunk_tile_rows > clipped_range_local_end,
            .requires_halo_wait = !source_is_local,
        };
        plan.total_k_chunk_count += range.k_chunk_count();
    }
    return plan;
}

constexpr SlidingQWorkPlan build_ring_sliding_q_work_plan(
    bool is_chunked,
    uint32_t q_local_start_tile,
    uint32_t q_chunk_tile_rows,
    uint32_t q_device_index,
    uint32_t q_local_tile_rows,
    uint32_t ring_size,
    uint32_t sliding_window_tokens,
    uint32_t tile_height,
    uint32_t k_local_tile_rows,
    uint32_t k_chunk_tile_rows,
    uint32_t logical_k_tile_rows) {
    return is_chunked ? build_chunked_sliding_q_work_plan(
                            q_local_start_tile,
                            q_chunk_tile_rows,
                            q_device_index,
                            q_local_tile_rows,
                            ring_size,
                            sliding_window_tokens,
                            tile_height,
                            k_local_tile_rows,
                            k_chunk_tile_rows,
                            logical_k_tile_rows)
                      : build_sliding_q_work_plan(
                            q_local_start_tile,
                            q_chunk_tile_rows,
                            q_device_index,
                            q_local_tile_rows,
                            ring_size,
                            sliding_window_tokens,
                            tile_height,
                            k_local_tile_rows,
                            k_chunk_tile_rows,
                            logical_k_tile_rows);
}

struct SlidingQRangeDependencies {
    uint32_t remote_source_ring_mask = 0;
    bool valid = true;
};

// Union the remote K/V owners referenced by a contiguous range of local Q chunks.
// The host scheduler uses this to make each reader wait only for halos consumed by
// its own work. A false `valid` result requires the caller to use its conservative
// device-wide dependency mask.
constexpr SlidingQRangeDependencies build_sliding_q_range_dependencies(
    uint32_t first_q_chunk,
    uint32_t q_chunk_count,
    uint32_t q_chunk_tile_rows,
    uint32_t q_device_index,
    uint32_t q_local_tile_rows,
    uint32_t ring_size,
    uint32_t sliding_window_tokens,
    uint32_t tile_height,
    uint32_t k_local_tile_rows,
    uint32_t k_chunk_tile_rows,
    uint32_t logical_k_tile_rows) {
    SlidingQRangeDependencies dependencies;
    for (uint32_t q_offset = 0; q_offset < q_chunk_count; ++q_offset) {
        const auto plan = build_sliding_q_work_plan(
            (first_q_chunk + q_offset) * q_chunk_tile_rows,
            q_chunk_tile_rows,
            q_device_index,
            q_local_tile_rows,
            ring_size,
            sliding_window_tokens,
            tile_height,
            k_local_tile_rows,
            k_chunk_tile_rows,
            logical_k_tile_rows);
        if (!plan.source_ranges_valid) {
            dependencies.valid = false;
            dependencies.remote_source_ring_mask = 0;
            return dependencies;
        }
        for (uint32_t range_index = 0; range_index < plan.source_range_count; ++range_index) {
            const auto& range = plan.source_ranges[range_index];
            if (!range.requires_halo_wait) {
                continue;
            }
            if (range.source_ring_id >= 32) {
                dependencies.valid = false;
                dependencies.remote_source_ring_mask = 0;
                return dependencies;
            }
            dependencies.remote_source_ring_mask |= 1u << range.source_ring_id;
        }
    }
    return dependencies;
}

constexpr SlidingQRangeDependencies build_ring_sliding_q_range_dependencies(
    bool is_chunked,
    uint32_t first_q_chunk,
    uint32_t q_chunk_count,
    uint32_t q_chunk_tile_rows,
    uint32_t q_device_index,
    uint32_t q_local_tile_rows,
    uint32_t ring_size,
    uint32_t sliding_window_tokens,
    uint32_t tile_height,
    uint32_t k_local_tile_rows,
    uint32_t k_chunk_tile_rows,
    uint32_t logical_k_tile_rows) {
    SlidingQRangeDependencies dependencies;
    for (uint32_t q_offset = 0; q_offset < q_chunk_count; ++q_offset) {
        const auto plan = build_ring_sliding_q_work_plan(
            is_chunked,
            (first_q_chunk + q_offset) * q_chunk_tile_rows,
            q_chunk_tile_rows,
            q_device_index,
            q_local_tile_rows,
            ring_size,
            sliding_window_tokens,
            tile_height,
            k_local_tile_rows,
            k_chunk_tile_rows,
            logical_k_tile_rows);
        if (!plan.source_ranges_valid) {
            dependencies.valid = false;
            dependencies.remote_source_ring_mask = 0;
            return dependencies;
        }
        for (uint32_t range_index = 0; range_index < plan.source_range_count; ++range_index) {
            const auto& range = plan.source_ranges[range_index];
            if (!range.requires_halo_wait) {
                continue;
            }
            if (range.source_ring_id >= 32) {
                dependencies.valid = false;
                dependencies.remote_source_ring_mask = 0;
                return dependencies;
            }
            dependencies.remote_source_ring_mask |= 1u << range.source_ring_id;
        }
    }
    return dependencies;
}

// Host-side description of the only remote K/V rows needed by balanced causal
// sliding attention. Balanced placement gives each SP device two sequence
// halves:
//
//   early half: coarse region device_index
//   late half:  coarse region 2 * ring_size - 1 - device_index
//
// A causal window can therefore cross only two remote boundaries. The early
// half needs the previous device's early tail, while the late half needs the
// next device's late tail. Sending the reciprocal tails one hop is sufficient.
struct SlidingHaloLayout {
    uint32_t local_tile_rows = 0;
    uint32_t half_tile_rows = 0;
    uint32_t halo_tile_rows = 0;
    uint32_t early_tail_start_tile = 0;
    uint32_t late_tail_start_tile = 0;
    uint32_t ring_size = 0;

    // A halo equal to or larger than a balanced half overlaps local ownership.
    // Keep the dense collective as the correctness fallback for that geometry.
    bool uses_dense_fallback = false;

    constexpr bool uses_neighbor_halo() const { return ring_size > 1 && halo_tile_rows > 0 && !uses_dense_fallback; }

    constexpr bool sends_early_tail_to_next(uint32_t device_index) const {
        return uses_neighbor_halo() && device_index + 1 < ring_size;
    }

    constexpr bool sends_late_tail_to_previous(uint32_t device_index) const {
        return uses_neighbor_halo() && device_index > 0;
    }

    constexpr bool receives_early_tail_from_previous(uint32_t device_index) const {
        return uses_neighbor_halo() && device_index > 0;
    }

    constexpr bool receives_late_tail_from_next(uint32_t device_index) const {
        return uses_neighbor_halo() && device_index + 1 < ring_size;
    }

    constexpr uint32_t max_remote_tile_rows_per_tensor(uint32_t device_index) const {
        return (sends_early_tail_to_next(device_index) ? halo_tile_rows : 0) +
               (sends_late_tail_to_previous(device_index) ? halo_tile_rows : 0);
    }

    constexpr uint64_t max_remote_payload_bytes(
        uint32_t device_index,
        uint32_t batch_size,
        uint32_t head_count,
        uint32_t width_tiles,
        uint32_t tile_bytes,
        uint32_t tensor_count) const {
        return static_cast<uint64_t>(max_remote_tile_rows_per_tensor(device_index)) * batch_size * head_count *
               width_tiles * tile_bytes * tensor_count;
    }

    constexpr uint32_t minimum_compact_tile_rows() const { return 2 * halo_tile_rows; }

    constexpr uint32_t compact_previous_source_start_tile() const { return 0; }

    constexpr uint32_t compact_next_source_start_tile(uint32_t compact_buffer_tile_rows) const {
        return compact_buffer_tile_rows / 2;
    }

    constexpr uint32_t compact_remote_tile(
        uint32_t device_index,
        uint32_t source_ring_id,
        uint32_t source_local_tile,
        uint32_t compact_buffer_tile_rows) const {
        return source_ring_id + 1 == device_index
                   ? compact_previous_source_start_tile() + source_local_tile - early_tail_start_tile
                   : compact_next_source_start_tile(compact_buffer_tile_rows) + source_local_tile -
                         late_tail_start_tile;
    }

    // Enumerate exactly the K/V owners whose rows can be present locally after
    // the halo exchange. Keep the local owner first so the reader retains its
    // local-DRAM fast path. Dense fallback preserves the original all-owner
    // enumeration.
    constexpr uint32_t kv_source_count(uint32_t device_index) const {
        if (uses_dense_fallback) {
            return ring_size;
        }
        return 1 + (receives_early_tail_from_previous(device_index) ? 1 : 0) +
               (receives_late_tail_from_next(device_index) ? 1 : 0);
    }

    constexpr uint32_t kv_source_ring_id(uint32_t device_index, uint32_t source_index) const {
        if (uses_dense_fallback) {
            return source_index;
        }
        if (source_index == 0) {
            return device_index;
        }
        if (receives_early_tail_from_previous(device_index)) {
            if (source_index == 1) {
                return device_index - 1;
            }
            source_index--;
        }
        return device_index + source_index;
    }
};

constexpr uint32_t round_up_to_multiple(uint32_t value, uint32_t multiple) {
    return value == 0 ? 0 : ((value + multiple - 1) / multiple) * multiple;
}

constexpr SlidingHaloLayout build_sliding_halo_layout(
    uint32_t local_tile_rows,
    uint32_t k_chunk_tile_rows,
    uint32_t sliding_window_tokens,
    uint32_t tile_height,
    uint32_t ring_size) {
    SlidingHaloLayout layout;
    layout.local_tile_rows = local_tile_rows;
    layout.half_tile_rows = local_tile_rows / 2;
    layout.ring_size = ring_size;

    const uint32_t left_window_tokens = sliding_window_tokens > 0 ? sliding_window_tokens - 1 : 0;
    const uint32_t k_chunk_tokens = k_chunk_tile_rows * tile_height;
    const uint32_t halo_tokens = round_up_to_multiple(left_window_tokens, k_chunk_tokens);
    layout.halo_tile_rows = tile_height == 0 ? 0 : halo_tokens / tile_height;
    layout.uses_dense_fallback =
        ring_size > 1 && layout.halo_tile_rows > 0 && layout.halo_tile_rows >= layout.half_tile_rows;

    if (!layout.uses_dense_fallback && layout.halo_tile_rows <= layout.half_tile_rows) {
        layout.early_tail_start_tile = layout.half_tile_rows - layout.halo_tile_rows;
        layout.late_tail_start_tile = layout.local_tile_rows - layout.halo_tile_rows;
    }
    return layout;
}

struct ChunkedSlidingHaloLayout {
    uint32_t q_local_tile_rows = 0;
    uint32_t k_local_tile_rows = 0;
    uint32_t halo_tile_rows = 0;
    uint32_t current_group = 0;
    uint32_t ring_size = 0;
    bool uses_dense_fallback = false;

    constexpr bool uses_neighbor_halo() const { return ring_size > 1 && halo_tile_rows > 0 && !uses_dense_fallback; }

    // Every source sends one tail to its cyclic successor. The final device's
    // successor is device 0, so that payload comes from the preceding group.
    constexpr uint32_t send_tail_start_tile(uint32_t source_device) const {
        const uint32_t source_group = source_device + 1 == ring_size ? current_group - 1 : current_group;
        return source_group * q_local_tile_rows + q_local_tile_rows - halo_tile_rows;
    }

    constexpr uint32_t receive_tail_start_tile(uint32_t destination_device) const {
        const uint32_t source_group = destination_device == 0 ? current_group - 1 : current_group;
        return source_group * q_local_tile_rows + q_local_tile_rows - halo_tile_rows;
    }

    constexpr uint32_t predecessor(uint32_t destination_device) const {
        return destination_device == 0 ? ring_size - 1 : destination_device - 1;
    }

    constexpr uint32_t compact_remote_tile(uint32_t destination_device, uint32_t source_local_tile) const {
        return source_local_tile - receive_tail_start_tile(destination_device);
    }

    constexpr uint32_t minimum_compact_tile_rows() const { return 2 * halo_tile_rows; }
};

constexpr ChunkedSlidingHaloLayout build_chunked_sliding_halo_layout(
    uint32_t q_local_tile_rows,
    uint32_t k_local_tile_rows,
    uint32_t k_chunk_tile_rows,
    uint32_t sliding_window_tokens,
    uint32_t tile_height,
    uint32_t ring_size,
    uint32_t logical_k_tile_rows) {
    ChunkedSlidingHaloLayout layout;
    layout.q_local_tile_rows = q_local_tile_rows;
    layout.k_local_tile_rows = k_local_tile_rows;
    layout.ring_size = ring_size;
    const uint32_t q_group_tile_rows = q_local_tile_rows * ring_size;
    if (q_group_tile_rows == 0 || logical_k_tile_rows < q_group_tile_rows) {
        layout.uses_dense_fallback = ring_size > 1;
        return layout;
    }

    layout.current_group = logical_k_tile_rows / q_group_tile_rows - 1;
    const uint32_t left_window_tokens = sliding_window_tokens > 0 ? sliding_window_tokens - 1 : 0;
    const uint32_t k_chunk_tokens = k_chunk_tile_rows * tile_height;
    const uint32_t halo_tokens = round_up_to_multiple(left_window_tokens, k_chunk_tokens);
    layout.halo_tile_rows = tile_height == 0 ? 0 : halo_tokens / tile_height;
    layout.uses_dense_fallback =
        ring_size > 1 && (layout.current_group == 0 || layout.halo_tile_rows > q_local_tile_rows ||
                          layout.send_tail_start_tile(ring_size - 1) + layout.halo_tile_rows > k_local_tile_rows);
    return layout;
}

}  // namespace ttnn::operations::transformer::sdpa::ring_joint
