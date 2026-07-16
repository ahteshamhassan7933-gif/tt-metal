// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <vector>

#include "ttnn/operations/transformer/sdpa/device/sliding_gqa_schedule.hpp"
#include "ttnn/operations/transformer/sdpa/device/sliding_halo_layout.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/ring_joint_chain_layout.hpp"

namespace {

namespace ring_joint = ttnn::operations::transformer::sdpa::ring_joint;

TEST(RingJointSlidingHaloLayout, ProductionWindowUsesOneKChunkPerHalf) {
    constexpr auto layout = ring_joint::build_sliding_halo_layout(
        /*local_tile_rows=*/1024,
        /*k_chunk_tile_rows=*/2,
        /*sliding_window_tokens=*/128,
        /*tile_height=*/32,
        /*ring_size=*/4);

    EXPECT_TRUE(layout.uses_neighbor_halo());
    EXPECT_FALSE(layout.uses_dense_fallback);
    EXPECT_EQ(layout.half_tile_rows, 512u);
    EXPECT_EQ(layout.halo_tile_rows, 4u);
    EXPECT_EQ(layout.early_tail_start_tile, 508u);
    EXPECT_EQ(layout.late_tail_start_tile, 1020u);
    EXPECT_EQ(
        layout.max_remote_payload_bytes(
            /*device_index=*/1,
            /*batch_size=*/1,
            /*head_count=*/1,
            /*width_tiles=*/2,
            /*tile_bytes=*/2048,
            /*tensor_count=*/2),
        64u * 1024u);
}

TEST(RingJointSlidingHaloLayout, DirectionalBoundariesDoNotWrap) {
    constexpr auto layout = ring_joint::build_sliding_halo_layout(1024, 2, 128, 32, 4);

    EXPECT_TRUE(layout.sends_early_tail_to_next(0));
    EXPECT_FALSE(layout.sends_late_tail_to_previous(0));
    EXPECT_EQ(layout.max_remote_tile_rows_per_tensor(0), 4u);

    EXPECT_TRUE(layout.sends_early_tail_to_next(1));
    EXPECT_TRUE(layout.sends_late_tail_to_previous(1));
    EXPECT_EQ(layout.max_remote_tile_rows_per_tensor(1), 8u);

    EXPECT_FALSE(layout.sends_early_tail_to_next(3));
    EXPECT_TRUE(layout.sends_late_tail_to_previous(3));
    EXPECT_EQ(layout.max_remote_tile_rows_per_tensor(3), 4u);

    EXPECT_EQ(layout.kv_source_count(0), 2u);
    EXPECT_EQ(layout.kv_source_ring_id(0, 0), 0u);
    EXPECT_EQ(layout.kv_source_ring_id(0, 1), 1u);
    EXPECT_EQ(layout.kv_source_count(1), 3u);
    EXPECT_EQ(layout.kv_source_ring_id(1, 0), 1u);
    EXPECT_EQ(layout.kv_source_ring_id(1, 1), 0u);
    EXPECT_EQ(layout.kv_source_ring_id(1, 2), 2u);
    EXPECT_EQ(layout.kv_source_count(3), 2u);
    EXPECT_EQ(layout.kv_source_ring_id(3, 0), 3u);
    EXPECT_EQ(layout.kv_source_ring_id(3, 1), 2u);
}

TEST(RingJointSlidingHaloLayout, CompactSlotsMapNeighborRowsWithoutGlobalOffsets) {
    constexpr auto layout = ring_joint::build_sliding_halo_layout(1024, 4, 128, 32, 4);
    constexpr uint32_t compact_buffer_tile_rows = 32;

    EXPECT_EQ(layout.minimum_compact_tile_rows(), 8u);
    EXPECT_EQ(layout.compact_previous_source_start_tile(), 0u);
    EXPECT_EQ(layout.compact_next_source_start_tile(compact_buffer_tile_rows), 16u);
    EXPECT_EQ(
        layout.compact_remote_tile(
            /*device_index=*/2,
            /*source_ring_id=*/1,
            layout.early_tail_start_tile,
            compact_buffer_tile_rows),
        0u);
    EXPECT_EQ(
        layout.compact_remote_tile(
            /*device_index=*/2,
            /*source_ring_id=*/3,
            layout.late_tail_start_tile,
            compact_buffer_tile_rows),
        16u);
}

TEST(RingJointSlidingHaloLayout, WindowOneNeedsNoRemotePayload) {
    constexpr auto layout = ring_joint::build_sliding_halo_layout(1024, 2, 1, 32, 8);
    EXPECT_FALSE(layout.uses_neighbor_halo());
    EXPECT_FALSE(layout.uses_dense_fallback);
    EXPECT_EQ(layout.halo_tile_rows, 0u);
    EXPECT_EQ(layout.kv_source_count(4), 1u);
    EXPECT_EQ(layout.kv_source_ring_id(4, 0), 4u);
}

TEST(RingJointSlidingHaloLayout, RoundsReachToKChunkGranularity) {
    constexpr auto layout_31 = ring_joint::build_sliding_halo_layout(1024, 2, 31, 32, 8);
    constexpr auto layout_129 = ring_joint::build_sliding_halo_layout(1024, 2, 129, 32, 8);

    EXPECT_EQ(layout_31.halo_tile_rows, 2u);
    EXPECT_EQ(layout_129.halo_tile_rows, 4u);
}

TEST(RingJointSlidingHaloLayout, RingOneCompilesToNoTransport) {
    constexpr auto layout = ring_joint::build_sliding_halo_layout(1024, 2, 128, 32, 1);
    EXPECT_FALSE(layout.uses_neighbor_halo());
    EXPECT_FALSE(layout.sends_early_tail_to_next(0));
    EXPECT_FALSE(layout.sends_late_tail_to_previous(0));
}

TEST(RingJointSlidingHaloLayout, FallsBackWhenHaloCoversBalancedHalf) {
    constexpr auto exact_half = ring_joint::build_sliding_halo_layout(16, 4, 257, 32, 4);
    constexpr auto larger_than_half = ring_joint::build_sliding_halo_layout(16, 4, 385, 32, 4);

    EXPECT_TRUE(exact_half.uses_dense_fallback);
    EXPECT_FALSE(exact_half.uses_neighbor_halo());
    EXPECT_TRUE(larger_than_half.uses_dense_fallback);
    EXPECT_FALSE(larger_than_half.uses_neighbor_halo());
    EXPECT_EQ(exact_half.kv_source_count(2), 4u);
    EXPECT_EQ(exact_half.kv_source_ring_id(2, 0), 0u);
    EXPECT_EQ(exact_half.kv_source_ring_id(2, 3), 3u);
}

TEST(RingJointSlidingHaloLayout, ExactGeometryMatrix) {
    constexpr uint32_t tile_height = 32;
    constexpr uint32_t local_tile_rows = 32;
    constexpr std::array<uint32_t, 4> ring_sizes = {1, 2, 4, 8};
    constexpr std::array<uint32_t, 7> window_sizes = {1, 31, 32, 127, 128, 129, 513};
    constexpr std::array<uint32_t, 5> k_chunk_tokens = {32, 64, 128, 256, 512};

    for (const uint32_t ring_size : ring_sizes) {
        for (const uint32_t window_size : window_sizes) {
            for (const uint32_t k_chunk_size : k_chunk_tokens) {
                const uint32_t k_chunk_tile_rows = k_chunk_size / tile_height;
                const auto layout = ring_joint::build_sliding_halo_layout(
                    local_tile_rows, k_chunk_tile_rows, window_size, tile_height, ring_size);
                const uint32_t left_window_tokens = window_size - 1;
                const uint32_t expected_halo_tokens =
                    ring_joint::round_up_to_multiple(left_window_tokens, k_chunk_size);
                const uint32_t expected_halo_tile_rows = expected_halo_tokens / tile_height;
                const bool expected_dense_fallback =
                    ring_size > 1 && expected_halo_tile_rows > 0 && expected_halo_tile_rows >= local_tile_rows / 2;

                EXPECT_EQ(layout.halo_tile_rows, expected_halo_tile_rows)
                    << "ring=" << ring_size << " window=" << window_size << " k_chunk=" << k_chunk_size;
                EXPECT_EQ(layout.uses_dense_fallback, expected_dense_fallback)
                    << "ring=" << ring_size << " window=" << window_size << " k_chunk=" << k_chunk_size;

                for (uint32_t device = 0; device < ring_size; ++device) {
                    if (expected_dense_fallback) {
                        EXPECT_EQ(layout.kv_source_count(device), ring_size);
                        for (uint32_t source = 0; source < ring_size; ++source) {
                            EXPECT_EQ(layout.kv_source_ring_id(device, source), source);
                        }
                        continue;
                    }

                    std::vector<uint32_t> expected_sources = {device};
                    if (device > 0 && expected_halo_tile_rows > 0) {
                        expected_sources.push_back(device - 1);
                    }
                    if (device + 1 < ring_size && expected_halo_tile_rows > 0) {
                        expected_sources.push_back(device + 1);
                    }
                    EXPECT_EQ(layout.kv_source_count(device), expected_sources.size());
                    for (uint32_t source = 0; source < expected_sources.size(); ++source) {
                        EXPECT_EQ(layout.kv_source_ring_id(device, source), expected_sources[source]);
                    }

                    const uint32_t expected_send_directions =
                        (device + 1 < ring_size && expected_halo_tile_rows > 0 ? 1 : 0) +
                        (device > 0 && expected_halo_tile_rows > 0 ? 1 : 0);
                    EXPECT_EQ(
                        layout.max_remote_tile_rows_per_tensor(device),
                        expected_send_directions * expected_halo_tile_rows);
                }
            }
        }
    }
}

TEST(RingJointSlidingHaloLayout, SlidingQWorkPlanMatchesTokenLevelCausalOracle) {
    constexpr uint32_t tile_height = 32;
    constexpr uint32_t local_tile_rows = 32;
    constexpr uint32_t half_tile_rows = local_tile_rows / 2;
    constexpr std::array<uint32_t, 4> ring_sizes = {1, 2, 4, 8};
    constexpr std::array<uint32_t, 7> window_sizes = {1, 31, 32, 127, 128, 129, 513};
    constexpr std::array<uint32_t, 4> q_chunk_tokens = {32, 64, 128, 256};
    constexpr std::array<uint32_t, 5> k_chunk_tokens = {32, 64, 128, 256, 512};

    for (const uint32_t ring_size : ring_sizes) {
        for (const uint32_t window_size : window_sizes) {
            for (const uint32_t q_chunk_size : q_chunk_tokens) {
                const uint32_t q_chunk_tile_rows = q_chunk_size / tile_height;
                const std::array<uint32_t, 6> q_local_starts = {
                    0,
                    q_chunk_tile_rows,
                    half_tile_rows - q_chunk_tile_rows,
                    half_tile_rows,
                    half_tile_rows + q_chunk_tile_rows,
                    local_tile_rows - q_chunk_tile_rows,
                };
                for (const uint32_t k_chunk_size : k_chunk_tokens) {
                    const uint32_t k_chunk_tile_rows = k_chunk_size / tile_height;
                    for (uint32_t q_device = 0; q_device < ring_size; ++q_device) {
                        for (const uint32_t q_local_start : q_local_starts) {
                            const auto plan = ring_joint::build_sliding_q_work_plan(
                                q_local_start,
                                q_chunk_tile_rows,
                                q_device,
                                local_tile_rows,
                                ring_size,
                                window_size,
                                tile_height);
                            const uint32_t q_global_start_token = plan.global_q_start_tile * tile_height;
                            const uint32_t q_global_end_token = q_global_start_token + q_chunk_size;
                            const uint32_t oracle_window_start_token =
                                q_global_start_token >= window_size - 1 ? q_global_start_token - window_size + 1 : 0;

                            for (uint32_t k_device = 0; k_device < ring_size; ++k_device) {
                                for (uint32_t k_local_start = 0; k_local_start < local_tile_rows;
                                     k_local_start += k_chunk_tile_rows) {
                                    const uint32_t k_global_start_token =
                                        ring_joint::balanced_global_tile(
                                            k_local_start, k_device, local_tile_rows, ring_size) *
                                        tile_height;
                                    const uint32_t k_global_end_token = k_global_start_token + k_chunk_size;
                                    // This is the exact union, in tokens, of all causal windows for rows in the Q
                                    // chunk: [first_q - window + 1, last_q].
                                    const bool oracle_intersects = k_global_start_token < q_global_end_token &&
                                                                   k_global_end_token > oracle_window_start_token;
                                    EXPECT_EQ(
                                        plan.k_chunk_intersects(
                                            k_local_start, k_chunk_tile_rows, k_device, local_tile_rows, ring_size),
                                        oracle_intersects)
                                        << "ring=" << ring_size << " window=" << window_size
                                        << " q_chunk=" << q_chunk_size << " k_chunk=" << k_chunk_size
                                        << " q_device=" << q_device << " q_local_start=" << q_local_start
                                        << " k_device=" << k_device << " k_local_start=" << k_local_start;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

TEST(RingJointSlidingHaloLayout, SlidingQWorkPlanEnumeratesExactOrderedPairs) {
    constexpr uint32_t tile_height = 32;
    constexpr uint32_t local_tile_rows = 32;
    constexpr uint32_t half_tile_rows = local_tile_rows / 2;
    constexpr std::array<uint32_t, 4> ring_sizes = {1, 2, 4, 8};
    constexpr std::array<uint32_t, 5> window_sizes = {1, 32, 127, 129, 513};
    constexpr std::array<uint32_t, 3> q_chunk_tile_rows = {1, 2, 8};
    constexpr std::array<uint32_t, 4> k_chunk_tile_rows = {1, 2, 4, 8};

    struct ExpectedKChunk {
        uint32_t source_ring_id;
        uint32_t source_k_chunk;
    };

    for (const uint32_t ring_size : ring_sizes) {
        const uint32_t padded_tiles = ring_size * local_tile_rows;
        const std::array<uint32_t, 2> logical_tile_rows = {padded_tiles, padded_tiles - 1};
        for (const uint32_t logical_tiles : logical_tile_rows) {
            for (const uint32_t window_size : window_sizes) {
                for (const uint32_t q_chunk_tiles : q_chunk_tile_rows) {
                    const std::array<uint32_t, 6> q_local_starts = {
                        0,
                        q_chunk_tiles,
                        half_tile_rows - q_chunk_tiles,
                        half_tile_rows,
                        half_tile_rows + q_chunk_tiles,
                        local_tile_rows - q_chunk_tiles,
                    };
                    for (const uint32_t k_chunk_tiles : k_chunk_tile_rows) {
                        for (uint32_t q_device = 0; q_device < ring_size; ++q_device) {
                            for (const uint32_t q_local_start : q_local_starts) {
                                const auto plan = ring_joint::build_sliding_q_work_plan(
                                    q_local_start,
                                    q_chunk_tiles,
                                    q_device,
                                    local_tile_rows,
                                    ring_size,
                                    window_size,
                                    tile_height,
                                    local_tile_rows,
                                    k_chunk_tiles,
                                    logical_tiles);
                                ASSERT_TRUE(plan.source_ranges_valid);

                                std::vector<ExpectedKChunk> expected;
                                const uint32_t oracle_window_start = std::min(plan.window_start_tile, logical_tiles);
                                const uint32_t oracle_window_end = std::min(plan.window_end_tile, logical_tiles);
                                for (uint32_t coarse_region = 0; coarse_region < 2 * ring_size; ++coarse_region) {
                                    const bool early_region = coarse_region < ring_size;
                                    const uint32_t source_ring_id =
                                        early_region ? coarse_region : 2 * ring_size - 1 - coarse_region;
                                    const uint32_t source_local_base = early_region ? 0 : half_tile_rows;
                                    for (uint32_t offset = 0; offset < half_tile_rows; offset += k_chunk_tiles) {
                                        const uint32_t global_k_start = coarse_region * half_tile_rows + offset;
                                        const uint32_t global_k_end = global_k_start + k_chunk_tiles;
                                        if (oracle_window_start < oracle_window_end && global_k_start < logical_tiles &&
                                            global_k_start < oracle_window_end && global_k_end > oracle_window_start) {
                                            expected.push_back(ExpectedKChunk{
                                                .source_ring_id = source_ring_id,
                                                .source_k_chunk = (source_local_base + offset) / k_chunk_tiles,
                                            });
                                        }
                                    }
                                }

                                ASSERT_EQ(plan.total_k_chunk_count, expected.size())
                                    << "ring=" << ring_size << " logical=" << logical_tiles << " window=" << window_size
                                    << " q_chunk_tiles=" << q_chunk_tiles << " k_chunk_tiles=" << k_chunk_tiles
                                    << " q_device=" << q_device << " q_local_start=" << q_local_start;
                                uint32_t previous_global_start = 0;
                                for (uint32_t work_index = 0; work_index < expected.size(); ++work_index) {
                                    const auto actual = plan.k_chunk_at(work_index);
                                    EXPECT_EQ(actual.source_ring_id, expected[work_index].source_ring_id);
                                    EXPECT_EQ(actual.source_k_chunk, expected[work_index].source_k_chunk);
                                    const uint32_t global_start = ring_joint::balanced_global_tile(
                                        actual.source_k_chunk * k_chunk_tiles,
                                        actual.source_ring_id,
                                        local_tile_rows,
                                        ring_size);
                                    if (work_index > 0) {
                                        EXPECT_GE(global_start, previous_global_start);
                                    }
                                    previous_global_start = global_start;
                                }

                                for (uint32_t range_index = 0; range_index < plan.source_range_count; ++range_index) {
                                    const auto& range = plan.source_ranges[range_index];
                                    EXPECT_LT(range.first_k_chunk, range.last_k_chunk);
                                    EXPECT_EQ(range.requires_halo_wait, range.source_ring_id != q_device);
                                    EXPECT_EQ(
                                        plan.normalizes_after(range_index), range_index + 1 == plan.source_range_count);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

TEST(RingJointSlidingHaloLayout, QRangeDependenciesIncludeOnlyReferencedHalos) {
    constexpr uint32_t local_tile_rows = 1024;
    constexpr uint32_t q_chunk_tile_rows = 4;
    constexpr uint32_t k_chunk_tile_rows = 4;
    constexpr uint32_t ring_size = 4;
    constexpr uint32_t q_device = 1;
    constexpr uint32_t logical_tile_rows = ring_size * local_tile_rows;

    constexpr auto local_only = ring_joint::build_sliding_q_range_dependencies(
        /*first_q_chunk=*/8,
        /*q_chunk_count=*/4,
        q_chunk_tile_rows,
        q_device,
        local_tile_rows,
        ring_size,
        /*sliding_window_tokens=*/128,
        /*tile_height=*/32,
        local_tile_rows,
        k_chunk_tile_rows,
        logical_tile_rows);
    static_assert(local_only.valid);
    EXPECT_EQ(local_only.remote_source_ring_mask, 0u);

    constexpr auto early_boundary = ring_joint::build_sliding_q_range_dependencies(
        /*first_q_chunk=*/0,
        /*q_chunk_count=*/1,
        q_chunk_tile_rows,
        q_device,
        local_tile_rows,
        ring_size,
        /*sliding_window_tokens=*/128,
        /*tile_height=*/32,
        local_tile_rows,
        k_chunk_tile_rows,
        logical_tile_rows);
    static_assert(early_boundary.valid);
    EXPECT_EQ(early_boundary.remote_source_ring_mask, 1u << (q_device - 1));

    constexpr auto late_boundary = ring_joint::build_sliding_q_range_dependencies(
        /*first_q_chunk=*/local_tile_rows / (2 * q_chunk_tile_rows),
        /*q_chunk_count=*/1,
        q_chunk_tile_rows,
        q_device,
        local_tile_rows,
        ring_size,
        /*sliding_window_tokens=*/128,
        /*tile_height=*/32,
        local_tile_rows,
        k_chunk_tile_rows,
        logical_tile_rows);
    static_assert(late_boundary.valid);
    EXPECT_EQ(late_boundary.remote_source_ring_mask, 1u << (q_device + 1));

    constexpr auto both_boundaries = ring_joint::build_sliding_q_range_dependencies(
        /*first_q_chunk=*/0,
        /*q_chunk_count=*/local_tile_rows / q_chunk_tile_rows,
        q_chunk_tile_rows,
        q_device,
        local_tile_rows,
        ring_size,
        /*sliding_window_tokens=*/128,
        /*tile_height=*/32,
        local_tile_rows,
        k_chunk_tile_rows,
        logical_tile_rows);
    static_assert(both_boundaries.valid);
    EXPECT_EQ(both_boundaries.remote_source_ring_mask, (1u << (q_device - 1)) | (1u << (q_device + 1)));
}

TEST(RingJointSlidingHaloLayout, ChunkedWorkPlanUsesLocalAndCyclicPredecessorOnly) {
    constexpr uint32_t ring_size = 8;
    constexpr uint32_t q_local_tiles = 20;   // 640 tokens per device
    constexpr uint32_t k_local_tiles = 220;  // eleven packed 5K groups
    constexpr uint32_t logical_tiles = 1760;
    constexpr uint32_t k_chunk_tiles = 4;  // 128 tokens

    for (uint32_t device = 0; device < ring_size; ++device) {
        const auto boundary = ring_joint::build_chunked_sliding_q_work_plan(
            /*q_local_start_tile=*/0,
            /*q_chunk_tile_rows=*/4,
            device,
            q_local_tiles,
            ring_size,
            /*sliding_window_tokens=*/128,
            /*tile_height=*/32,
            k_local_tiles,
            k_chunk_tiles,
            logical_tiles);
        ASSERT_TRUE(boundary.source_ranges_valid);
        ASSERT_EQ(boundary.source_range_count, 2u);
        EXPECT_EQ(boundary.source_ranges[0].source_ring_id, device == 0 ? ring_size - 1 : device - 1);
        EXPECT_TRUE(boundary.source_ranges[0].requires_halo_wait);
        EXPECT_EQ(boundary.source_ranges[1].source_ring_id, device);
        EXPECT_FALSE(boundary.source_ranges[1].requires_halo_wait);

        const uint32_t expected_predecessor_group = device == 0 ? 9 : 10;
        EXPECT_EQ(boundary.source_ranges[0].first_k_chunk, expected_predecessor_group * 5 + 4);
        EXPECT_EQ(boundary.source_ranges[0].last_k_chunk, expected_predecessor_group * 5 + 5);
        EXPECT_EQ(boundary.source_ranges[1].first_k_chunk, 50u);
        EXPECT_EQ(boundary.source_ranges[1].last_k_chunk, 51u);

        const auto interior = ring_joint::build_chunked_sliding_q_work_plan(
            /*q_local_start_tile=*/4,
            /*q_chunk_tile_rows=*/4,
            device,
            q_local_tiles,
            ring_size,
            /*sliding_window_tokens=*/128,
            /*tile_height=*/32,
            k_local_tiles,
            k_chunk_tiles,
            logical_tiles);
        ASSERT_TRUE(interior.source_ranges_valid);
        ASSERT_EQ(interior.source_range_count, 1u);
        EXPECT_EQ(interior.source_ranges[0].source_ring_id, device);
        EXPECT_FALSE(interior.source_ranges[0].requires_halo_wait);
    }
}

TEST(RingJointSlidingHaloLayout, ChunkedHaloWrapsFinalDeviceFromPreviousGroup) {
    constexpr auto layout = ring_joint::build_chunked_sliding_halo_layout(
        /*q_local_tile_rows=*/20,
        /*k_local_tile_rows=*/220,
        /*k_chunk_tile_rows=*/4,
        /*sliding_window_tokens=*/128,
        /*tile_height=*/32,
        /*ring_size=*/8,
        /*logical_k_tile_rows=*/1760);

    static_assert(layout.uses_neighbor_halo());
    EXPECT_EQ(layout.current_group, 10u);
    EXPECT_EQ(layout.halo_tile_rows, 4u);
    EXPECT_EQ(layout.send_tail_start_tile(0), 216u);
    EXPECT_EQ(layout.send_tail_start_tile(6), 216u);
    EXPECT_EQ(layout.send_tail_start_tile(7), 196u);
    EXPECT_EQ(layout.predecessor(0), 7u);
    EXPECT_EQ(layout.predecessor(5), 4u);
    EXPECT_EQ(layout.receive_tail_start_tile(0), 196u);
    EXPECT_EQ(layout.receive_tail_start_tile(5), 216u);
    EXPECT_EQ(layout.compact_remote_tile(0, 196), 0u);
    EXPECT_EQ(layout.compact_remote_tile(5, 216), 0u);
    EXPECT_EQ(layout.minimum_compact_tile_rows(), 8u);
}

TEST(RingJointSlidingGQASchedule, ProductionRatioUsesNinetySixRealParticipants) {
    const auto blocks = ring_joint::build_sliding_gqa_group_blocks(10, 10, 8);
    ASSERT_EQ(blocks.size(), 12u);

    std::array<bool, 100> occupied{};
    uint32_t participants = 0;
    uint32_t total_multicast_perimeter = 0;
    for (const auto& block : blocks) {
        EXPECT_EQ(block.participant_count(), 8u);
        EXPECT_LE(std::max(block.width, block.height), 4u);
        EXPECT_LE(block.x + block.width, 10u);
        EXPECT_LE(block.y + block.height, 10u);
        total_multicast_perimeter += block.width + block.height;
        for (uint32_t y = block.y; y < block.y + block.height; ++y) {
            for (uint32_t x = block.x; x < block.x + block.width; ++x) {
                const uint32_t core = y * 10 + x;
                EXPECT_FALSE(occupied[core]);
                occupied[core] = true;
                participants++;
            }
        }
    }
    EXPECT_EQ(participants, 96u);
    EXPECT_EQ(total_multicast_perimeter, 72u);
}

TEST(RingJointSlidingGQASchedule, LegalRatiosUseOnlyCompleteDuplicateFreeGroups) {
    for (const uint32_t ratio : {1u, 2u, 3u, 4u, 5u, 6u, 8u, 10u}) {
        const auto blocks = ring_joint::build_sliding_gqa_group_blocks(10, 10, ratio);
        std::array<bool, 100> occupied{};
        for (const auto& block : blocks) {
            ASSERT_EQ(block.participant_count(), ratio);
            for (uint32_t y = block.y; y < block.y + block.height; ++y) {
                for (uint32_t x = block.x; x < block.x + block.width; ++x) {
                    const uint32_t core = y * 10 + x;
                    ASSERT_FALSE(occupied[core]) << "ratio=" << ratio << ", core=" << core;
                    occupied[core] = true;
                }
            }
        }
        EXPECT_EQ(blocks.size(), 100u / ratio) << "ratio=" << ratio;
    }
}

TEST(RingJointSlidingGQASchedule, EligibilityPreservesIndependentFallbacks) {
    EXPECT_TRUE(ring_joint::is_gqa_grouped_kv_head_mode(false, 8, 1, 1));
    EXPECT_TRUE(ring_joint::can_use_sliding_gqa_group_schedule(true, true, 1, 1, false));

    // Ratio one is not GQA and therefore retains the exact independent path.
    EXPECT_FALSE(ring_joint::is_gqa_grouped_kv_head_mode(false, 8, 8, 8));
    EXPECT_FALSE(ring_joint::can_use_sliding_gqa_group_schedule(true, false, 1, 8, false));

    EXPECT_FALSE(ring_joint::can_use_sliding_gqa_group_schedule(false, true, 1, 1, false));
    EXPECT_TRUE(ring_joint::can_use_sliding_gqa_group_schedule(true, true, 2, 1, false));
    EXPECT_FALSE(ring_joint::can_use_sliding_gqa_group_schedule(true, true, 0, 1, false));
    EXPECT_FALSE(ring_joint::can_use_sliding_gqa_group_schedule(true, true, 1, 2, false));
    EXPECT_FALSE(ring_joint::can_use_sliding_gqa_group_schedule(true, true, 1, 1, true));

    EXPECT_FALSE(ring_joint::use_sliding_gqa_same_core(false, 8, 256, 100, false));
    EXPECT_FALSE(ring_joint::use_sliding_gqa_same_core(true, 1, 256, 100, false));
    EXPECT_FALSE(ring_joint::use_sliding_gqa_same_core(true, 8, 99, 100, false));
    EXPECT_TRUE(ring_joint::use_sliding_gqa_same_core(true, 8, 100, 100, false));
    EXPECT_TRUE(ring_joint::use_sliding_gqa_same_core(true, 8, 1, 100, true));
}

TEST(RingJointSlidingGQASchedule, RetainedRangesBalanceAndCoverProductionWork) {
    constexpr uint32_t total_q_work = 2048;
    constexpr uint32_t core_count = 100;
    const auto ranges = ring_joint::distribute_sliding_gqa_retained_work(total_q_work, core_count);
    ASSERT_EQ(ranges.size(), core_count);

    uint32_t next = 0;
    uint32_t min_count = total_q_work;
    uint32_t max_count = 0;
    for (const auto& range : ranges) {
        EXPECT_EQ(range.start, next);
        ASSERT_GT(range.count, 0u);
        next += range.count;
        min_count = std::min(min_count, range.count);
        max_count = std::max(max_count, range.count);
    }
    EXPECT_EQ(next, total_q_work);
    EXPECT_EQ(min_count, 20u);
    EXPECT_EQ(max_count, 21u);
    EXPECT_LE(max_count - min_count, 1u);

    constexpr uint32_t gqa_ratio = 8;
    constexpr uint32_t group_count = total_q_work / gqa_ratio;
    uint32_t retained_segments = group_count;
    for (uint32_t core = 1; core < ranges.size(); ++core) {
        retained_segments += ranges[core].start % gqa_ratio != 0;
    }
    EXPECT_EQ(retained_segments, 324u);

    // Eight SP chips each process this same local stream. The first global Q window has one
    // K chunk and deliberately reads it independently; every other window has two retained
    // chunks. Compare exact chunk reads against the ratio-8 independent path.
    constexpr uint32_t sp_size = 8;
    const uint32_t retained_chunk_reads = gqa_ratio + 2 * (sp_size * retained_segments - 1);
    constexpr uint32_t independent_chunk_reads = gqa_ratio + 2 * (sp_size * group_count - 1) * gqa_ratio;
    EXPECT_EQ(retained_chunk_reads, 5190u);
    EXPECT_EQ(independent_chunk_reads, 32760u);
    EXPECT_GE(independent_chunk_reads, 6u * retained_chunk_reads);
}

TEST(RingJointSlidingGQASchedule, RetainedRangesHandleMoreCoresThanWork) {
    const auto ranges = ring_joint::distribute_sliding_gqa_retained_work(3, 100);
    ASSERT_EQ(ranges.size(), 3u);
    for (uint32_t i = 0; i < ranges.size(); ++i) {
        EXPECT_EQ(ranges[i].start, i);
        EXPECT_EQ(ranges[i].count, 1u);
    }
    EXPECT_TRUE(ring_joint::distribute_sliding_gqa_retained_work(0, 100).empty());
    EXPECT_TRUE(ring_joint::distribute_sliding_gqa_retained_work(3, 0).empty());
}

TEST(RingJointSlidingGQASchedule, BatchDistributionKeepsEachBlockInOneBatch) {
    constexpr uint32_t num_q_chunks = 5;
    constexpr uint32_t batch_size = 2;
    constexpr uint32_t block_count = 12;
    const auto work = ring_joint::distribute_sliding_gqa_q_chunks_by_batch(num_q_chunks, batch_size, block_count);
    ASSERT_EQ(work.size(), block_count);

    std::array<std::array<bool, num_q_chunks>, batch_size> assigned{};
    for (const auto& item : work) {
        ASSERT_LT(item.batch, batch_size);
        for (uint32_t q = item.q_chunks.start; q < item.q_chunks.start + item.q_chunks.count; ++q) {
            ASSERT_LT(q, num_q_chunks);
            EXPECT_FALSE(assigned[item.batch][q]);
            assigned[item.batch][q] = true;
        }
    }
    for (const auto& batch : assigned) {
        EXPECT_TRUE(std::all_of(batch.begin(), batch.end(), [](bool value) { return value; }));
    }

    EXPECT_TRUE(ring_joint::distribute_sliding_gqa_q_chunks_by_batch(5, 0, 12).empty());
    EXPECT_TRUE(ring_joint::distribute_sliding_gqa_q_chunks_by_batch(5, 13, 12).empty());
}

TEST(RingJointSlidingGQASchedule, QChunkDistributionHasNoPaddingOrDuplicates) {
    constexpr uint32_t block_count = 12;
    EXPECT_TRUE(ring_joint::distribute_sliding_gqa_q_chunks(256, 0).empty());
    // Covers q-per-core 0, 1, 2, and >2, fewer and more work groups than
    // blocks, plus incomplete final distributions.
    for (const uint32_t num_q_chunks : {0u, 5u, 12u, 13u, 24u, 25u, 256u, 1024u}) {
        const auto ranges = ring_joint::distribute_sliding_gqa_q_chunks(num_q_chunks, block_count);
        ASSERT_EQ(ranges.size(), block_count);
        std::vector<bool> assigned(num_q_chunks, false);
        uint32_t expected_start = 0;
        uint32_t minimum_count = num_q_chunks / block_count;
        uint32_t maximum_count = minimum_count + (num_q_chunks % block_count != 0 ? 1 : 0);
        for (const auto& range : ranges) {
            EXPECT_EQ(range.start, expected_start);
            EXPECT_GE(range.count, minimum_count);
            EXPECT_LE(range.count, maximum_count);
            for (uint32_t q_chunk = range.start; q_chunk < range.start + range.count; ++q_chunk) {
                ASSERT_LT(q_chunk, assigned.size());
                EXPECT_FALSE(assigned[q_chunk]);
                assigned[q_chunk] = true;
            }
            expected_start += range.count;
        }
        EXPECT_EQ(expected_start, num_q_chunks);
        EXPECT_TRUE(std::all_of(assigned.begin(), assigned.end(), [](bool value) { return value; }));
    }
}

TEST(RingJointSlidingGQASchedule, ProductionBlocksCrossRowsWithoutPaddedParticipants) {
    const auto blocks = ring_joint::build_sliding_gqa_group_blocks(10, 10, 8);
    ASSERT_FALSE(blocks.empty());
    EXPECT_TRUE(std::any_of(blocks.begin(), blocks.end(), [](const auto& block) { return block.height > 1; }));
    for (const auto& block : blocks) {
        EXPECT_EQ(block.participant_count(), 8u);
    }
}

}  // namespace
