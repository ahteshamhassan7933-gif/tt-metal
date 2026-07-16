// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace ttnn::operations::transformer::sdpa::ring_joint {

struct SlidingGQAGroupBlock {
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t width = 0;
    uint32_t height = 0;

    constexpr uint32_t participant_count() const { return width * height; }
};

struct SlidingGQAQChunkRange {
    uint32_t start = 0;
    uint32_t count = 0;
};

struct SlidingGQAGroupWork {
    uint32_t batch = 0;
    SlidingGQAQChunkRange q_chunks{};
};

// A contiguous interval in the group-major Q-work stream.  Splitting the flat
// stream, rather than assigning only whole GQA groups, keeps the critical core
// within one work item of every other active core.  A range may begin inside a
// GQA group; that core performs the first K/V read and retains it for the
// remaining consecutive heads in its local segment.
struct SlidingGQARetainedRange {
    uint32_t start = 0;
    uint32_t count = 0;
};

// Keep the specialization boundary in the shared scheduler so tests exercise the
// same eligibility decision as the program factory. Multi-KV-head scheduling
// requires an additional grouped-work dimension and deliberately uses the
// independent Q-once fallback for now.
constexpr bool can_use_sliding_gqa_group_schedule(
    bool has_sliding_window, bool gqa_grouped_kv, uint32_t batch_size, uint32_t kv_head_count, bool force_independent) {
    return has_sliding_window && gqa_grouped_kv && batch_size > 0 && kv_head_count == 1 && !force_independent;
}

constexpr bool use_sliding_gqa_same_core(
    bool group_schedule_candidate,
    uint32_t q_heads_per_kv,
    uint32_t group_count,
    uint32_t core_count,
    bool force_same_core) {
    return group_schedule_candidate && q_heads_per_kv > 1 && core_count > 0 &&
           (force_same_core || group_count >= core_count);
}

inline std::vector<SlidingGQARetainedRange> distribute_sliding_gqa_retained_work(
    uint32_t total_q_work, uint32_t core_count) {
    std::vector<SlidingGQARetainedRange> ranges;
    if (total_q_work == 0 || core_count == 0) {
        return ranges;
    }

    const uint32_t active_cores = std::min(total_q_work, core_count);
    ranges.reserve(active_cores);
    uint32_t start = 0;
    for (uint32_t core = 0; core < active_cores; ++core) {
        const uint32_t count = total_q_work / active_cores + (core < total_q_work % active_cores ? 1 : 0);
        ranges.push_back(SlidingGQARetainedRange{.start = start, .count = count});
        start += count;
    }
    return ranges;
}

// Assign one contiguous Q-chunk interval to each complete multicast block.
// Every participant in a block consumes this same range, so there are no dummy
// receiver phases even when the final distribution is not divisible by the
// number of blocks. Empty ranges are explicit when there are fewer chunks than
// blocks and those blocks issue no handshakes.
inline std::vector<SlidingGQAQChunkRange> distribute_sliding_gqa_q_chunks(uint32_t num_q_chunks, uint32_t block_count) {
    std::vector<SlidingGQAQChunkRange> ranges;
    if (block_count == 0) {
        return ranges;
    }
    ranges.reserve(block_count);
    uint32_t start = 0;
    for (uint32_t block = 0; block < block_count; ++block) {
        const uint32_t count = num_q_chunks / block_count + (block < num_q_chunks % block_count ? 1 : 0);
        ranges.push_back(SlidingGQAQChunkRange{.start = start, .count = count});
        start += count;
    }
    return ranges;
}

// Partition complete multicast blocks between batches, then distribute each
// batch's Q chunks over its blocks. No block spans batches, so one immutable
// ChainConfig describes every phase issued by that block. An empty result means
// there are too few complete blocks to give every batch a legal schedule.
inline std::vector<SlidingGQAGroupWork> distribute_sliding_gqa_q_chunks_by_batch(
    uint32_t num_q_chunks, uint32_t batch_size, uint32_t block_count) {
    if (batch_size == 0 || block_count < batch_size) {
        return {};
    }

    std::vector<SlidingGQAGroupWork> work;
    work.reserve(block_count);
    for (uint32_t batch = 0; batch < batch_size; ++batch) {
        const uint32_t blocks_for_batch = block_count / batch_size + (batch < block_count % batch_size ? 1 : 0);
        const auto ranges = distribute_sliding_gqa_q_chunks(num_q_chunks, blocks_for_batch);
        for (const auto& range : ranges) {
            work.push_back(SlidingGQAGroupWork{.batch = batch, .q_chunks = range});
        }
    }
    return work;
}

// Pack complete GQA groups into non-overlapping rectangular multicast regions. The dynamic
// program chooses one rectangle orientation per horizontal strip; this permits mixed tilings
// such as 10 vertical 1x8 groups plus two horizontal 8x1 groups on a 10x10 grid. Every returned
// rectangle contains exactly group_size real participants, so no padded multicast handshake is
// needed. Uncovered cores are intentionally idle.
inline std::vector<SlidingGQAGroupBlock> build_sliding_gqa_group_blocks(
    uint32_t grid_width, uint32_t grid_height, uint32_t group_size) {
    if (grid_width == 0 || grid_height == 0 || group_size == 0) {
        return {};
    }

    struct Choice {
        uint32_t width = 0;
        uint32_t height = 1;
        uint32_t blocks = 0;
    };

    std::vector<uint32_t> best(grid_height + 1, 0);
    std::vector<Choice> choices(grid_height + 1);
    for (uint32_t rows = 1; rows <= grid_height; ++rows) {
        // Leaving a row unused is always legal and guarantees reconstruction progress.
        best[rows] = best[rows - 1];
        choices[rows] = Choice{};
        for (uint32_t height = 1; height <= rows && height <= group_size; ++height) {
            if (group_size % height != 0) {
                continue;
            }
            const uint32_t width = group_size / height;
            if (width > grid_width) {
                continue;
            }
            const uint32_t strip_blocks = grid_width / width;
            const uint32_t candidate = best[rows - height] + strip_blocks;
            // For equal-density tilings prefer the more compact rectangle. This matters on
            // the 10x10 ratio-8 production grid: it selects two 4x2 blocks for the final
            // strip instead of two long 8x1 multicasts, while retaining all 96 participants.
            const bool more_compact_tie = candidate == best[rows] && choices[rows].width != 0 &&
                                          width + height < choices[rows].width + choices[rows].height;
            if (candidate > best[rows] || more_compact_tie) {
                best[rows] = candidate;
                choices[rows] = Choice{.width = width, .height = height, .blocks = strip_blocks};
            }
        }
    }

    std::vector<Choice> strips;
    for (uint32_t rows = grid_height; rows > 0;) {
        const Choice choice = choices[rows];
        strips.push_back(choice);
        rows -= choice.width == 0 ? 1 : choice.height;
    }
    std::reverse(strips.begin(), strips.end());

    std::vector<SlidingGQAGroupBlock> blocks;
    blocks.reserve(best[grid_height]);
    uint32_t y = 0;
    for (const Choice& strip : strips) {
        if (strip.width == 0) {
            ++y;
            continue;
        }
        for (uint32_t block = 0; block < strip.blocks; ++block) {
            blocks.push_back(SlidingGQAGroupBlock{
                .x = block * strip.width,
                .y = y,
                .width = strip.width,
                .height = strip.height,
            });
        }
        y += strip.height;
    }
    return blocks;
}

}  // namespace ttnn::operations::transformer::sdpa::ring_joint
