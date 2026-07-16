// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/debug/assert.h"
#include "ring_utils.hpp"
#include <array>

struct RingSDPAOpReceiver {
    RingIdSequencer seq;
    bool wait_for_op_signal = false;
    std::array<uint32_t, 2> signal_op_semaphore_ids = {0, 0};
    bool initialized = false;

    RingSDPAOpReceiver() {}

    RingSDPAOpReceiver(bool wait_for_op_signal, uint32_t& rt_args_idx) : wait_for_op_signal(wait_for_op_signal) {
        uint32_t ring_size = get_arg_val<uint32_t>(rt_args_idx++);
        uint32_t ring_index = get_arg_val<uint32_t>(rt_args_idx++);
        uint32_t forward_writes_expected = get_arg_val<uint32_t>(rt_args_idx++);
        uint32_t backward_writes_expected = get_arg_val<uint32_t>(rt_args_idx++);

        if (this->wait_for_op_signal) {
            // First semaphore is AllGather's BWD semaphore. It belongs to direction 1.
            signal_op_semaphore_ids[1] = get_arg_val<uint32_t>(rt_args_idx++);
            // Second is AllGather's FWD semaphore. It belongs to direction 0.
            signal_op_semaphore_ids[0] = get_arg_val<uint32_t>(rt_args_idx++);
        }

        seq = RingIdSequencer(ring_index, ring_size, backward_writes_expected, forward_writes_expected);
        initialized = true;
    }

    uint32_t get_next_ring_id_and_sync(bool synchronize = true, bool consume_signal = false) {
        ASSERT(initialized);
        return seq.get_next_ring_id([&](uint32_t dir, uint32_t val) {
            if (this->wait_for_op_signal && synchronize) {
                auto signal = Semaphore<>(this->signal_op_semaphore_ids[dir]);
                if (consume_signal) {
                    // Direction 0's first remote threshold includes the writer's local-slice token.
                    // Consume it together with that first remote token; every other remote step
                    // contributes exactly one token. Direction 1 has no local-token offset.
                    const uint32_t tokens = dir == 0 ? (val == 2 ? 2 : (val > 2 ? 1 : 0)) : (val > 0 ? 1 : 0);
                    if (tokens > 0) {
                        signal.down(tokens);
                    }
                } else {
                    signal.wait_min(val);
                }
            }
        });
    }
};
