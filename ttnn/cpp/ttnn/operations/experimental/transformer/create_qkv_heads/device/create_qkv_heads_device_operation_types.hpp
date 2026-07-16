// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <tuple>
#include <utility>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/memory_config/memory_config.hpp"

namespace ttnn::experimental::prim {

struct CreateQKVHeadsParams {
    const uint32_t num_q_heads;
    const uint32_t num_kv_heads;
    const uint32_t head_dim;
    const bool transpose_k_heads;
    const tt::tt_metal::MemoryConfig output_mem_config;
    const tt::tt_metal::CoreCoord compute_with_storage_grid_size;

    static constexpr auto attribute_names = std::forward_as_tuple(
        "num_q_heads",
        "num_kv_heads",
        "head_dim",
        "transpose_k_heads",
        "output_mem_config",
        "compute_with_storage_grid_size");
    auto attribute_values() const {
        return std::forward_as_tuple(
            num_q_heads, num_kv_heads, head_dim, transpose_k_heads, output_mem_config, compute_with_storage_grid_size);
    }
};

struct CreateQKVHeadsInputs {
    const Tensor input;
    const std::optional<std::tuple<Tensor, Tensor, Tensor>> preallocated_outputs;
};

using CreateQKVHeadsResultSpec = std::tuple<TensorSpec, TensorSpec, TensorSpec>;
using CreateQKVHeadsResult = std::tuple<Tensor, Tensor, Tensor>;

}  // namespace ttnn::experimental::prim
