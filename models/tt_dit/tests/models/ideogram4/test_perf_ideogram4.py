# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# =============================================================================
# Ideogram 4.0 perf: end-to-end latency of the device-resident Ideogram4Pipeline.
# Warms the program cache, then times encode / denoise / decode via the standard
# tt_dit event → BenchmarkProfiler path. Single-block device perf comes from the
# PCC test (test_transformer_ideogram4.py), so there is no separate block bench.
# =============================================================================

import pytest
from loguru import logger

from models.perf.benchmarking_utils import BenchmarkProfiler

from ....pipelines.events import profiler_event_callback
from ....pipelines.ideogram4.pipeline import Ideogram4Pipeline
from ....utils.test import line_params, ring_params

PROMPT = "a watercolor painting of a red panda reading a book under a cherry tree, soft morning light"

_LINE_PIPE = {**line_params, "l1_small_size": 32768, "trace_region_size": 60000000}
_RING_PIPE = {**ring_params, "l1_small_size": 32768, "trace_region_size": 60000000}


# Parallel config (tp/sp/num_links/topology) is DISCOVERED from the mesh shape via
# Ideogram4Pipeline._PRESETS, so the perf test only picks a mesh shape + its device_params.
@pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [
        pytest.param((4, 2), _LINE_PIPE, id="sp4tp2"),  # BH loudbox: SP4 x TP2
        pytest.param((4, 8), _RING_PIPE, id="bh_galaxy_sp8tp4"),  # BH Galaxy: TP4 x SP8 (Ring)
    ],
    indirect=True,
)
@pytest.mark.parametrize(("height", "width", "preset"), [(512, 512, "V4_TURBO_12")], ids=["512px_turbo12"])
def test_latency(*, mesh_device, height, width, preset) -> None:
    pipe = Ideogram4Pipeline.create_pipeline(mesh_device=mesh_device, height=height, width=width)

    pipe(prompts=[PROMPT], preset=preset, seed=1)  # warmup (compile + cache)
    profiler = BenchmarkProfiler()
    pipe(prompts=[PROMPT], preset=preset, seed=2, on_event=profiler_event_callback(profiler, 0))  # timed (warm)

    logger.info(
        f"LATENCY TABLE {height}px {preset}: total {profiler.get_duration('total'):.2f}s | "
        f"encoder {profiler.get_duration('encoder'):.2f}s | denoising {profiler.get_duration('denoising'):.2f}s | "
        f"vae {profiler.get_duration('vae'):.2f}s"
    )
