# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os

import pytest
import torch

import flaggems_vllm

from . import base

VENDOR = flaggems_vllm.vendor_name
_E4M3 = torch.float8_e4m3fn
_FMAX = torch.finfo(_E4M3).max
_BLOCK = (128, 128)

# Per-vendor native compute precision: (fp8, int8), per vendor documentation.
# A device that reports CUDA capability in the Hopper range is not enough: some
# non-NVIDIA backends report device="cuda" with a Hopper-like capability while
# their hardware has no native FP8 path. Vendors left unlisted are skipped.
_OFFICIAL_PRECISION = {
    "nvidia": (True, True),  # Hopper tensor cores support FP8/FP16 mixed precision
    "mthreads": (True, True),  # hardware-native FP8 compute
    "hygon": (False, True),  # only the BW1100 (gfx938) generation has an FP8 path
    "metax": (False, True),  # no FP8 in the compiler MMA intrinsics
    "thead": (False, True),  # FP8 is not part of the 810E precision list
    "ascend": (False, True),
}
_SUPPORTS_FP8, _SUPPORTS_INT8 = _OFFICIAL_PRECISION.get(VENDOR, (False, False))

# The layer-level FP8 baseline below is wired for NVIDIA first; other vendors
# are added as their Fp8MoEMethod is validated.
_FP8_LAYER_VENDORS = {"nvidia", "mthreads"}
_MUSA_VENDOR = "mthreads"


def _is_mthreads():
    return VENDOR == _MUSA_VENDOR


def _empty_cache():
    if _is_mthreads():
        torch.musa.empty_cache()
    else:
        torch.cuda.empty_cache()


def _prepare_mthreads_imports():
    """Import the vLLM-MUSA patch points before the layer is built."""
    import vllm.model_executor.layers.fused_moe.fused_moe  # noqa: F401
    import vllm_musa  # noqa: F401
    import vllm_musa.model_executor  # noqa: F401
    from vllm_musa.patches import apply_object_patches

    apply_object_patches()


def _mthreads_platform_ready():
    if VENDOR != _MUSA_VENDOR:
        return True
    from vllm.platforms import current_platform

    return current_platform.is_musa()

_SHAPES = [
    # Mixtral-like
    (1, 8, 4096, 14336, 2),
    (4, 8, 4096, 14336, 2),
    (16, 8, 4096, 14336, 2),
    (64, 8, 4096, 14336, 2),
    (128, 8, 4096, 14336, 2),
    (256, 8, 4096, 14336, 2),
    (512, 8, 4096, 14336, 2),
    # DeepSeek-V3-like (TP=8 shard)
    (1, 256, 7168, 2048, 8),
    (4, 256, 7168, 2048, 8),
    (16, 256, 7168, 2048, 8),
    (64, 256, 7168, 2048, 8),
    (128, 256, 7168, 2048, 8),
    (256, 256, 7168, 2048, 8),
    # Qwen3.6-35B-A3B, real prefill chunks from the p1024/p4096/p32768 runs.
    (1036, 256, 2048, 128, 8),
    (4435, 256, 2048, 128, 8),
    (4108, 256, 2048, 128, 8),
    (13422, 256, 2048, 128, 8),
    (16384, 256, 2048, 128, 8),
    (1036, 256, 2048, 512, 8),
    (4435, 256, 2048, 512, 8),
    (4108, 256, 2048, 512, 8),
    (13422, 256, 2048, 512, 8),
    (16384, 256, 2048, 512, 8),
    # 285B profiling shapes from #1265: prefill M=8192, decode M=1.
    (8192, 256, 4096, 4096, 8),
    (1, 256, 4096, 4096, 8),
]


def _get_supported_dtypes():
    # FP8 W8A8 keeps the activations in bf16; fp16 activation support is
    # enabled per vendor once the layer baseline is validated on it.
    return [torch.bfloat16]


def _quant_block_weights(num_experts, n, k, weight_scale, device):
    """Quantize random expert weights to FP8 with 128x128 block scales."""
    bn, bk = _BLOCK
    w_q = torch.empty(num_experts, n, k, dtype=_E4M3, device=device)
    scale_inv = torch.empty(
        num_experts, n // bn, k // bk, dtype=torch.float32, device=device
    )
    for e in range(num_experts):
        w = torch.randn(n, k, device=device, dtype=torch.float16) * weight_scale
        wb = w.view(n // bn, bn, k // bk, bk)
        amax = wb.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-10)
        scale_inv[e] = (amax / _FMAX).squeeze(-1).squeeze(-2)
        w_q[e] = (wb / amax * _FMAX).clamp(-_FMAX, _FMAX).to(_E4M3).view(n, k)
    return w_q, scale_inv


def _input_fn(shape, dtype, device):
    num_tokens, num_experts, hidden_size, intermediate_size, topk = shape
    topk = min(topk, num_experts)
    torch.manual_seed(0)
    hidden_states = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype)
    w1, w1_scale = _quant_block_weights(
        num_experts, 2 * intermediate_size, hidden_size,
        hidden_size ** -0.5, device,
    )
    w2, w2_scale = _quant_block_weights(
        num_experts, hidden_size, intermediate_size,
        intermediate_size ** -0.5, device,
    )
    gating = torch.randn(num_tokens, num_experts, device=device, dtype=torch.float32)
    topk_weights, topk_ids = torch.topk(torch.softmax(gating, dim=-1), topk, dim=-1)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    yield (
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids.to(torch.int32),
    )


_LAYER_CACHE = {}
_LAST_KEY = {}
_DIST_READY = False


def _ensure_dist():
    global _DIST_READY
    if _DIST_READY:
        return
    from vllm.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.platforms import current_platform

    try:
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            backend=current_platform.dist_backend,
            distributed_init_method="file:///tmp/fp8_layer_dist_" + str(os.getpid()),
        )
    except (AssertionError, RuntimeError):
        pass
    try:
        initialize_model_parallel(1, 1)
    except AssertionError:
        pass
    _DIST_READY = True


def _get_layer(
    num_experts, hidden_size, intermediate_size, topk, dtype, force=False, device="cuda"
):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.parallel import ParallelConfig
    from vllm.model_executor.layers.fused_moe import FusedMoEFactory
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.v1.worker.workspace import init_workspace_manager

    if force:
        _LAYER_CACHE.clear()
        _LAST_KEY.clear()
        _empty_cache()
    key = (num_experts, hidden_size, intermediate_size, topk, dtype)
    if key not in _LAYER_CACHE:
        if _LAYER_CACHE:
            _LAYER_CACHE.clear()
            _LAST_KEY.clear()
            _empty_cache()
        ctx = VllmConfig(parallel_config=ParallelConfig(tensor_parallel_size=1))
        if _is_mthreads():
            _prepare_mthreads_imports()
        previous = torch.get_default_device()
        torch.set_default_device(device)
        try:
            with set_current_vllm_config(ctx):
                _ensure_dist()
                init_workspace_manager(torch.device(device))
                runner = FusedMoEFactory(
                    num_experts=num_experts,
                    top_k=topk,
                    hidden_size=hidden_size,
                    intermediate_size=intermediate_size,
                    params_dtype=dtype,
                    quant_config=Fp8Config(weight_block_size=list(_BLOCK)),
                    tp_size=1,
                    dp_size=1,
                    pcp_size=1,
                )
        finally:
            torch.set_default_device(previous)
        experts = getattr(runner, "routed_experts", runner)
        _LAYER_CACHE[key] = (experts, experts.quant_method, ctx)
    return _LAYER_CACHE[key]


def _vllm_layer_op(
    hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids
):
    """Run vLLM's production FP8 block-wise expert method (layer-level baseline)."""
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context

    num_experts, _, hidden_size = w1.shape
    intermediate_size = w2.shape[2]
    topk = topk_ids.shape[1]
    key = (
        w1.data_ptr(),
        w2.data_ptr(),
        w1_scale.data_ptr(),
        w2_scale.data_ptr(),
        topk,
        hidden_states.dtype,
    )
    force = _LAST_KEY.get("block") != key
    experts, qm, ctx = _get_layer(
        num_experts, hidden_size, intermediate_size, topk, hidden_states.dtype,
        force=force, device=hidden_states.device,
    )
    if force:
        with set_current_vllm_config(ctx):
            experts.w13_weight.data.copy_(w1)
            experts.w2_weight.data.copy_(w2)
            experts.w13_weight_scale_inv.data.copy_(w1_scale)
            experts.w2_weight_scale_inv.data.copy_(w2_scale)
            qm.process_weights_after_loading(experts)
        _LAST_KEY["block"] = key
    with torch.no_grad(), set_current_vllm_config(ctx), set_forward_context(None, ctx):
        return qm.apply(
            layer=experts,
            x=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            shared_experts=None,
            shared_experts_input=None,
        )


def _gems_op(hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids):
    return flaggems_vllm.ops_experts_impl(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        use_fp8_w8a8=True,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        block_shape=list(_BLOCK),
    )


def _get_baseline_op():
    if VENDOR in _FP8_LAYER_VENDORS:
        return _vllm_layer_op
    return None


class FusedMoEFP8BlockwiseBenchmark(base.GenericBenchmarkExcluse1D):
    DEFAULT_SHAPE_DESC = "num_tokens, num_experts, hidden_size, intermediate_size, topk"

    def init_user_config(self):
        super().init_user_config()
        if self.torch_op is None:
            self.to_bench_metrics = [
                metric
                for metric in self.to_bench_metrics
                if metric not in ("latency_base", "speedup")
            ]

    def set_shapes(self, shape_file_path=None):
        _ = shape_file_path
        shapes = list(_SHAPES)
        skip = int(os.environ.get("GEMS_BENCH_SKIP_LAST", "0"))
        if skip:
            shapes = shapes[:-skip]
        only = os.environ.get("GEMS_BENCH_ONLY", "")
        if only:
            wanted = {int(x) for x in only.split(",")}
            shapes = [s for s in shapes if s[0] in wanted]
        self.shapes = shapes


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(
    not _SUPPORTS_FP8,
    reason="requires native FP8 support (per vendor documentation)",
)
def test_fused_moe_fp8_blockwise():
    """Benchmark FlagGems against vLLM's FP8 block-wise FusedMoE layer."""
    bench = FusedMoEFP8BlockwiseBenchmark(
        input_fn=_input_fn,
        op_name="fused_experts_impl",
        torch_op=_get_baseline_op(),
        gems_op=_gems_op,
        dtypes=_get_supported_dtypes(),
    )
    bench.run()

