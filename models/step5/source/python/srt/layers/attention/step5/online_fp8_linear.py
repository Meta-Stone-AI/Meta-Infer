from __future__ import annotations

from os import getenv as _step5_getenv
_step5_role = _step5_getenv("METAINFER_ROLE")
if _step5_role not in ("prefill", "decode"):
    raise RuntimeError("Step5 requires METAINFER_ROLE=prefill or METAINFER_ROLE=decode")

import torch
import triton
import triton.language as tl
@triton.jit
def _per_token_fp8_quant_kernel(X, Y, S, M, K: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_K)
    amax = 0.0
    for k0 in range(0, K, BLOCK_K):
        c = k0 + cols
        mask = c < K
        v = tl.load(X + row * K + c, mask, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
    scale = tl.maximum(amax, 1e-12) / 448.0
    inv_scale = 1.0 / scale
    tl.store(S + row, scale)
    for k0 in range(0, K, BLOCK_K):
        c = k0 + cols
        mask = c < K
        v = tl.load(X + row * K + c, mask, other=0.0).to(tl.float32)
        tl.store(Y + row * K + c, (v * inv_scale).to(tl.float8e4nv), mask)

if _step5_role == "prefill":
    @triton.jit
    def _single_pass_row_fp8(X, Y, S, K:tl.constexpr, BLOCK:tl.constexpr):
        row=tl.program_id(0)
        cols=tl.arange(0,BLOCK)
        value=tl.load(X+row*K+cols,cols<K,other=0.).to(tl.float32)
        scale=tl.maximum(tl.max(tl.abs(value)),1e-12)/448.
        tl.store(S+row,scale)
        tl.store(Y+row*K+cols,(value*(1./scale)).to(tl.float8e4nv),cols<K)
    class Step5OnlineFp8LinearMethod:
        """Drop-in replacement for LinearBase.quant_method using W8A8 FP8 scaled_mm."""

        def __init__(self, weight_bf16: torch.Tensor):
            w_f32 = weight_bf16.float()
            w_scale = (w_f32.abs().amax(dim=1).clamp(min=1e-12) / 448.0).contiguous()
            w_fp8 = (w_f32 / w_scale[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            self.w_fp8_t = w_fp8.t()
            self.w_scale = w_scale.view(1, -1)
            self.in_features = weight_bf16.shape[1]
            self.out_features = weight_bf16.shape[0]

        def process_weights_after_loading(self, layer):
            return None

        def apply(self, layer, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
            orig_shape = x.shape[:-1]
            x_2d = x.reshape(-1, self.in_features)
            if not x_2d.is_contiguous():
                x_2d = x_2d.contiguous()
            M, K = x_2d.shape
            if M == 0:
                out = x_2d.new_empty((0, self.out_features), dtype=torch.bfloat16)
                return out.reshape(*orig_shape, self.out_features)
            y_fp8 = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x_2d.device)
            s_a = torch.empty((M, 1), dtype=torch.float32, device=x_2d.device)
            if M >= 32 and K in (1536,4096,12288,13824):
                _single_pass_row_fp8[(M,)](x_2d,y_fp8,s_a,K,triton.next_power_of_2(K),num_warps=8)
            else:
                _per_token_fp8_quant_kernel[(M,)](x_2d, y_fp8, s_a, M, K, 1024, num_warps=4)
            out = torch._scaled_mm(
                y_fp8,
                self.w_fp8_t,
                scale_a=s_a,
                scale_b=self.w_scale,
                bias=bias,
                out_dtype=torch.bfloat16,
            )
            return out.reshape(*orig_shape, self.out_features)

else:
    _SMALL_FP8_SHAPES_LOGGED = set()
    _MEASURED={(4, 384, 4096): 16, (4, 1024, 4096): 16, (4, 1920, 4096): 16, (4, 4096, 1536): 16, (4, 4096, 4096): 16, (8, 384, 4096): 16, (8, 1024, 4096): 16, (8, 1920, 4096): 16, (8, 4096, 1536): 16, (8, 4096, 4096): 8, (12, 384, 4096): (16, 16, 32, 128, 2, 3), (12, 1024, 4096): 16, (12, 1920, 4096): 16, (12, 4096, 1536): 16, (12, 4096, 4096): 16, (16, 384, 4096): (16, 16, 32, 128, 2, 3), (16, 1024, 4096): (8, 16, 32, 128, 2, 3), (16, 1920, 4096): 16, (16, 4096, 1536): 16, (20, 384, 4096): (16, 32, 64, 128, 4, 3), (20, 1024, 4096): (8, 32, 32, 128, 2, 3), (20, 4096, 1536): 8, (24, 1024, 4096): (8, 32, 32, 128, 2, 3), (24, 4096, 1536): 8, (28, 1024, 4096): (8, 32, 32, 128, 2, 3), (28, 4096, 1536): 8, (32, 1024, 4096): (8, 32, 32, 128, 2, 3), (32, 4096, 1536): 8, (36, 384, 4096): (16, 32, 32, 64, 4, 3), (36, 1024, 4096): (8, 32, 32, 128, 2, 3), (36, 4096, 1536): (2, 32, 64, 128, 4, 3), (36, 4096, 4096): (2, 32, 64, 128, 4, 3), (40, 384, 4096): (16, 32, 32, 64, 4, 3), (40, 1024, 4096): (8, 32, 32, 128, 2, 3), (40, 1920, 4096): (8, 32, 64, 64, 2, 3), (40, 4096, 1536): (2, 32, 64, 128, 4, 3), (40, 4096, 4096): (2, 32, 64, 128, 4, 3), (44, 384, 4096): (16, 32, 32, 64, 4, 3), (44, 1024, 4096): (8, 32, 32, 128, 2, 3), (44, 1920, 4096): (8, 32, 64, 64, 2, 3), (44, 4096, 1536): (2, 32, 64, 128, 4, 3), (44, 4096, 4096): (2, 32, 64, 128, 4, 3), (48, 384, 4096): (16, 32, 32, 64, 4, 3), (48, 1024, 4096): (8, 32, 32, 128, 2, 3), (48, 1920, 4096): (8, 32, 64, 64, 2, 3), (48, 4096, 1536): (2, 32, 64, 128, 4, 3), (48, 4096, 4096): (2, 32, 64, 128, 4, 3), (52, 384, 4096): (16, 32, 32, 64, 4, 3), (52, 1024, 4096): (8, 32, 64, 128, 4, 3), (52, 1920, 4096): (8, 32, 64, 64, 2, 3), (52, 4096, 1536): (2, 32, 64, 128, 4, 3), (52, 4096, 4096): (2, 32, 64, 128, 4, 3), (56, 384, 4096): (16, 32, 32, 64, 4, 3), (56, 1024, 4096): (8, 32, 64, 128, 4, 3), (56, 1920, 4096): (4, 32, 64, 128, 4, 3), (56, 4096, 1536): (2, 32, 64, 128, 4, 3), (56, 4096, 4096): (2, 32, 64, 128, 4, 3), (60, 384, 4096): (16, 32, 32, 64, 4, 3), (60, 1024, 4096): (8, 32, 64, 128, 4, 3), (60, 1920, 4096): (4, 32, 64, 128, 4, 3), (60, 4096, 1536): (2, 32, 64, 128, 4, 3), (60, 4096, 4096): (2, 32, 64, 128, 4, 3), (64, 384, 4096): (16, 32, 32, 64, 4, 3), (64, 1024, 4096): (8, 32, 32, 128, 2, 3), (64, 1920, 4096): (4, 32, 64, 128, 4, 3), (64, 4096, 1536): (2, 32, 64, 128, 4, 3), (64, 4096, 4096): (2, 32, 64, 128, 4, 3)}
    _MEASURED.update({(144, 384, 4096): (8, 32, 64, 128, 4, 3),
     (144, 1024, 4096): (8, 32, 64, 128, 4, 3),
     (144, 1920, 4096): (2, 32, 64, 128, 4, 3),
     (144, 3456, 4096): (1, 32, 64, 64, 4, 3),
     (144, 4096, 192): (1, 32, 64, 64, 4, 3),
     (144, 4096, 4096): (1, 32, 64, 64, 4, 3),
     (144, 4096, 8192): (8, 32, 64, 128, 4, 3),
     (150, 384, 4096): (8, 32, 64, 128, 4, 3),
     (150, 1024, 4096): (8, 32, 64, 128, 4, 3),
     (150, 1920, 4096): (1, 32, 64, 64, 4, 3),
     (150, 3456, 4096): (1, 32, 64, 64, 4, 3),
     (150, 4096, 192): (1, 32, 64, 64, 4, 3),
     (150, 4096, 4096): (1, 32, 64, 64, 4, 3),
     (150, 4096, 8192): (8, 32, 64, 128, 4, 3),
     (156, 384, 4096): (8, 32, 64, 128, 4, 3),
     (156, 1024, 4096): (8, 32, 64, 128, 4, 3),
     (156, 1920, 4096): (1, 32, 64, 64, 4, 3),
     (156, 3456, 4096): (1, 32, 64, 64, 4, 3),
     (156, 4096, 192): (1, 32, 64, 64, 4, 3),
     (156, 4096, 4096): (1, 32, 64, 64, 4, 3),
     (156, 4096, 8192): (8, 32, 64, 128, 4, 3)})
    _PACK=((384, 4096), (1024, 4096), (1920, 4096), (4096, 1536), (4096, 4096))
    class Step5OnlineFp8LinearMethod:
        """Drop-in replacement for LinearBase.quant_method using W8A8 FP8 scaled_mm."""

        def __init__(self, weight_bf16: torch.Tensor):
            w_f32 = weight_bf16.float()
            w_scale = (w_f32.abs().amax(dim=1).clamp(min=1e-12) / 448.0).contiguous()
            w_fp8 = (w_f32 / w_scale[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            self.w_fp8_t = w_fp8.t()
            self.w_scale = w_scale.view(1, -1)
            self.in_features = weight_bf16.shape[1]
            self.out_features = weight_bf16.shape[0]

            self.sm120_direct_w = None
            if ((self.out_features,self.in_features) in _PACK
                    and torch.cuda.get_device_capability(w_fp8.device)==(12,0)):
                from sglang.kernels.ops.attention.step5.direct_fp8 import pack
                self.sm120_direct_w = pack(w_fp8)

        def process_weights_after_loading(self, layer):
            return None

        def apply(self, layer, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
            orig_shape = x.shape[:-1]
            x_2d = x.reshape(-1, self.in_features)
            if not x_2d.is_contiguous():
                x_2d = x_2d.contiguous()
            M, K = x_2d.shape
            if M == 0:
                out = x_2d.new_empty((0, self.out_features), dtype=torch.bfloat16)
                return out.reshape(*orig_shape, self.out_features)
            if (1 <= M <= 96 or (M,self.out_features,K) in _MEASURED) and x_2d.dtype == torch.bfloat16 and bias is None:
                from sglang.kernels.ops.attention.step5.small_fp8_linear import quant, gemm
                # Tune the groups independently. Profiles outside the measured matrix
                # families keep their original rowwise scaled_mm implementation.
                config = None
                shape = self.out_features, K

                rule = _MEASURED.get((M,self.out_features,K))
                if rule is not None and torch.cuda.get_device_capability(x_2d.device)==(12,0):
                    a8, scales = quant(x_2d)
                    if isinstance(rule,int):
                        from sglang.kernels.ops.attention.step5.direct_fp8 import projection
                        out = projection(a8,self.sm120_direct_w,scales,self.w_scale,rule)
                    else:
                        p,bm,bn,bk,nw,st=rule
                        out = gemm(a8,self.w_fp8_t.t(),scales,self.w_scale,parts=p,n=bn,k=bk,
                                   warps=nw,block_m=bm,stages=st)
                    key = (*shape,M,"measured")
                    if key not in _SMALL_FP8_SHAPES_LOGGED:
                        import logging
                        _SMALL_FP8_SHAPES_LOGGED.add(key)
                        logging.getLogger(__name__).info("Step5 measured projection N,K=%s M=%d config=%s",shape,M,rule)
                    return out.reshape(*orig_shape,self.out_features)
                block_m = 16
                stages = 2
                if M in (24, 28, 32) and shape == (384, 4096):
                    config = (16, 64, 64)
                    block_m = 32
                    stages = 3
                elif M in (24, 28, 32) and shape == (4096, 192):
                    config = (1, 64, 256)
                    block_m = 32
                elif M > 36:
                    if shape == (384, 4096):
                        config = (8, 64, 128)
                    elif shape == (1920, 4096):
                        config = (8, 128 if M <= 64 else 64, 64)
                        block_m = 32
                    elif shape == (4096, 192):
                        config = (1, 64, 64)
                    elif shape == (4096, 1536) and M <= 64:
                        config = (1, 64, 128)
                        block_m = 32
                    elif shape == (4096, 4096):
                        config = (4, 128, 64)
                        block_m = 32
                elif shape == (1920, 4096):
                    config = (16, 64, 64) if M <= 4 else (8, 64, 128)
                elif shape == (384, 4096):
                    config = (16, 64, 64)
                elif shape == (4096, 192):
                    config = (1, 32, 64)
                elif shape == (4096, 1536):
                    config = (8, 64, 128) if M <= 32 else (1, 32, 64)
                elif shape == (4096, 4096) and M <= 32:
                    config = (8, 64, 128)
                if config is not None:
                    new_tactic = M in (24, 28, 32) and shape in ((384, 4096), (4096, 192))
                    measured_group = (*shape, M if new_tactic else M > 36)
                    if measured_group not in _SMALL_FP8_SHAPES_LOGGED:
                        import logging
                        logging.getLogger(__name__).info("Step5 tiled FP8 linear active N,K=%s rows=%d", shape, M)
                        _SMALL_FP8_SHAPES_LOGGED.add(measured_group)
                    a8, scales = quant(x_2d)
                    parts, bn, bk = config
                    out = gemm(
                        a8, self.w_fp8_t.t(), scales, self.w_scale,
                        parts=parts, n=bn, k=bk, block_m=block_m, stages=stages,
                    )
                    return out.reshape(*orig_shape, self.out_features)
            y_fp8 = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x_2d.device)
            s_a = torch.empty((M, 1), dtype=torch.float32, device=x_2d.device)
            _per_token_fp8_quant_kernel[(M,)](x_2d, y_fp8, s_a, M, K, 1024, num_warps=4)
            out = torch._scaled_mm(
                y_fp8,
                self.w_fp8_t,
                scale_a=s_a,
                scale_b=self.w_scale,
                bias=bias,
                out_dtype=torch.bfloat16,
            )
            return out.reshape(*orig_shape, self.out_features)

def convert_linear_to_online_fp8(linear_module) -> bool:
    weight = getattr(linear_module, "weight", None)
    if (
        weight is None
        or weight.ndim != 2
        or weight.dtype != torch.bfloat16
        or not weight.is_cuda
    ):
        return False
    n, k = weight.shape
    if n % 16 != 0 or k % 16 != 0:
        return False
    method = Step5OnlineFp8LinearMethod(weight.data)
    linear_module.quant_method = method
    # Free BF16 weight memory while keeping a minimal placeholder param.
    linear_module.weight = torch.nn.Parameter(
        torch.empty((0,), dtype=torch.bfloat16, device=weight.device),
        requires_grad=False,
    )
    return True
class Step5OnlineFp8LinearModule(torch.nn.Module):
    """Drop-in replacement for plain torch.nn.Linear using W8A8 FP8 scaled_mm."""

    def __init__(self, linear_module: torch.nn.Linear):
        super().__init__()
        self.method = Step5OnlineFp8LinearMethod(linear_module.weight.data)
        self.bias = linear_module.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.method.apply(self, x, self.bias)
def wrap_nn_linear_to_online_fp8(linear_module: torch.nn.Linear):
    weight = getattr(linear_module, "weight", None)
    if (
        weight is None
        or weight.ndim != 2
        or weight.dtype != torch.bfloat16
        or not weight.is_cuda
    ):
        return linear_module, False
    n, k = weight.shape
    if n % 16 != 0 or k % 16 != 0:
        return linear_module, False
    return Step5OnlineFp8LinearModule(linear_module), True
