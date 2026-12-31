"""Decode-only B12x W4A4 target; original FP8 prefill and draft remain active."""
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import sys

TARGET = 'sglang.srt.layers.quantization.fp8'


def patch(module):
    cls = module.Fp8MoEMethod
    if getattr(cls, '_metainfer_sm12x_installed', False):
        return
    original = cls.apply
    original_process = cls.process_weights_after_loading

    def apply(self, layer, dispatch_output):
        x = dispatch_output.hidden_states
        cfg = self.moe_runner_config
        eligible = (self.block_quant and self.runner.runner_backend.is_triton()
            and x.is_cuda and x.dtype == module.torch.bfloat16
            and x.ndim == 2 and x.shape[1] == 4096 and 0 < x.shape[0] <= 64
            and tuple(layer.w13_weight.shape) == (289, 512, 4096)
            and tuple(layer.w2_weight.shape[1:]) == (4096, 256)
            and cfg.activation == 'silu' and cfg.is_gated
            and not cfg.no_combine and not cfg.apply_router_weight_on_input
            and cfg.gemm1_alpha is None and cfg.gemm1_clamp_limit is None
            # Clamp-10 Triton path always uses split gate/up; its interleave flag
            # is only consumed by the separate gemm1_alpha path (excluded above).
            and cfg.swiglu_limit == 10.0)
        if not eligible:
            result = original(self, layer, dispatch_output)
            shape = tuple(layer.w13_weight.shape)
            label = 'draft-fp8' if shape == (288,512,4096) else 'prefill-fp8' if shape == (289,512,4096) and x.shape[0] >= 2048 else None
            marker = '_metainfer_'+str(label)+'_proved'
            if label and not getattr(self, marker, False):
                assert layer.w13_weight.dtype == module.torch.float8_e4m3fn
                folder = Path(os.environ['METAINFER_GLM_FLASH_SM12X_LOG_DIR'])
                folder.mkdir(parents=True, exist_ok=True)
                row = dict(pid=os.getpid(),device=x.device.index,experts=shape[0],batch=x.shape[0],
                    backend='ORIGINAL_FP8',scope=label,original_apply_returned=True,
                    original_weight_bytes=layer.w13_weight.numel()+layer.w2_weight.numel(),MTP='3/1/4')
                with (folder/f'{label}-{os.getpid()}.jsonl').open('a') as stream:
                    stream.write(json.dumps(row)+'\n')
                setattr(self,marker,True)
            return result
        from b12x_shared_mxfp4_op import ExpertOp
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
        if not hasattr(layer, '_metainfer_sm12x_op'):
            raise RuntimeError('MXFP4 views must be prepared before KV pool allocation')
        weights, ids, _ = dispatch_output.topk_output
        if cfg.routed_scaling_factor is not None:
            weights = weights * cfg.routed_scaling_factor
        output = layer._metainfer_sm12x_op(x, ids, weights)
        if cfg.inplace:
            x.copy_(output)
            output = x
        if not getattr(self, '_metainfer_sm12x_proved', False):
            # One metadata receipt per method, no tensor synchronization/copies.
            folder = Path(os.environ['METAINFER_GLM_FLASH_SM12X_LOG_DIR'])
            folder.mkdir(parents=True, exist_ok=True)
            receipt = dict(pid=os.getpid(), device=x.device.index, batch=x.shape[0],
                experts=layer.w13_weight.shape[0], topk=ids.shape[1],
                backend='B12x MXFP4xMXFP4 fused MoE with stream-shared scratch',
                original_FP8_retained_for_large_prefill=True, extra_MXFP4_before_KV_allocation=True, MTP='3/1/4')
            with (folder/f'engagement-{os.getpid()}.jsonl').open('a') as stream:
                stream.write(json.dumps(receipt)+'\n')
            self._metainfer_sm12x_proved = True
        return StandardCombineInput(hidden_states=output)

    def process_weights_after_loading(self, layer):
        original_process(self, layer)
        cfg = getattr(self, 'moe_runner_config', None)
        if (self.block_quant and cfg is not None and cfg.swiglu_limit == 10.0
            and self.runner.runner_backend.is_triton()
            and tuple(layer.w13_weight.shape) == (289, 512, 4096)
            and tuple(layer.w2_weight.shape[1:]) == (4096, 256)
            and not hasattr(layer, '_metainfer_sm12x_op')):
            from b12x_shared_mxfp4_op import ExpertOp
            layer._metainfer_sm12x_op = ExpertOp(layer.w13_weight, layer.w2_weight,
                layer.w13_weight_scale_inv, layer.w2_weight_scale_inv, 10.0)
            op = layer._metainfer_sm12x_op
            receipt = dict(pid=os.getpid(), device=layer.w13_weight.device.index,
                layer_id=cfg.layer_id, experts=op.E, before_KV_pool_allocation=True,
                original_FP8_bytes=layer.w13_weight.numel()+layer.w2_weight.numel(),
                extra_compressed_bytes=sum(t.numel()*t.element_size() for t in [op.w13,op.w2,op.s13,op.s2,op.alpha]),
                GPU_allocated_bytes=module.torch.cuda.memory_allocated())
            folder = Path(os.environ['METAINFER_GLM_FLASH_SM12X_LOG_DIR'])
            folder.mkdir(parents=True, exist_ok=True)
            with (folder/f'compression-{os.getpid()}.jsonl').open('a') as stream:
                stream.write(json.dumps(receipt)+'\n')

    cls.process_weights_after_loading = process_weights_after_loading
    cls.apply = apply
    cls._metainfer_sm12x_installed = True


class Loader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        return self.original.create_module(spec) if hasattr(self.original, 'create_module') else None

    def exec_module(self, module):
        self.original.exec_module(module)
        patch(module)


class Finder(importlib.abc.MetaPathFinder):
    _metainfer_sm12x_finder = True
    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET:
            return None
        # Preserve all other finders (including the editable SGLang installation).
        for finder in sys.meta_path:
            if getattr(finder, '_metainfer_sm12x_finder', False):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                spec.loader = Loader(spec.loader)
                return spec
        return None


def install():
    if os.environ.get('METAINFER_GLM_FLASH_ENABLE_SM12X_MOE') == '1':
        if TARGET in sys.modules:
            patch(sys.modules[TARGET])
        else:
            if not any(getattr(f, '_metainfer_sm12x_finder', False) for f in sys.meta_path):
                sys.meta_path.insert(0, Finder())
