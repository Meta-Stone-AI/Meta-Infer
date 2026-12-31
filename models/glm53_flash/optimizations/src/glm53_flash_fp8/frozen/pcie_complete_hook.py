"""Select measured PCIe tactics for the supported CUDA graph shapes."""
import importlib.abc
import json
import os
from pathlib import Path
import sys

TARGET='sglang.srt.distributed.device_communicators.pcie_ipc_ar'

def patch(module):
    cls=module.PcieIpcCommunicator
    if getattr(cls,'_metainfer_measured_pcie',False):return
    import torch
    from flashinfer.comm.pcie_ipc_policy import IpcLaunchConfig
    evidence=Path(os.environ['METAINFER_GLM_FLASH_SM12X_LOG_DIR'])
    records=json.loads(Path('/opt/meta-infer/glm_flash/sm12x/pcie_complete_configs.json').read_text())
    configs={int(x['M']):IpcLaunchConfig(**x['config']) for x in records['rows']}
    old_should=cls.should_pcie_ipc_ar
    seen=set()
    def should(self,inp):
        return (inp.ndim==2 and inp.shape[1]==4096 and inp.shape[0] in configs
                and old_should(self,inp))
    def reduce(self,inp):
        assert self.max_numel==64*4096,'Measured tactic workspace geometry differs'
        assert self._workspace.profile==records['profile'],'PCIe topology differs from qualification'
        stream=torch.cuda.current_stream()
        if self._bound_stream is None or stream!=self._bound_stream:
            self._workspace.rebind_stream();self._bound_stream=stream
        out=self._workspace.all_reduce(inp,config=configs[inp.shape[0]])
        key=(inp.device.index,int(inp.shape[0]))
        if key not in seen and not torch.cuda.is_current_stream_capturing():
            evidence.mkdir(parents=True,exist_ok=True)
            row=dict(pid=os.getpid(),device=key[0],rows=key[1],hidden=4096,
                max_numel=self.max_numel,profile=self._workspace.profile,
                measured_config=next(x['config'] for x in records['rows'] if x['M']==key[1]),
                actual_native_call_returned=True,unmeasured_shapes_fall_back=True)
            with (evidence/f'pcie-{os.getpid()}.jsonl').open('a') as handle:handle.write(json.dumps(row)+'\n')
            seen.add(key)
        return out
    cls.should_pcie_ipc_ar=should
    cls.pcie_ipc_all_reduce=reduce
    cls._metainfer_measured_pcie=True

class Loader(importlib.abc.Loader):
    def __init__(self,original):self.original=original
    def create_module(self,spec):return self.original.create_module(spec) if hasattr(self.original,'create_module') else None
    def exec_module(self,module):self.original.exec_module(module);patch(module)

class Finder(importlib.abc.MetaPathFinder):
    _metainfer_pcie_finder=True
    def find_spec(self,fullname,path=None,target=None):
        if fullname!=TARGET:return None
        for finder in sys.meta_path:
            if getattr(finder,'_metainfer_pcie_finder',False):continue
            spec=finder.find_spec(fullname,path,target)
            if spec is not None:spec.loader=Loader(spec.loader);return spec
        return None

def install():
    if os.environ.get('METAINFER_GLM_FLASH_ENABLE_TUNED_PCIE')=='1':
        if TARGET in sys.modules:patch(sys.modules[TARGET])
        elif not any(getattr(f,'_metainfer_pcie_finder',False) for f in sys.meta_path):sys.meta_path.insert(0,Finder())
