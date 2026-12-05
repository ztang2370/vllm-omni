"""Diagnostic only: split native KV reads, without per-operation timers."""
import builtins,json,os,sys
from pathlib import Path
ORIGINAL_IMPORT=builtins.__import__

def hook(name,globals=None,locals=None,fromlist=(),level=0):
    result=ORIGINAL_IMPORT(name,globals,locals,fromlist,level)
    m=sys.modules.get('vllm_omni.distributed.kv_transfer.mooncake.connector')
    if m is not None and getattr(m,'OmniMooncakeStoreConnector',None) is not None:
        builtins.__import__=ORIGINAL_IMPORT
        from mooncake.store import MooncakeDistributedStore as Store
        original=Store.batch_get_into_multi_buffers
        control=Path(os.environ['PR10491_KV_CHUNK_CONTROL'])
        def read(self,keys,pointers,sizes,prefer_alloc_in_same_node=False):
            state=json.loads(control.read_text())
            n=int(state.get('kv_max_keys',0));assert n>=0
            if n==0 or len(keys)<=n:
                return original(self,keys,pointers,sizes,prefer_alloc_in_same_node)
            result=[]
            for i in range(0,len(keys),n):
                result.extend(original(self,keys[i:i+n],pointers[i:i+n],sizes[i:i+n],prefer_alloc_in_same_node))
            assert len(result)==len(keys)
            return result
        Store.batch_get_into_multi_buffers=read
    return result
if os.environ.get('PR10491_KV_CHUNK_CONTROL'):builtins.__import__=hook
