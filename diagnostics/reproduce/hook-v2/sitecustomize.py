"""Diagnostic prototypes scoped to Mooncake instances; no local-path or kernel patches."""
import builtins,functools,json,os,sys
from pathlib import Path
ORIGINAL_IMPORT=builtins.__import__

def install(mod):
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from hs_assembly import assemble_batch
    control=Path(os.environ['PR10491_OVF_CONTROL'])
    def settings():return json.loads(control.read_text())
    class ReadStore:
        def __init__(self,store):self.original=store
        def __getattr__(self,name):return getattr(self.original,name)
        def batch_get_into_multi_buffers(self,keys,pointers,sizes,prefer_alloc_in_same_node=False):
            budget=int(settings().get('kv_chunk_bytes',0))
            if budget<=0:return self.original.batch_get_into_multi_buffers(keys,pointers,sizes,prefer_alloc_in_same_node)
            result=[];first=0;used=0
            for index,parts in enumerate(sizes):
                nbytes=sum(parts)
                if index>first and used+nbytes>budget:
                    result.extend(self.original.batch_get_into_multi_buffers(keys[first:index],pointers[first:index],sizes[first:index],prefer_alloc_in_same_node));first=index;used=0
                used+=nbytes
            if first<len(keys):result.extend(self.original.batch_get_into_multi_buffers(keys[first:],pointers[first:],sizes[first:],prefer_alloc_in_same_node))
            assert len(result)==len(keys)
            return result
    worker=mod.JointStoreWorker;original_register=worker.register_kv_caches
    @functools.wraps(original_register)
    def register(self,*args,**kwargs):
        result=original_register(self,*args,**kwargs)
        for thread in self.kv_recv_threads:
            if not isinstance(thread.store,ReadStore):thread.store=ReadStore(thread.store)
        return result
    worker.register_kv_caches=register
    connector=mod.OmniMooncakeStoreConnector;original_init=connector.__init__;original_read=connector._read_hs_blocks;original_shutdown=connector.shutdown
    @functools.wraps(original_read)
    def read(self,attempt,tokens):
        cfg=settings()
        if cfg.get('hs_assembly','legacy')=='legacy':return original_read(self,attempt,tokens)
        workers=int(cfg.get('hs_workers',2));assert workers in (1,2,4)
        if tokens>attempt.prompt_len:raise ValueError('HS prefix extends past the prompt')
        first_block=attempt.local_tokens//self.block_size
        hashes=attempt.hashes[first_block:tokens//self.block_size]
        if not hashes or len(hashes)*self.block_size!=tokens-attempt.local_tokens:raise ValueError('incomplete HS prefix')
        outputs={name:torch.empty((tokens-attempt.local_tokens,self.hidden_size),dtype=self.hs_dtype,device='cpu')for name in ('embedding','hidden')}
        per_batch=max(1,mod._READ_BATCH_BYTES//(self.block_size*self._row_bytes))
        for first in range(0,len(hashes),per_batch):
            if attempt.cancelled:raise ValueError('cancelled HS load')
            batch=hashes[first:first+per_batch]
            keys=[mod.hs_key(self.namespace,h)for h in batch]
            values=self.connector_worker.store.get_batch([n for k in keys for n in (k,k+':ready')])
            specs=[self._spec(h,first_block+first+i)for i,h in enumerate(batch)]
            executor=getattr(self,'_probe_hs_cpu_executor',None)
            if workers>1 and executor is None:
                with self._lock:
                    executor=getattr(self,'_probe_hs_cpu_executor',None)
                    if executor is None:
                        executor=ThreadPoolExecutor(max_workers=4,thread_name_prefix='hs-assembly-probe');self._probe_hs_cpu_executor=executor
            assemble_batch(values,specs,outputs,first*self.block_size,mod.decode_hs,lambda:attempt.cancelled,workers,executor)
        return outputs
    connector._read_hs_blocks=read
    # Optional external-promotion pipeline; pure local never loads this hook.
    from vllm_omni.core.prefix_cache import manager as manager_module
    pipeline_namespace=dict(manager_module.__dict__)
    pipeline_source=control.parent/'promote-pipeline.py'
    exec(compile(pipeline_source.read_text(),str(pipeline_source),'exec'),pipeline_namespace)
    pipeline= pipeline_namespace['promote_blocks']
    original_promote=manager_module.OmniPrefixCacheManager.promote_blocks
    @functools.wraps(original_promote)
    def promote(self,*args,**kwargs):
        if settings().get('promotion_pipeline',False):return pipeline(self,*args,**kwargs)
        return original_promote(self,*args,**kwargs)
    manager_module.OmniPrefixCacheManager.promote_blocks=promote
    @functools.wraps(original_shutdown)
    def shutdown(self):
        try:return original_shutdown(self)
        finally:
            executor=getattr(self,'_probe_hs_cpu_executor',None)
            if executor is not None:executor.shutdown(wait=True,cancel_futures=True)
    connector.shutdown=shutdown

def hook(name,globals=None,locals=None,fromlist=(),level=0):
    result=ORIGINAL_IMPORT(name,globals,locals,fromlist,level)
    mod=sys.modules.get('vllm_omni.distributed.kv_transfer.mooncake.connector')
    if mod is not None and getattr(mod,'OmniMooncakeStoreConnector',None) is not None:
        builtins.__import__=ORIGINAL_IMPORT
        if not getattr(mod,'_overflow_probe_installed',False):
            mod._overflow_probe_installed=True;install(mod)
    return result
if os.environ.get('PR10491_OVF_CONTROL'):builtins.__import__=hook
