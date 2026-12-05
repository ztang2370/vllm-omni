"""Bounded one-batch lookahead; validation and final publication remain unchanged."""
from concurrent.futures import ThreadPoolExecutor
import torch
from hs_assembly import assemble_batch


def read(self, attempt, tokens, cfg, mod):
    if tokens > attempt.prompt_len:
        raise ValueError('HS prefix extends past the prompt')
    first_block = attempt.local_tokens // self.block_size
    hashes = attempt.hashes[first_block:tokens // self.block_size]
    if not hashes or len(hashes) * self.block_size != tokens - attempt.local_tokens:
        raise ValueError('incomplete HS prefix')
    outputs = {name: torch.empty((tokens-attempt.local_tokens, self.hidden_size), dtype=self.hs_dtype, device='cpu') for name in ('embedding','hidden')}
    per_batch = max(1, mod._READ_BATCH_BYTES // (self.block_size * self._row_bytes))
    executor = getattr(self, '_probe_hs_cpu_executor', None)
    if executor is None:
        with self._lock:
            executor = getattr(self, '_probe_hs_cpu_executor', None)
            if executor is None:
                executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix='hs-assembly-probe')
                self._probe_hs_cpu_executor = executor

    def fetch(first):
        if attempt.cancelled:raise ValueError('cancelled HS load')
        batch = hashes[first:first+per_batch]
        keys = [mod.hs_key(self.namespace,h) for h in batch]
        return self.connector_worker.store.get_batch([name for key in keys for name in (key,key+':ready')])

    # Each read owns its I/O worker, including a queued job whose submit call
    # raised without returning a Future. Failure cannot outlive this context.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='hs-prefetch-probe') as io:
        pending = io.submit(fetch,0)
        for first in range(0,len(hashes),per_batch):
            if attempt.cancelled:raise ValueError('cancelled HS load')
            batch = hashes[first:first+per_batch]
            values = pending.result()
            if len(values)!=2*len(batch):raise ValueError('HS batch read failed')
            next_first = first+per_batch
            ahead = cfg.get('hs_prefetch',False) and next_first<len(hashes)
            pending = io.submit(fetch,next_first) if ahead else None
            specs = [self._spec(h,first_block+first+i)for i,h in enumerate(batch)]
            assemble_batch(values,specs,outputs,first*self.block_size,mod.decode_hs,lambda:attempt.cancelled,2,executor)
            if not ahead and next_first<len(hashes):pending=io.submit(fetch,next_first)
    return outputs
