"""CPU-only prototype: validated block decode into trusted, preallocated output rows."""
import hashlib
from concurrent.futures import wait


def assemble_group(values,specs,outputs,start_row,decode,cancelled):
    row=start_row
    for index,spec in enumerate(specs):
        if cancelled():raise ValueError('cancelled HS load')
        payload,ready=values[2*index:2*index+2]
        if not isinstance(payload,bytes) or not payload:raise ValueError('missing HS object')
        if ready!=hashlib.sha256(payload).digest():raise ValueError('HS object has no matching completion record')
        tensors=decode(payload,spec)
        end=row+spec.shape[0]
        for name in ('embedding','hidden'):outputs[name][row:end].copy_(tensors[name])
        row=end


def assemble_batch(values,specs,outputs,start_row,decode,cancelled,workers,executor):
    if len(values)!=2*len(specs) or not specs:raise ValueError('HS batch read failed')
    if workers==1:
        assemble_group(values,specs,outputs,start_row,decode,cancelled)
        return
    step=(len(specs)+workers-1)//workers;futures=[];row=start_row
    for first in range(0,len(specs),step):
        group=specs[first:first+step]
        futures.append(executor.submit(assemble_group,values[2*first:2*(first+len(group))],group,outputs,row,decode,cancelled))
        row+=sum(spec.shape[0]for spec in group)
    # A failure must not release staging while another CPU task still reads it.
    wait(futures)
    for future in futures:future.result()
