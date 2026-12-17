import torch as t
import time
def start(id):
    t.cuda.set_device(id)
    limit=3*1024**3
    t.cuda.set_per_process_memory_fraction(limit/t.cuda.get_device_properties(id).total_memory,id)
    ready()
def ready():
    t.cuda.empty_cache()
    for i in range(60):
        if t.cuda.mem_get_info()[0]>5*1024**3:return
        time.sleep(5)
    raise RuntimeError('No 5 GiB margin')
