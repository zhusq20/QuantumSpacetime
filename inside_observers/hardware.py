"""System-wide snapshots include other workloads. Per-worker allocations are logged separately."""
import csv,platform,json
from pathlib import Path
import numpy as np,torch,scipy
tags=['survey','council','reversible','network','retention','timing','compatible']
meta=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
          scipy=scipy.__version__,cuda=torch.version.cuda,hardware='NVIDIA L20X',
          note='Shared host. GPU utilization in nvidia-smi includes unrelated jobs. Each worker had a 3 GiB PyTorch allocator cap.',
          jobs={})
for tag in tags:
    with open('results/logs/'+tag+'-gpu.csv') as f:rows=list(csv.reader(f))[1:]
    assert set(int(row[1]) for row in rows)==set(range(8))
    data=[Path(f'results/logs/{tag}-{i}.txt').read_text().strip().splitlines() for i in range(8)]
    meta['jobs'][tag]=dict(first_sample=rows[0][0],last_sample=rows[-1][0],
      peak_allocated_mib=[float(r[-1].split()[-1]) for r in data],
      worker_compute_seconds=[float(r[-1].split()[-2]) for r in data])
Path('results/hardware.json').write_text(json.dumps(meta,indent=2))
