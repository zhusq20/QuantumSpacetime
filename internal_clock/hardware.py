from pathlib import Path
import csv, json, datetime, platform
import numpy as np
import torch
s=dict(python=platform.python_version(),numpy=np.__version__,pytorch=torch.__version__,cuda=torch.version.cuda,steps={})
for tag in ['first-generate','generate','rotor','replay','energy','winding','replication']:
    if tag=='first-generate' and not Path('results/logs/first-generate-gpu.csv').exists(): continue
    with open('results/logs/'+tag+'-gpu.csv') as g:
        rows=list(csv.reader(g))[1:]
    stamps=[datetime.datetime.strptime(z[0],'%Y/%m/%d %H:%M:%S.%f') for z in rows]
    pct={i:[int(z[3].split()[0]) for z in rows if int(z[1])==i] for i in range(8)}
    s['steps'][tag]=dict(model=rows[0][2].strip(),samples_per_gpu=len(pct[0]),
      duration_between_samples_s=(max(stamps)-min(stamps)).total_seconds(),
      start=str(min(stamps)),end=str(max(stamps)),
      peak_memory_MiB=max([int(z[4].split()[0]) for z in rows]),
      peak_utilization_percent=[max(x) for x in pct.values()],
      mean_utilization_percent=np.mean([i for x in pct.values() for i in x]))
    print(tag,s['steps'][tag])
Path('results/hardware.json').write_text(json.dumps(s,indent=2))
