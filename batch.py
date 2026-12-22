"""Create a dataset of seeded, independently checked manipulation episodes."""
from __future__ import annotations
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
from prompt import parse,EXAMPLE
from studio_engine import simulate

def generate_one(args):
    cfg,target,render=args
    return {'file':target.name,**simulate(cfg,target,render=render)}

def generate(cfg,folder,count,workers=2,render=True,callback=None):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    if any(folder.glob('*.h5')):raise ValueError('Choose an empty episode directory.')
    jobs=[({**cfg,'seed':cfg['seed']+i},folder/f'{i:04d}.h5',render) for i in range(count)]
    rows=[]
    started=time.monotonic()
    with ProcessPoolExecutor(max_workers=min(count,workers)) as pool:
        for row in pool.map(generate_one,jobs):
            rows.append(row)
            if callback: callback(row, len(rows), count)
    meta={'config':cfg,'render':render,'seconds':time.monotonic()-started,'successes':sum(r['success'] for r in rows),'episodes':rows}
    (folder/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    return meta

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prompt',default=EXAMPLE)
    p.add_argument('--grip',choices=['standard','firm','precision'],default='standard')
    p.add_argument('--count',type=int,default=1)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--physics-only',action='store_true')
    p.add_argument('--lerobot',action='store_true')
    p.add_argument('--successful-only',action='store_true',help='Filter LeRobot export. Raw HDF5 keeps all attempts.')
    a=p.parse_args()
    if a.count<1 or a.workers<1:p.error('Choose a positive count and number of workers')
    if a.lerobot and a.physics_only:p.error('Image export needs rendering.')
    cfg=parse(a.prompt,dict(seed=a.seed,grip=a.grip))
    data=generate(cfg,a.output,a.count,a.workers,not a.physics_only,lambda r,n,t: print(n,'/',t,r['reason'],flush=True))
    print(data['successes'],'passed out of',len(data['episodes']))
    if a.lerobot:
        from lerobot_agent import export
        export([a.output/r['file'] for r in data['episodes'] if not a.successful_only or r['success']],a.output/'lerobot')
