"""Physics-only evaluation, no cameras. Each specified seed is attempted once."""
import argparse, csv, json, random, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import statistics
from studio_engine import simulate

def config(i,stress):
    seed=100001+i
    rng=random.Random(seed)
    return dict(seed=seed,object=['mug','cylinder','block'][i%3],
           goal=['bowl','tray','bin'][i//3%3],direction=['left_to_right','right_to_left'][i//9%2],
           distractors=rng.randrange(5), variation=1,
           mass=round(rng.uniform(.18,.45) if stress else rng.uniform(.04,.14),4),
           friction=round(rng.uniform(.1,.65) if stress else rng.uniform(.8,1.8),4))

def trial(cfg):
    row=cfg.copy()
    try:
        score=simulate(cfg,None,render=False)
        row.update({k:v for k,v in score.items() if not isinstance(v,(list,dict))})
    except Exception as e:
        row.update(success=False,reason=repr(e))
    return row

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--count',type=int,default=1000)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--stress',action='store_true')
    p.add_argument('--out',type=Path,default=Path('tests'))
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    name='stress' if args.stress else 'standard'
    t=time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        rows=[]
        for row in pool.map(trial,(config(i,args.stress) for i in range(args.count)),chunksize=5):
            rows.append(row)
            if len(rows)%100==0: print(name,len(rows),sum(x['success'] for x in rows),flush=True)
    elapsed=time.monotonic()-t
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (args.out/(name+'.csv')).open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    report={'elapsed_seconds':round(elapsed,3),'workers':args.workers,'tests':len(rows),'successes':sum(r['success'] for r in rows)}
    print(report)
    (args.out/(name+'.json')).write_text(json.dumps(report,indent=2)+'\n')
