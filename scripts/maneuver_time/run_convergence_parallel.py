"""Parallel independent convergence runs; preserves checkpoints and exact per-run semantics."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(v,'1')
import argparse, hashlib, json, pickle, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from coverage_env.baseline.nested_ga import NestedGA, GAConfig
from coverage_env.baseline.divide_then_plan import DivideThenPlanGA
from coverage_env.baseline.plan_then_divide import PlanThenDivideGA
from coverage_env.baseline.convergence_ga import run_convergence
BASE=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/framework/m2_payload')
METHODS={'cc':NestedGA,'divide_then_plan':DivideThenPlanGA,'plan_then_divide':PlanThenDivideGA}

def run_one(args):
    seed,method,raw,sha,out,cfg=args
    from pathlib import Path
    out=Path(out); env=pickle.loads(raw); u=env.uavs[0]; u.max_payload=25.; u.remaining_payload=25.
    ck=out/'checkpoints'/f'instance_{seed}_c25_{method}.pkl'
    cls={'cc':NestedGA,'divide_then_plan':DivideThenPlanGA,'plan_then_divide':PlanThenDivideGA}[method]
    ga=cls(env,cfg); result=run_convergence(ga,method,ck)
    summary={'instance_id':f'instance_{seed}','seed':seed,'num_fields':10,'capacity':25.0,'method':method,
      'code_method':method,'snapshot_sha256':sha,'config':asdict(cfg),'evaluations':result['evaluations'],
      'transitions':result['transitions'],'outer_generations_completed':result['outer_generations_completed'],
      'outer_generations_attempted':result['outer_generations_attempted'],'best_by_generation':result['best_by_generation'],
      'convergence':result['convergence'],'termination':result['termination'],'final_best_s':result['best']['cost'],
      'best_completed':bool(result['best']['completed']),'search_seconds':result['search_seconds'],
      'replay_seconds':result['replay_seconds'],'replay_total_time':result['replay_summary']['total_time'],
      'wall_error':abs(result['replay_summary']['total_time']-result['best']['cost']),'failure':None}
    target=out/f'instance_{seed}_c25_{method}.json'; tmp=target.with_suffix('.tmp')
    tmp.write_text(json.dumps({'summary':summary,'result':result},indent=2,allow_nan=False)); tmp.replace(target)
    return summary

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',required=True); ap.add_argument('--workers',type=int,default=12); a=ap.parse_args()
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True); (out/'checkpoints').mkdir(exist_ok=True)
    manifest=json.loads((BASE/'panel/manifest.json').read_text())
    cfg=GAConfig(outer_population=4,outer_generations=1,inner_population=8,inner_generations=2,max_evaluations=10**12,wall_seconds=10**12,max_steps=500,seed=42)
    tasks=[]
    for ent in manifest['instances']:
        seed=int(ent['seed']); raw=(BASE/'panel'/f'instance_{seed}.pkl').read_bytes(); sha=hashlib.sha256(raw).hexdigest()
        for method in METHODS:
            target=out/f'instance_{seed}_c25_{method}.json'
            if target.exists(): continue
            tasks.append((seed,method,raw,sha,str(out),cfg))
    print('pending',len(tasks),'workers',a.workers,flush=True)
    rows=[]; failures=[]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs={ex.submit(run_one,t):(t[0],t[1]) for t in tasks}
        for fut in as_completed(futs):
            seed,method=futs[fut]
            try:
                summary=fut.result()
                rows.append(summary)
                print(json.dumps({'seed':seed,'method':method,'gen':summary['outer_generations_completed'],'eval':summary['evaluations'],'search_s':round(summary['search_seconds'],1),'best':round(summary['final_best_s'],3),'conv':bool(summary['convergence'])}),flush=True)
            except Exception as exc:
                failure={'instance_id':f'instance_{seed}','seed':seed,'capacity':25.0,'method':method,'error':repr(exc),'traceback':traceback.format_exc()}
                (out/f'failure_{seed}_{method}.json').write_text(json.dumps(failure,indent=2)); failures.append(failure); print('FAIL',seed,method,repr(exc),flush=True)
    (out/'run_summary.json').write_text(json.dumps({'config':asdict(cfg),'capacity':25.0,'method_order':list(METHODS),'rows':rows,'failures':failures},indent=2,ensure_ascii=False))
    print(json.dumps({'completed':len(rows),'failures':len(failures)},indent=2))
if __name__=='__main__': main()
