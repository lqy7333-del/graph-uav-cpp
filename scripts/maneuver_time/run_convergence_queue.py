"""60-run convergence-stopped low-payload framework queue (capacity 25)."""
import argparse, hashlib, json, pickle, time, traceback
from dataclasses import asdict
from pathlib import Path
from coverage_env.baseline.nested_ga import NestedGA, GAConfig
from coverage_env.baseline.divide_then_plan import DivideThenPlanGA
from coverage_env.baseline.plan_then_divide import PlanThenDivideGA
from coverage_env.baseline.convergence_ga import run_convergence
BASE=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/framework/m2_payload')
METHODS={'cc':NestedGA,'divide_then_plan':DivideThenPlanGA,'plan_then_divide':PlanThenDivideGA}
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--output',required=True); a=ap.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True); ckdir=out/'checkpoints'; ckdir.mkdir(exist_ok=True)
 manifest=json.loads((BASE/'panel/manifest.json').read_text()); cfg=GAConfig(outer_population=4,outer_generations=1,inner_population=8,inner_generations=2,max_evaluations=10**12,wall_seconds=10**12,max_steps=500,seed=42)
 rows=[]
 for ent in manifest['instances']:
  seed=int(ent['seed']); snap=BASE/'panel'/f'instance_{seed}.pkl'; raw=snap.read_bytes(); sha=hashlib.sha256(raw).hexdigest()
  for method,cls in METHODS.items():
   target=out/f'instance_{seed}_c25_{method}.json'; ck=ckdir/f'instance_{seed}_c25_{method}.pkl'
   if target.exists():
    d=json.loads(target.read_text()); rows.append(d['summary']); print('skip',target.name,flush=True); continue
   env=pickle.loads(raw); u=env.uavs[0]; u.max_payload=25.; u.remaining_payload=25.
   t=time.monotonic(); error=None; result=None
   try:
    ga=cls(env,cfg); result=run_convergence(ga,method,ck)
    summary={'instance_id':f'instance_{seed}','seed':seed,'num_fields':10,'capacity':25.0,'method':method,
     'code_method':method,'snapshot_sha256':sha,'config':asdict(cfg),'evaluations':result['evaluations'],
     'transitions':result['transitions'],'outer_generations_completed':result['outer_generations_completed'],
     'outer_generations_attempted':result['outer_generations_attempted'],'best_by_generation':result['best_by_generation'],
     'convergence':result['convergence'],'termination':result['termination'],'final_best_s':result['best']['cost'],
     'best_completed':bool(result['best']['completed']),'search_seconds':result['search_seconds'],
     'replay_seconds':result['replay_seconds'],'replay_total_time':result['replay_summary']['total_time'],
     'wall_error':abs(result['replay_summary']['total_time']-result['best']['cost']),'failure':None}
    payload={'summary':summary,'result':result}; tmp=target.with_suffix('.tmp'); tmp.write_text(json.dumps(payload,indent=2,allow_nan=False)); tmp.replace(target)
   except Exception as exc:
    error=repr(exc)
    failure={'instance_id':f'instance_{seed}','seed':seed,'capacity':25.0,'method':method,'snapshot_sha256':sha,'error':error,'traceback':traceback.format_exc()}
    (out/f'failure_{seed}_{method}.json').write_text(json.dumps(failure,indent=2)); print('FAIL',method,seed,error,flush=True)
    break
   rows.append(summary)
   print(json.dumps({'seed':seed,'method':method,'generations':summary['outer_generations_completed'],'evaluations':summary['evaluations'],'search_s':round(summary['search_seconds'],1),'best':round(summary['final_best_s'],3),'conv':summary['convergence']}),flush=True)
  if error is not None: break
 (out/'run_summary.json').write_text(json.dumps({'config':asdict(cfg),'capacity':25.0,'method_order':list(METHODS),'rows':rows},indent=2,ensure_ascii=False))
 print(json.dumps({'completed_rows':len(rows),'errors':'stopped' if any(r.get('failure') for r in rows) else 'none'},indent=2))
if __name__=='__main__': main()
