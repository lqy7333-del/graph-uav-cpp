"""S2 formal 6 GA + 6 frozen-CHANet screen; no extra smoke."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(v,'1')
import argparse,hashlib,json,pickle,time,traceback
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import torch
from coverage_env.baseline.nested_ga import NestedGA,GAConfig
from coverage_env.rl.checkpoint import evaluation_config
from coverage_env.rl.decoder.action_decoder import CoveragePolicy
from coverage_env.rl.evaluation.maneuver_eval import protocol_config,_policy_choice_factory,run_episode

ROOT=Path('/home/ps/Desktop/Graph_planning/graph-uav-episode-10fields'); EXP=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/spatial_screen_s2')
CKPT=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/episode10/formal_random_instances_s42/ckpt_update_1060.pt'); MODEL_SHA='82d67f410750cc525e1a9d23a9a542bea3bdd51ce789669cd16067818d70bc14'
CFG=GAConfig(outer_population=3,outer_generations=3,inner_population=3,inner_generations=2,max_evaluations=55,wall_seconds=3600,max_steps=500,seed=42)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load_policy():
 saved=torch.load(CKPT,map_location='cpu',weights_only=False); cfg=evaluation_config(saved,protocol_config()); p=CoveragePolicy(None,config=cfg); p.load_state_dict(saved['actor']); p.to(torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')); p.eval(); return p

def run_ga(args):
 snapshot,out,mapname,pair,seed,expected=args
 env=pickle.loads(Path(snapshot).read_bytes()); t=time.monotonic(); r=NestedGA(env,CFG).run(); wall=time.monotonic()-t
 payload={'map':mapname,'pair':pair,'seed':seed,'snapshot':snapshot,'snapshot_sha256':sha(snapshot),'config':asdict(CFG),'result':r,'wall_seconds':wall}
 target=Path(out)/f'S2_{mapname}_{pair}_GA.json'; tmp=target.with_suffix('.tmp'); tmp.write_text(json.dumps(payload,indent=2,allow_nan=False)); tmp.replace(target)
 return {'map':mapname,'pair':pair,'seed':seed,'completed':bool(r['best']),'evals':r['evaluations'],'outer':r['outer_generations_completed'],'wall':wall,'cost':r['best']['cost'] if r['best'] else None,'term':r['termination'],'target':str(target)}

def run_chanet(policy,args):
 snapshot,out,mapname,pair,seed=args; env=pickle.loads(Path(snapshot).read_bytes()); t=time.monotonic(); choice=_policy_choice_factory(policy); r=run_episode(env,choice,record=True); wall=time.monotonic()-t
 payload={'map':mapname,'pair':pair,'seed':seed,'solver':'CHANet','checkpoint':str(CKPT),'model_sha256':MODEL_SHA,'greedy':True,'result':r,'wall_seconds':wall,'snapshot':snapshot,'snapshot_sha256':sha(snapshot)}
 target=Path(out)/f'S2_{mapname}_{pair}_CHANet.json'; tmp=target.with_suffix('.tmp'); tmp.write_text(json.dumps(payload,indent=2,allow_nan=False)); tmp.replace(target)
 return {'map':mapname,'pair':pair,'seed':seed,'completed':bool(r['completed']),'cost':r['total_time'],'wall':wall,'target':str(target)}

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--output',required=True); ap.add_argument('--workers',type=int,default=3); a=ap.parse_args()
 out=Path(a.output); out.mkdir(parents=True,exist_ok=True); geom=json.loads((EXP/'geometry_summary.json').read_text()); pairs=geom['pairs']; snap={}
 for mp in ('G0','G1'):
  for i in range(1,4): snap[(mp,i)]=str(EXP/'geometry'/f'S2_{mp}_{i}.pkl')
 items=[]
 for i,p in enumerate(pairs,1):
  items.append(('G0',i,p['G0_seed'])); items.append(('G1',i,p['G1_seed']))
 t0=time.monotonic(); runs=[]; policy=load_policy()
 try:
  # Online correctness check on the first G0 pair, using the formal search budget.
  g=run_ga((snap[('G0',1)],out,'G0',1,pairs[0]['G0_seed'],None)); runs.append(g)
  if not g['completed'] or g['evals']!=55: raise RuntimeError('first G0 GA correctness check failed')
  c=run_chanet(policy,(snap[('G0',1)],out,'G0',1,pairs[0]['G0_seed'])); runs.append(c)
  if not c['completed']: raise RuntimeError('first G0 CHANet correctness check failed')
  # Remaining five GA searches in parallel; one thread each.
  rest=[('G0' if (mp,i)!=( 'G0',1) else 'G0',i,seed) for mp,i,seed in items]
  rest=[x for x in rest if not (x[0]=='G0' and x[1]==1)]
  global CFG
  with ProcessPoolExecutor(max_workers=a.workers) as ex:
   futs=[ex.submit(run_ga,(snap[(mp,i)],str(out),mp,i,seed,None)) for mp,i,seed in rest]
   for fut in as_completed(futs):
    rr=fut.result(); runs.append(rr); print(json.dumps(rr),flush=True)
  # Remaining CHANet episodes.
  for mp,i,seed in rest:
   rr=run_chanet(policy,(snap[(mp,i)],str(out),mp,i,seed)); runs.append(rr); print(json.dumps(rr),flush=True)
  (out/'search_summary.json').write_text(json.dumps({'base_commit':'17460d7dd1922321c13394b54f2ac0e32dbcfc7a','workers':a.workers,'runs':runs,'wall_seconds':time.monotonic()-t0,'model_sha256':MODEL_SHA,'ga_config':asdict(CFG)},indent=2,ensure_ascii=False))
  print('TOTAL',time.monotonic()-t0)
 except Exception as exc:
  (EXP/'search_failure.json').write_text(json.dumps({'error':repr(exc),'traceback':traceback.format_exc(),'runs':runs},indent=2)); raise
if __name__=='__main__': main()
