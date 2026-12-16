"""Resume S2 only for missing formal cells after implementation label/snapshot correction."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ.setdefault(v,'1')
import json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from scripts.maneuver_time.s2_search import run_ga,run_chanet,load_policy,EXP,CFG,asdict,MODEL_SHA
GEOM=json.loads((EXP/'geometry_summary.json').read_text()); pairs=GEOM['pairs']; OUT=EXP/'raw'
missing_ga=[('G0',2,pairs[1]['G0_seed']),('G1',1,pairs[0]['G1_seed']),('G1',2,pairs[1]['G1_seed']),('G1',3,pairs[2]['G1_seed'])]
missing_ch=[('G0',2,pairs[1]['G0_seed']),('G0',3,pairs[2]['G0_seed']),('G1',1,pairs[0]['G1_seed']),('G1',2,pairs[1]['G1_seed']),('G1',3,pairs[2]['G1_seed'])]
def snap(mp,i): return str(EXP/'geometry'/f'S2_{mp}_{i}.pkl')
def main():
 t=time.time(); runs=[]
 with ProcessPoolExecutor(max_workers=3) as ex:
  futs=[ex.submit(run_ga,(snap(mp,i),str(OUT),mp,i,seed,None)) for mp,i,seed in missing_ga]
  for f in as_completed(futs):
   r=f.result(); runs.append(r); print(json.dumps(r),flush=True)
 policy=load_policy()
 for mp,i,seed in missing_ch:
  r=run_chanet(policy,(snap(mp,i),str(OUT),mp,i,seed)); runs.append(r); print(json.dumps(r),flush=True)
 (OUT/'search_resume_summary.json').write_text(json.dumps({'runs':runs,'wall_seconds':time.time()-t,'model_sha256':MODEL_SHA,'ga_config':asdict(CFG)},indent=2))
 print('TOTAL',time.time()-t)
if __name__=='__main__': main()
