"""S0 formal lightweight screen: 6 GA searches + 6 frozen-CHANet greedy episodes."""
import hashlib,json,pickle,time,traceback
from dataclasses import asdict
from pathlib import Path
import torch
from coverage_env.baseline.nested_ga import NestedGA, GAConfig
from coverage_env.rl.checkpoint import evaluation_config
from coverage_env.rl.decoder.action_decoder import CoveragePolicy
from coverage_env.rl.evaluation.maneuver_eval import protocol_config,_policy_choice_factory,run_episode

ROOT=Path('/home/ps/Desktop/Graph_planning/graph-uav-episode-10fields')
EXP=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/spatial_screen_s0')
CKPT=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/episode10/formal_random_instances_s42/ckpt_update_1060.pt')
MODEL_SHA='82d67f410750cc525e1a9d23a9a542bea3bdd51ce789669cd16067818d70bc14'
GA_CFG=GAConfig(outer_population=3,outer_generations=3,inner_population=3,inner_generations=2,max_evaluations=55,wall_seconds=240,seed=42)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load_policy():
    saved=torch.load(CKPT,map_location='cpu',weights_only=False); config=evaluation_config(saved,protocol_config())
    policy=CoveragePolicy(None,config=config); policy.load_state_dict(saved['actor'])
    device=torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu'); policy.to(device); policy.eval()
    return policy,config,device

def main():
    geom=json.loads((EXP/'geometry/geometry_summary.json').read_text()); raw=EXP/'raw'; raw.mkdir(parents=True,exist_ok=True)
    assert sha(CKPT)==MODEL_SHA, 'model SHA mismatch'
    policy,model_cfg,device=load_policy(); choice=_policy_choice_factory(policy)
    meta={'code_sha':__import__('subprocess').check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
          'model_path':str(CKPT),'model_sha256':MODEL_SHA,'ga_config':asdict(GA_CFG),'order':[],'started':time.time(),'runs':[]}
    total_start=time.monotonic(); first_result=None
    for map_id in ('S0M1','S0M2'):
        for scene in ('S1','S2','S3'):
            # GA first (map1/S1 is the required performance check); CHANet after.
            snap=EXP/'geometry'/map_id/f'{map_id}_{scene}.pkl'; env=pickle.loads(snap.read_bytes())
            ga_start=time.monotonic()
            try:
                ga_result=NestedGA(env,GA_CFG).run()
                ga_wall=time.monotonic()-ga_start
                ga_save={'scenario':f'{map_id}_{scene}','map_id':map_id,'scene':scene,'solver':'GA','config':asdict(GA_CFG),
                         'result':ga_result,'wall_seconds':ga_wall,'snapshot_sha256':sha(snap),'current_code_sha':meta['code_sha']}
                (raw/f'{map_id}_{scene}_GA.json').write_text(json.dumps(ga_save,indent=2,allow_nan=False))
                meta['order']+= [f'{map_id}_{scene}_GA']; meta['runs'].append({'map':map_id,'scene':scene,'solver':'GA','completed':bool(ga_result['best']),'evaluations':ga_result['evaluations'],'outer_rounds':ga_result['outer_generations_completed'],'search_seconds':ga_result['search_seconds'],'total_time':ga_result['best']['cost'] if ga_result['best'] else None})
                if first_result is None:
                    first_result=ga_result
                    if ga_result['outer_generations_completed']<2:
                        raise RuntimeError(f"first dense GA completed only {ga_result['outer_generations_completed']} outer rounds in {ga_wall:.1f}s; pausing formal screen")
            except Exception as exc:
                (EXP/'failure.json').write_text(json.dumps({'stage':'GA','map':map_id,'scene':scene,'error':repr(exc),'traceback':traceback.format_exc()},indent=2)); raise
            # CHANet same frozen snapshot
            ch_start=time.monotonic()
            try:
                env2=pickle.loads(snap.read_bytes())
                ch_result=run_episode(env2,choice,record=True)
                ch_wall=time.monotonic()-ch_start
                ch_save={'scenario':f'{map_id}_{scene}','map_id':map_id,'scene':scene,'solver':'CHANet','model_sha256':MODEL_SHA,
                         'checkpoint':str(CKPT),'device':str(device),'greedy':True,'result':ch_result,'wall_seconds':ch_wall,'snapshot_sha256':sha(snap)}
                (raw/f'{map_id}_{scene}_CHANet.json').write_text(json.dumps(ch_save,indent=2,allow_nan=False))
                meta['order']+= [f'{map_id}_{scene}_CHANet']; meta['runs'].append({'map':map_id,'scene':scene,'solver':'CHANet','completed':bool(ch_result['completed']),'evaluations':None,'outer_rounds':None,'wall_seconds':ch_wall,'total_time':ch_result['total_time']})
            except Exception as exc:
                (EXP/'failure.json').write_text(json.dumps({'stage':'CHANet','map':map_id,'scene':scene,'error':repr(exc),'traceback':traceback.format_exc()},indent=2)); raise
            print(json.dumps(meta['runs'][-2:],ensure_ascii=False),flush=True)
    meta['finished']=time.time(); meta['wall_seconds']=time.monotonic()-total_start
    (raw/'search_summary.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False))
    print('TOTAL',meta['wall_seconds'])
if __name__=='__main__': main()
