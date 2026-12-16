"""Independent 30-field S3 smoke: 5-eval GA and four frozen CHANet models."""
import copy,hashlib,json,pickle,time
from dataclasses import asdict
from pathlib import Path
import torch
from coverage_env.baseline.nested_ga import GAConfig,NestedGA,replay
from coverage_env.env.instance_generator import InstanceGenerator
from coverage_env.rl.decoder.action_decoder import CoveragePolicy
from coverage_env.rl.evaluation.maneuver_eval import run_episode,replay_recorded,_policy_choice_factory
from coverage_env.rl.evaluation.nested_ga_controls import initializer_choice
from coverage_env.rl.ppo.ppo import PPOAgent
from coverage_env.rl.trainer.episode import instance_fingerprint
EXP=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/nested_ga/extension_smoke'); OUT=EXP/'30_seed2550000'; FS=2550000; FIELDS=30
CK={'A10_u1060':'/home/ps/Desktop/Graph_planning/graph-uav-experiments/episode10/formal_random_instances_s42/ckpt_update_1060.pt','A10_u1200':'/home/ps/Desktop/Graph_planning/graph-uav-experiments/episode10/formal_random_instances_s42/ckpt_update_1200.pt','A30_u1060':'/home/ps/Desktop/Graph_planning/graph-uav-experiments/episode30/formal_random_instances_s42/ckpt_update_1060.pt','A30_u1200':'/home/ps/Desktop/Graph_planning/graph-uav-experiments/episode30/formal_random_instances_s42/ckpt_update_1200.pt'}
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(path,tpl):
 ck=torch.load(path,map_location='cpu',weights_only=False); cfg=copy.deepcopy(ck['resolved_config']); actor=CoveragePolicy(tpl,config=cfg).cuda(); agent=PPOAgent(actor,cfg,device='cuda'); agent.load_checkpoint(path,map_location='cuda',restore_rng=False,load_optimizers=False); agent.actor.eval(); return _policy_choice_factory(agent.actor)
def main():
 OUT.mkdir(parents=True,exist_ok=True); cfg=json.load(open('/home/ps/Desktop/Graph_planning/graph-uav-experiments/nested_ga/formal10_resolved_config.json')); cfg['environment']['num_fields']={'min':FIELDS,'max':FIELDS}; cfg['environment']['num_fields_strategy']='uniform'
 sp=OUT/f'instance_{FS}.pkl'
 if sp.exists(): env=pickle.loads(sp.read_bytes())
 else:
  env=InstanceGenerator(cfg).generate(num_fields=FIELDS,seed=FS,randomize_each_reset=False,randomize_uav=False); sp.write_bytes(pickle.dumps(env,protocol=pickle.HIGHEST_PROTOCOL))
 assert len(env.fields)==FIELDS and not any(env.fields[i].xy_polygon.intersection(env.fields[j].xy_polygon).area>1e-6 for i in range(FIELDS) for j in range(i+1,FIELDS))
 gacfg=GAConfig(outer_population=4,outer_generations=6,inner_population=8,inner_generations=2,max_evaluations=5,wall_seconds=1800,max_steps=500,seed=42)
 t=time.perf_counter(); ga=NestedGA(env,gacfg,record_refresh_actions=True).run(); gaw=time.perf_counter()-t
 assert ga['evaluations']==5 and ga['best']['completed'] and ga['refresh_records']
 replay(env,ga['best']['actions'],ga['best']['cost'],500)
 rows=[]; actions={}
 rows.append({'model':'GA_5eval','completed':ga['best']['completed'],'total_time':ga['best']['cost'],'evals':ga['evaluations'],'wall':gaw,'refresh_actions':len(ga['refresh_records'])})
 actions['GA_5eval']=ga['best']['actions']; t=time.perf_counter(); res=run_episode(copy.deepcopy(env),initializer_choice,record=True); wall=time.perf_counter()-t
 rep=replay_recorded(copy.deepcopy(env),res['actions']); assert res['completed'] and res['returned_to_depot'] and abs(rep['total_time']-res['total_time'])<1e-6
 rows.append({'model':'ga_initializer','completed':res['completed'],'total_time':res['total_time'],'wall':wall,'replay_ok':True}); actions['ga_initializer']=res['actions']
 for label,path in CK.items():
  choose=load(path,env); torch.cuda.synchronize(); t=time.perf_counter(); res=run_episode(copy.deepcopy(env),choose,record=True); torch.cuda.synchronize(); wall=time.perf_counter()-t
  rep=replay_recorded(copy.deepcopy(env),res['actions']); ok=res['completed'] and res['returned_to_depot'] and abs(rep['total_time']-res['total_time'])<1e-6
  rows.append({'model':label,'completed':res['completed'],'total_time':res['total_time'],'wall':wall,'replay_ok':ok,'visits':res['visits'],'resupplies':res['resupplies']}); actions[label]=res['actions']; print(label,res['completed'],res['total_time'],wall,ok,flush=True)
  del choose
 (OUT/'ga_result.json').write_text(json.dumps(ga,indent=2,allow_nan=False)); (OUT/'actions.json').write_text(json.dumps(actions,ensure_ascii=False)); (OUT/'rows.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False))
 summary={'instance_seed':FS,'fields':FIELDS,'snapshot_sha256':sha(sp),'fingerprint':instance_fingerprint(env),'ga_config':asdict(gacfg),'rows':rows,'config':cfg,'hardware':{'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}}
 if not all(r['completed'] for r in rows) or not all(r.get('replay_ok',True) for r in rows): raise RuntimeError('smoke completion/replay failure')
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)); print(json.dumps(rows,indent=2))
if __name__=='__main__': main()
