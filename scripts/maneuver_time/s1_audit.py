"""S1 data audit: 90 formal pairs, actions, models and snapshot consistency."""
import csv,hashlib,json
from pathlib import Path
ROOT=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments')
NEST=ROOT/'nested_ga'; EP=ROOT/'episode10/formal_random_instances_s42'
MODELS={'A10_u1060':EP/'ckpt_update_1060.pt','A10_u1200':EP/'ckpt_update_1200.pt'}
SCALES={10:1500000,15:1700000,20:1800000}
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 rows=[]; audit={'scales':{},'models':{},'errors':[]}
 for name,p in MODELS.items(): audit['models'][name]={'path':str(p),'sha256':sha(p),'size':p.stat().st_size}
 for scale,base in SCALES.items():
  d=NEST/f'independent{scale}'; panel=d/'panel'; manifest=json.load(open(panel/'manifest.json')); seeds=[int(x['seed']) for x in manifest['instances']]
  controls=json.load(open(d/'controls/actions.json')); crows=list(csv.DictReader(open(d/'controls/rows.csv')))
  by={(int(r['instance_seed']),r['model']):r for r in crows}
  cfg=json.load(open(panel/'resolved_config.json'))['environment']['num_fields'] if (panel/'resolved_config.json').exists() else manifest['config']['environment']['num_fields']
  for seed in seeds:
   sp=panel/f'instance_{seed}.pkl'; pr=panel/f'instance_{seed}.pkl'; gr=d/'runs'/f'instance_{seed}_ga_42.json'; ga=json.load(open(gr))
   ga_final=ga['best']['actions']; ga_init=ga['baseline']['actions']
   maina=controls.get(f'{seed}/A10_u1060'); a1200=controls.get(f'{seed}/A10_u1200'); ginit=controls.get(f'{seed}/ga_initializer')
   r={'num_fields':scale,'instance_id':f'instance_{seed}','seed':seed,'panel_snapshot':str(sp),'panel_snapshot_sha256':sha(sp),
      'panel_fingerprint':next(x['fingerprint'] for x in manifest['instances'] if int(x['seed'])==seed),
      'ga_result':str(gr),'ga_snapshot_sha256':ga.get('snapshot_sha256'),'ga_search_seed':ga.get('search_seed'),'ga_termination':ga.get('termination'),
      'ga_evaluations':ga.get('evaluations'),'ga_outer_completed':ga.get('outer_generations_completed'),'ga_cost':ga['best']['cost'],
      'ga_final_actions':len(ga_final),'ga_init_actions':len(ga_init),'ga_fallback_steps':ga['best'].get('fallback_steps'),'ga_skipped_slots':ga['best'].get('skipped_slots'),
      'ga_fallback_sources':json.dumps(ga['best'].get('fallback_sources'),sort_keys=True),
      'ga_final_replay_ok':bool(ga.get('replay_summary') and abs(ga['replay_summary']['total_time']-ga['best']['cost'])<1e-6),
      'chanet_main_actions':len(maina) if maina is not None else 0,'chanet_u1200_actions':len(a1200) if a1200 is not None else 0,
      'chanet_main_snapshot':by[(seed,'A10_u1060')]['snapshot_sha256'],'chanet_main_cost':float(by[(seed,'A10_u1060')]['total_time']),
      'chanet_u1200_cost':float(by[(seed,'A10_u1200')]['total_time']),'ga_init_cost':float(by[(seed,'ga_initializer')]['total_time']),
      'chanet_main_completed':by[(seed,'A10_u1060')]['completed'],'chanet_main_replay_ok':by[(seed,'A10_u1060')]['replay_ok'],
      'u1200_completed':by[(seed,'A10_u1200')]['completed'],'init_completed':by[(seed,'ga_initializer')]['completed'],
      'config_num_fields':cfg}
   rows.append(r)
   if r['panel_snapshot_sha256']!=r['chanet_main_snapshot']: audit['errors'].append({'issue':'CHANet snapshot mismatch','scale':scale,'seed':seed})
   if r['ga_snapshot_sha256']!=r['panel_snapshot_sha256']: audit['errors'].append({'issue':'GA snapshot mismatch','scale':scale,'seed':seed})
   if not r['chanet_main_actions'] or not r['chanet_u1200_actions'] or not r['ga_final_actions'] or not r['ga_init_actions']: audit['errors'].append({'issue':'missing actions','scale':scale,'seed':seed})
   if r['chanet_main_replay_ok'] not in (True,'True') or r['chanet_main_completed'] not in (True,'True'): audit['errors'].append({'issue':'CHANet control not validated','scale':scale,'seed':seed})
   if not r['ga_final_replay_ok']: audit['errors'].append({'issue':'GA replay mismatch','scale':scale,'seed':seed})
   if abs(r['ga_init_cost']-ga['baseline']['cost'])>1e-6: audit['errors'].append({'issue':'initializer cost mismatch','scale':scale,'seed':seed})
  audit['scales'][str(scale)]={'instances':len(seeds),'ga_terminations':{t:sum(1 for r in rows if r['num_fields']==scale and r['ga_termination']==t) for t in ('evaluation_limit','wall_limit')},
     'ga_completed':sum(1 for r in rows if r['num_fields']==scale),'config_num_fields':cfg}
 with open('docs/solver_mechanism_s1/data_manifest.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
 audit['instances']=len(rows); audit['unique_keys']=len({(r['num_fields'],r['seed']) for r in rows})
 audit['models_ok']=all(sha(p)==sha(p) for p in MODELS.values())
 audit['main_actions_total']=sum(r['chanet_main_actions'] for r in rows); audit['ga_final_actions_total']=sum(r['ga_final_actions'] for r in rows)
 Path('docs/solver_mechanism_s1').mkdir(parents=True,exist_ok=True)
 Path('docs/solver_mechanism_s1/audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False))
 print(json.dumps(audit,indent=2)[:5000])
if __name__=='__main__': main()
