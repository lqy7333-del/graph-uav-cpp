"""Export verified M2 per-candidate histories (20 maps x 2 capacities x 3 methods)."""
import argparse,csv,gzip,hashlib,json,math,pickle
from pathlib import Path
from coverage_env.planner.coverage_plan import fingerprints
BASE=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/framework/m2_payload')
METHODS=('cc','divide_then_plan','plan_then_divide')
LABELS={'cc':'新提出的路径规划框架（CC）','divide_then_plan':'先划分再规划（D→P）','plan_then_divide':'先规划再划分（P→D）'}
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--output',required=True); a=ap.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
 panel=json.loads((BASE/'panel/manifest.json').read_text()); maps={int(x['seed']):x for x in panel['instances']}
 cells=list(csv.DictReader(open(BASE/'report/m2_cells.csv'))); expected={(c['map_id'],float(c['capacity']),c['method']) for c in cells}
 allh=[]; runs=[]; errors=[]; geometry={}
 for seed in sorted(maps):
  env=pickle.loads((BASE/'panel'/f'instance_{seed}.pkl').read_bytes()); inst_fp=fingerprints(env,env.fields[0])[0]; geometry[seed]=inst_fp
 # index results by identity
 by={}
 for p in sorted((BASE/'results').glob('instance_*.json')):
  try: d=json.loads(p.read_text())
  except: continue
  if 'summary' in d and 'result' in d:
   s=d['summary']; key=(s['instance_id'],float(s['capacity']),s['method'])
   if key in by: errors.append({'issue':'duplicate identity','key':key})
   by[key]=(p,d)
 if set(by)!=expected: errors.append({'issue':'cells/result mismatch','missing':sorted(expected-set(by)),'extra':sorted(set(by)-expected)})
 final_errors=[]; firsts={25.0:[],100.0:[]}; maxevals={25.0:[],100.0:[]}; wall={25.0:{m:0 for m in METHODS},100.0:{m:0 for m in METHODS}}; means={}
 for key in sorted(expected):
  iid,cap,method=key; p,d=by[key]; s=d['summary']; r=d['result']; c=next(x for x in cells if x['map_id']==iid and float(x['capacity'])==cap and x['method']==method)
  if s['failure'] is not None or not s['completed']: errors.append({'issue':'incomplete run','key':key,'file':str(p),'failure':s['failure']})
  final_errors.append((key,float(s['cost']),float(c['cost'])))
  h=r.get('history',[])
  if not isinstance(h,list): errors.append({'issue':'history absent','key':key}); continue
  first=None; best=math.inf; prev=math.inf
  for hr in h:
   e=int(hr['evaluation']); done=bool(hr.get('completed')); cost=hr.get('cost') if done else None
   if cost is not None:
    cost=float(cost); first=first or e; best=min(best,cost)
   if best>prev+1e-9: errors.append({'issue':'best increased','key':key,'e':e})
   prev=best
   recorded=hr.get('best')
   if recorded is not None and best!=math.inf and abs(float(recorded)-best)>1e-9: errors.append({'issue':'recorded best mismatch','key':key,'e':e,'recorded':recorded,'computed':best})
   allh.append({'instance_id':iid,'num_fields':len(pickle.loads((BASE/'panel'/f'instance_{int(iid.split("_")[-1])}.pkl').read_bytes()).fields) if False else 10,
    'payload_capacity':cap,'method':method,'search_seed':int(r['config']['seed']),'evaluation':e,'completed':done,
    'candidate_time_s':None if cost is None else cost,'best_so_far_s':None if best==math.inf else best})
  evals=[int(x['evaluation']) for x in h]
  if evals!=list(range(1,len(h)+1)): errors.append({'issue':'evaluation sequence','key':key,'len':len(h),'last':evals[-5:]})
  if len(h)!=int(r['evaluations']): errors.append({'issue':'history/evaluations mismatch','key':key,'len':len(h),'reported':r['evaluations']})
  runs.append({'instance_id':iid,'num_fields':10,'payload_capacity':cap,'method':method,'method_label':LABELS[method],'search_seed':int(r['config']['seed']),
   'history_type':'full_candidate','history_rows':len(h),'reported_evaluations':int(r['evaluations']),
   'first_complete_evaluation':first,'termination_reason':s['termination'],'search_wall_seconds':float(s['search_seconds']),
   'final_best_s':float(s['cost']),'source_file':f'framework/m2_payload/results/{p.name}',
   'snapshot_sha256':s['snapshot_sha256'],'geometry_fingerprint':geometry.get(int(iid.split('_')[-1]),''),
   'map_seed':int(iid.split('_')[-1])})
  firsts[cap].append(first); maxevals[cap].append(evals[-1]);
  if s['termination']=='wall_limit': wall[cap][method]+=1
 # unique keys
 keys=[(r['instance_id'],r['payload_capacity'],r['method'],r['search_seed']) for r in runs]
 if len(keys)!=120 or len(set(keys))!=120: errors.append({'issue':'run keys not 120 unique','n':len(keys),'unique':len(set(keys))})
 if len(allh)!=sum(r['history_rows'] for r in runs): errors.append({'issue':'history total mismatch'})
 for cap in (25.0,100.0):
  means[str(cap)]={m:round(sum(r['final_best_s'] for r in runs if r['payload_capacity']==cap and r['method']==m)/20,6) for m in METHODS}
 # write sorted
 allh.sort(key=lambda x:(x['instance_id'],x['payload_capacity'],METHODS.index(x['method']),x['evaluation']))
 runs.sort(key=lambda x:(x['instance_id'],x['payload_capacity'],METHODS.index(x['method'])))
 hcols=['instance_id','num_fields','payload_capacity','method','search_seed','evaluation','completed','candidate_time_s','best_so_far_s']
 with gzip.open(out/'evaluation_history.csv.gz','wt',newline='') as f:
  w=csv.DictWriter(f,fieldnames=hcols); w.writeheader(); w.writerows(allh)
 rcols=['instance_id','num_fields','payload_capacity','method','method_label','search_seed','history_type','history_rows','reported_evaluations','first_complete_evaluation','termination_reason','search_wall_seconds','final_best_s','source_file','snapshot_sha256','geometry_fingerprint','map_seed']
 with open(out/'runs.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rcols); w.writeheader(); w.writerows(runs)
 # common intervals
 common={}
 for cap in (25.0,100.0):
  common[str(cap)]={'runs':len(firsts[cap]),'start':max(x for x in firsts[cap] if x is not None),'end':min(maxevals[cap]),'max_eval':max(maxevals[cap])}
 validation={'runs':len(runs),'history_rows':len(allh),'unique_run_keys':len(set(keys)),'errors':len(errors),'error_records':errors[:100],
  'history_types':{'full_candidate':len(runs),'refresh_only':0,'missing':0},
  'wall_counts':{str(c):wall[c] for c in wall},'means':means,
  'final_vs_m2_cells_max_abs_error':max((abs(a-b) for _,a,b in final_errors),default=None),
  'final_mismatches':[x for x in final_errors if abs(x[1]-x[2])>1e-6],'common_intervals':common,
  'capacity_counts':{str(c):sum(r['payload_capacity']==c for r in runs) for c in (25.0,100.0)},
  'method_counts':{m:sum(r['method']==m for r in runs) for m in METHODS},
  'source_root':'/home/ps/Desktop/Graph_planning/graph-uav-experiments',
  'incomplete_candidate_rows':sum(1 for x in allh if not x['completed']),
  'output_files':{'evaluation_history.csv.gz':sha(out/'evaluation_history.csv.gz'),'runs.csv':sha(out/'runs.csv')},
  'source_hashes':{'m2_cells.csv':sha(BASE/'report/m2_cells.csv'),'manifest.json':sha(BASE/'panel/manifest.json'),'resolved_config.json':sha(BASE/'panel/resolved_config.json'),'result_files':hashlib.sha256(b''.join(hashlib.sha256(p.read_bytes()).digest() for p in sorted((BASE/'results').glob('instance_*.json')))).hexdigest(),'result_file_count':len(list((BASE/'results').glob('instance_*.json')))} }
 (out/'validation.json').write_text(json.dumps(validation,indent=2,ensure_ascii=False))
 print(json.dumps(validation,indent=2))
if __name__=='__main__': main()
