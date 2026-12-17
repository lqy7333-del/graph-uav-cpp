"""S3 30-field full replay/classification with archived replayable coordinates."""
import csv,gzip,hashlib,json,math,pickle,time
from pathlib import Path
import numpy as np
from scripts.maneuver_time.s1_trace import collect
EXP=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/nested_ga/independent30'); TR=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/nested_ga/scale_extension_s3/traces')
OUT=Path('docs/scale_extension_s3'); OUT.mkdir(exist_ok=True)
SOLVERS=('GA_final','GA_initializer','A10_u1060','A10_u1200','A30_u1060','A30_u1200')

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def jdefault(o):
    if isinstance(o,np.generic): return o.item()
    if isinstance(o,np.ndarray): return o.tolist()
    return str(o)
def centroid_metrics(env,r):
    dp=env.depot.get_position(); cent={f.field_id:f.centroid for f in env.fields}; first=[]; last=[]
    for sid in sorted({v['sortie_id'] for v in r['visits_list']}):
        vs=[v for v in r['visits_list'] if v['sortie_id']==sid]; first.append(math.dist(dp,cent[vs[0]['field_id']])); last.append(math.dist(dp,cent[vs[-1]['field_id']]))
    return {'first_field_depot_centroid_mean':float(np.mean(first)),'last_field_depot_centroid_mean':float(np.mean(last)),'last_field_depot_centroid_min':float(np.min(last)),'last_field_depot_centroid_max':float(np.max(last))}

def main():
    man=json.load(open(EXP/'panel/manifest.json')); entries=man['instances']; cinfo={r['model']:r for r in csv.DictReader(open(EXP/'controls/rows.csv')) if False}
    controls=list(csv.DictReader(open(EXP/'controls/rows.csv'))); cby={(int(r['instance_seed']),r['model']):r for r in controls}; actions=json.load(open(EXP/'controls/actions.json'))
    rows=[]; visits_all=[]; manifest=[]; errors=[]; t0=time.monotonic()
    for e in entries:
        seed=int(e['seed']); snap=EXP/'panel'/f'instance_{seed}.pkl'; env0=pickle.loads(snap.read_bytes()); ga=json.load(open(EXP/'runs'/f'instance_{seed}_ga_42.json'))
        jobs=[('GA_final',ga['best']['actions'],'keys',float(ga['best']['cost'])),('GA_initializer',actions[f'{seed}/ga_initializer'],'objects',float(cby[(seed,'ga_initializer')]['total_time']))]
        for label in ('A10_u1060','A10_u1200','A30_u1060','A30_u1200'):
            jobs.append((label,actions[f'{seed}/{label}'],'objects',float(cby[(seed,label)]['total_time'])))
        for solver,acts,kind,expected in jobs:
            env=pickle.loads(snap.read_bytes()); meta={'instance_id':f'instance_{seed}','num_fields':30,'checkpoint':'GA' if solver.startswith('GA') else solver}
            try: r=collect(env,acts,solver,kind,expected,meta,capture_records=True)
            except Exception as exc:
                errors.append({'seed':seed,'solver':solver,'error':repr(exc)}); print('ERROR',seed,solver,repr(exc),flush=True); continue
            r['instance_seed']=seed; r['snapshot_sha256']=sha(snap); r['fingerprint']=e['fingerprint']
            r.update(centroid_metrics(env,r))
            if solver=='GA_final':
                r['ga_fallback_steps']=ga['best'].get('fallback_steps',0); r['ga_fallback_sources']=ga['best'].get('fallback_sources',{})
                r['ga_fallback_ratio']=float(r['ga_fallback_steps'])/max(1,r['visits']); r['ga_evaluations']=ga['evaluations']; r['ga_termination']=ga['termination']; r['ga_search_seconds']=ga['search_seconds']; r['ga_outer_rounds']=ga['outer_generations_completed']; r['ga_config']=ga['config']
            elif solver=='GA_initializer':
                r['ga_fallback_steps']=ga['baseline'].get('fallback_steps',0); r['ga_fallback_sources']=ga['baseline'].get('fallback_sources',{}); r['ga_fallback_ratio']=float(r['ga_fallback_steps'])/max(1,r['visits'])
            else:
                r['control_wall_seconds']=float(cby[(seed,solver)]['eval_wall_seconds']); r['control_replay_ok']=bool(cby[(seed,solver)]['replay_ok']); r['control_device']=cby[(seed,solver)]['device']
            # Keep heavy coordinate records out of the summary JSON.
            records=r.pop('execution_records'); traj=r.pop('uav_trajectory')
            tdir=TR/solver; tdir.mkdir(parents=True,exist_ok=True)
            with gzip.open(tdir/f'instance_{seed}.json.gz','wt') as f: json.dump({'instance_seed':seed,'solver':solver,'snapshot_sha256':r['snapshot_sha256'],'actions':acts,'execution_records':records,'uav_trajectory':traj},f,default=jdefault,ensure_ascii=False)
            manifest.append({'instance_seed':seed,'solver':solver,'trace_file':str(tdir/f'instance_{seed}.json.gz'),'snapshot_sha256':r['snapshot_sha256'],'records':len(records)})
            rows.append(r); visits_all+=r.get('visits_list',[])
            if len(rows)%20==0: print('done',len(rows),seed,solver,'wall',round(time.monotonic()-t0,1),flush=True)
    with gzip.open(OUT/'trace_results.json.gz','wt') as f: json.dump(rows,f,default=jdefault,ensure_ascii=False)
    cols=['instance_seed','num_fields','solver','sortie_id','step_id','field_id','entry_boundary_id','exit_boundary_id','same_boundary','same_coordinate','free_choice','forced_category','pre_transfer_type','pre_transfer_distance','entry_connector_distance','scan_transit_distance','exit_connector_distance','return_distance','spray_distance','new_coverage_m2','triggered_resupply','terminal_return','current_x','current_y','remaining_payload','remaining_energy','entry_exit_euclidean_m']
    with gzip.open(OUT/'visit_records.csv.gz','wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols); w.writeheader()
        for v in visits_all: w.writerow({k:v.get(k) for k in cols})
    vals=[]
    for r in rows:
        vals.append({'closed':r['completed'] and r['num_fields']==30,'total_time_error':r['total_time_error'],'A':r['distance_A']['closure_error'],'B':r['distance_B']['closure_error'],'tA':r['time_A']['closure_total'],'tB':r['time_B']['closure_total'],'AB':r['A_B_extra_difference'],
                     'split_error':abs((r['distance_B']['last_spray_to_exit']+r['distance_B']['exit_to_depot'])-r['distance_B']['spray_to_depot'])})
    val={'traces':len(rows),'expected':180,'completed':sum(v['closed'] for v in vals),'errors':len(errors),'max_total_time_error':max(abs(v['total_time_error']) for v in vals),'max_A_closure':max(abs(v['A']) for v in vals),'max_B_closure':max(abs(v['B']) for v in vals),'max_A_B':max(abs(v['AB']) for v in vals),'max_split_error':max(v['split_error'] for v in vals),'wall_seconds':time.monotonic()-t0,'regenerated':0}
    (OUT/'replay_validation.json').write_text(json.dumps({'validation':val,'errors':errors},indent=2)); (OUT/'trace_manifest.csv').write_text('') if False else None
    with open(OUT/'trace_manifest.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(manifest[0])); w.writeheader(); w.writerows(manifest)
    print(json.dumps(val,indent=2))
if __name__=='__main__': main()
