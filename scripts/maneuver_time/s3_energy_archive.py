"""Replay archived 10/15/20 main actions only to recover energy and last-field geometry."""
import csv,json,pickle,time
from pathlib import Path
from coverage_env.baseline.nested_ga import action_key
from coverage_env.rl.action_space import CoverageAction
ROOT=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/nested_ga'); OUT=Path('docs/scale_extension_s3')
def replay_energy(env, actions, kind):
    env.reset(); last_fields=[]; current_sortie_visits=[]; sortie=0; last_field=None
    for i,item in enumerate(actions):
        cand=env.get_action_candidates(); mask=env.get_action_mask(cand)
        if kind=='keys':
            match=[a for a,ok in zip(cand,mask) if bool(ok) and action_key(a)==tuple(item)]
        else:
            a=CoverageAction(**item); key=(a.field_id,a.entry_boundary_id,a.exit_boundary_id); match=[x for x,ok in zip(cand,mask) if bool(ok) and action_key(x)==key]
        if not match: raise RuntimeError('replay action missing')
        before_depot=all(u.current_position==env.depot.get_position() for u in env.uavs)
        if before_depot and i>0:
            if current_sortie_visits: last_fields.append(current_sortie_visits[-1])
            current_sortie_visits=[]; sortie+=1
        _,_,done,info=env.step(match[0]); current_sortie_visits.append(match[0].field_id); last_field=match[0].field_id
        if not info.get('success',False): raise RuntimeError('replay step failed')
        if done: break
    if current_sortie_visits: last_fields.append(current_sortie_visits[-1])
    s=env.get_summary(); dp=env.depot.get_position(); cent={f.field_id:f.centroid for f in env.fields}
    import math
    return {'total_energy':s['total_energy'],'total_payload':s['total_payload'],'coverage_ratio':s['coverage_ratio'],'total_time':s['total_time'],'total_distance':s['total_distance'],'completed':s['returned_to_depot'],'return_count':len(last_fields),'last_field_centroid_mean':sum(math.dist(dp,cent[x]) for x in last_fields)/len(last_fields) if last_fields else None}
def main():
    rows=[]; t0=time.monotonic()
    for scale in (10,15,20):
        base=ROOT/f'independent{scale}'; man=json.load(open(base/'panel/manifest.json')); seeds=[int(x['seed']) for x in man['instances']]
        controls=list(csv.DictReader(open(base/'controls/rows.csv'))); cby={(int(r['instance_seed']),r['model']):r for r in controls}; acts=json.load(open(base/'controls/actions.json'))
        for seed in seeds:
            snap=base/'panel'/f'instance_{seed}.pkl'; ga=json.load(open(base/'runs'/f'instance_{seed}_ga_42.json'))
            for solver,action,kind in (('GA_final',ga['best']['actions'],'keys'),('A10_u1060',acts[f'{seed}/A10_u1060'],'objects')):
                env=pickle.loads(snap.read_bytes()); r=replay_energy(env,action,kind); r.update(scale=scale,seed=seed,solver=solver,expected_time=float(ga['best']['cost']) if solver=='GA_final' else float(cby[(seed,'A10_u1060')]['total_time']))
                rows.append(r)
            if len(rows)%30==0: print(scale,seed,len(rows),round(time.monotonic()-t0,1),flush=True)
    with open(OUT/'energy_archive.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('rows',len(rows),'wall',time.monotonic()-t0)
if __name__=='__main__': main()
