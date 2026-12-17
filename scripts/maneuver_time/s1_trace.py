"""S1 deterministic replay and full visit/cost classification for 10/15/20 formal data."""
import argparse,csv,gzip,hashlib,json,math,pickle,time
from pathlib import Path
from shapely.geometry import LineString,Point
from coverage_env.baseline.nested_ga import action_key
from coverage_env.rl.action_space import CoverageAction

ROOT=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments')
NEST=ROOT/'nested_ga'; SPEED=8.0
SCALES={10:(1500000,1500030),15:(1700000,1700030),20:(1800000,1800030)}
MAIN='A10_u1060'; AUX='A10_u1200'
SOLVERS=('GA_final','GA_initializer','CHANet_u1060','CHANet_u1200')

def path_len(path):
    if not path: return 0.0
    return float(sum(math.dist(tuple(path[i]),tuple(path[i+1])) for i in range(len(path)-1)))

def split_prefix(path, point):
    if path is None: raise ValueError('missing entry path')
    if not path: return [],[],0.0
    line=LineString(path); s=line.project(Point(point)); total=line.length
    if s<=1e-9: return [path[0]],[],0.0
    if s>=total-1e-9: return list(path),[],float(total)
    acc=0.0
    for i in range(len(path)-1):
        a=tuple(path[i]); b=tuple(path[i+1]); seg=math.dist(a,b)
        if acc+seg>=s-1e-9:
            f=(s-acc)/seg if seg>0 else 0.0
            cut=(a[0]+f*(b[0]-a[0]),a[1]+f*(b[1]-a[1]))
            return [tuple(x) for x in path[:i+1]]+[cut],[cut]+[tuple(x) for x in path[i+1:]],float(s)
        acc+=seg
    return list(path),[],float(total)

def collect(env, actions, solver, kind, expected, meta, *, capture_records=False):
    env.reset(); visits=[]; at_depot=True; sortie_id=0; prev_field=None; prev_sortie=None; seen=set()
    for step,item in enumerate(actions):
        field_before_uav=env.uavs[0]
        if kind=='keys':
            cand=env.get_action_candidates(); mask=env.get_action_mask(cand)
            matches=[a for a,ok in zip(cand,mask) if bool(ok) and action_key(a)==tuple(item)]
            if not matches: raise ValueError(f'{meta["instance_id"]}/{solver} invalid key step {step}')
            action=matches[0]
        else:
            action=CoverageAction(**item); key=(action.field_id,action.entry_boundary_id,action.exit_boundary_id)
            cand=env.get_action_candidates(); mask=env.get_action_mask(cand)
            matches=[a for a,ok in zip(cand,mask) if bool(ok) and action_key(a)==key]
            if not matches: raise ValueError(f'{meta["instance_id"]}/{solver} invalid dict step {step}: {key}')
            action=matches[0]
        field_target=action.field_id; entry_sel=action.entry_boundary_id; exit_sel=action.exit_boundary_id
        feasible=[a for a,ok in zip(cand,mask) if bool(ok) and a.field_id==field_target and a.entry_boundary_id==entry_sel]
        exits=sorted({a.exit_boundary_id for a in feasible})
        if exit_sel not in exits: raise ValueError(f'{meta["instance_id"]}/{solver} selected exit absent step {step}')
        same_avail=entry_sel in exits; diff_avail=any(e!=entry_sel for e in exits)
        both=same_avail and diff_avail
        forced='both' if both else ('same_only' if same_avail else ('different_only' if diff_avail else 'none'))
        if not exits: raise ValueError(f'{meta["instance_id"]}/{solver} no exits step {step}')
        if at_depot:
            if step>0: sortie_id+=1
            sortie_start=True; at_depot=False
        else: sortie_start=False
        before_pos=env.uavs[0].current_position; before_payload=float(env.uavs[0].remaining_payload); before_energy=float(env.uavs[0].remaining_energy)
        total_before=env.get_summary()['covered_area']; field=env.get_field(field_target); before_field=field.calculate_coverage_area()
        state,reward,done,info=env.step(action)
        if not info.get('success',False): raise ValueError(f'{meta["instance_id"]}/{solver} failed step {step}: {info.get("termination_reason")}')
        rec=env.execution_records[-1]
        for key in ('entry_transit_path','exit_transit_path','coverage_strokes','scan_transit_paths','entry_boundary_point','exit_boundary_point','coverage_distance','total_path'):
            if key not in rec: raise ValueError(f'missing path field {key}')
        entry_path=rec['entry_transit_path']; pre_path,post_path,pre_len=split_prefix(entry_path,rec['entry_boundary_point'])
        entry_total=path_len(entry_path); entry_conn=entry_total-pre_len
        exit_conn=path_len(rec['exit_transit_path']); scan=sum(path_len(p) for p in rec['scan_transit_paths'])
        spray=float(rec['coverage_distance']); ret=float(info.get('resupply_or_return_distance',0.0))
        if rec['entry_boundary_id']!=entry_sel or rec['exit_boundary_id']!=exit_sel: raise ValueError('executed boundary differs from selected')
        pre_type='departure' if sortie_start else ('same_field' if prev_field==field_target else 'inter_field')
        same_boundary=entry_sel==exit_sel
        same_point=math.dist(rec['entry_boundary_point'],rec['exit_boundary_point'])<=1e-9
        new_cov=float(env.get_field(field_target).calculate_coverage_area()-before_field); new_total=float(env.get_summary()['covered_area']-total_before)
        remaining_uncovered=max(0.0,float(sum(f.area-f.calculate_coverage_area() for f in env.fields)))
        first=field_target not in seen; repeat=not first; consecutive=(not sortie_start and prev_field==field_target)
        seen.add(field_target)
        # return path as suffix of info path after executed record total path (must be explicit if return>0)
        ret_path=[]
        if ret>0:
            infopath=info.get('path',[]) or []; base=rec['total_path']
            if infopath and len(infopath)>=len(base): ret_path=[tuple(x) for x in infopath[len(base)-1:]]
            elif infopath: ret_path=[tuple(x) for x in infopath]
            if path_len(ret_path)<=0: raise ValueError('return distance positive but return path missing/zero')
            if abs(path_len(ret_path)-ret)>1e-5: raise ValueError(f'return path length mismatch {path_len(ret_path)} vs {ret}')
        refill=bool(float(info.get('resupply_distance',0.0))>0); terminal=bool(float(info.get('final_return_distance',0.0))>0)
        manual=float(info.get('time_maneuver_extra',0.0)); service=float(info.get('time_service',0.0))
        visit={'instance_id':meta['instance_id'],'num_fields':meta['num_fields'],'solver':solver,'checkpoint':meta.get('checkpoint',''),
          'sortie_id':sortie_id,'step_id':step,'field_id':field_target,'entry_boundary_id':entry_sel,'exit_boundary_id':exit_sel,
          'entry_boundary_point':list(rec['entry_boundary_point']),'exit_boundary_point':list(rec['exit_boundary_point']),
          'same_boundary':same_boundary,'same_coordinate':same_point,'entry_exit_euclidean_m':float(math.dist(rec['entry_boundary_point'],rec['exit_boundary_point'])),
          'current_x':float(before_pos[0]) if before_pos else None,'current_y':float(before_pos[1]) if before_pos else None,
          'remaining_payload':before_payload,'remaining_energy':before_energy,'new_coverage_m2':new_cov,'new_total_coverage_m2':new_total,
          'remaining_uncovered_m2':remaining_uncovered,'first_visit':first,'repeat_visit':repeat,'consecutive_same_field':consecutive,
          'triggered_resupply':refill,'terminal_return':terminal,'forced_category':forced,'same_exit_available':same_avail,'diff_exit_available':diff_avail,
          'free_choice':both,'exit_options':len(exits),'exit_option_ids':'|'.join(exits),'chosen_same':same_boundary,
          'action_entry_id':action.entry_boundary_id,'action_exit_id':action.exit_boundary_id,'candidate_count':len(cand),'feasible_count':int(sum(bool(x) for x in mask)),
          'pre_transfer_type':pre_type,'pre_transfer_distance':pre_len,'entry_connector_distance':entry_conn,'scan_transit_distance':scan,'exit_connector_distance':exit_conn,
          'return_distance':ret,'spray_distance':spray,'maneuver_time':manual,'service_time':service,'action_total_time':float(info.get('time_total',0.0)),
          'record_total_distance':float(rec['distance']),'record_total_path_distance':path_len(rec['total_path'])}
        visits.append(visit)
        prev_field=field_target; prev_sortie=sortie_id
        if refill: at_depot=True
        if terminal or done: at_depot=True
        if done: break
    if len(visits)!=len(actions): raise ValueError(f'{meta["instance_id"]}/{solver} action replay stopped early {len(visits)}/{len(actions)}')
    summary=env.get_summary(); total_time=float(summary['total_time']); total_dist=float(summary['total_distance'])
    # Ledger A
    dep=sum(v['pre_transfer_distance'] for v in visits if v['pre_transfer_type']=='departure')
    inter=sum(v['pre_transfer_distance'] for v in visits if v['pre_transfer_type']=='inter_field')
    same=sum(v['pre_transfer_distance'] for v in visits if v['pre_transfer_type']=='same_field')
    entry=sum(v['entry_connector_distance'] for v in visits); scan=sum(v['scan_transit_distance'] for v in visits)
    exitc=sum(v['exit_connector_distance'] for v in visits); ret=sum(v['return_distance'] for v in visits)
    spray=sum(v['spray_distance'] for v in visits); man=sum(v['maneuver_time'] for v in visits); svc=sum(v['service_time'] for v in visits)
    otherA=dep+inter+same+entry+scan+exitc+ret
    A_dist=otherA+spray; A_time=A_dist/SPEED+man+svc; T_extra=total_time-spray/SPEED
    # Ledger B: complete paths between consecutive spray tasks within each sortie.
    sorties={}
    for i,v in enumerate(visits): sorties.setdefault(v['sortie_id'],[]).append(i)
    base=between=samecomp=scandB=to_depot=last_exit=last_return=0.0
    last_visits=[]
    for sid,idxs in sorties.items():
        first=idxs[0]; last=idxs[-1]
        if visits[first]['pre_transfer_type']!='departure': raise ValueError(f'sortie {sid} first not departure')
        if visits[last]['return_distance']<=0: raise ValueError(f'sortie {sid} last no return')
        base+=visits[first]['pre_transfer_distance']+visits[first]['entry_connector_distance']
        last_exit+=visits[last]['exit_connector_distance']
        last_return+=visits[last]['return_distance']
        last_visits.append(last)
        to_depot+=visits[last]['exit_connector_distance']+visits[last]['return_distance']
        for a,b in zip(idxs[:-1],idxs[1:]):
            if visits[b]['pre_transfer_type']=='same_field':
                samecomp+=visits[a]['exit_connector_distance']+visits[b]['pre_transfer_distance']+visits[b]['entry_connector_distance']
            elif visits[b]['pre_transfer_type']=='inter_field':
                between+=visits[a]['exit_connector_distance']+visits[b]['pre_transfer_distance']+visits[b]['entry_connector_distance']
            else: raise ValueError(f'sortie {sid} invalid continuation type')
        for i in idxs: scandB+=visits[i]['scan_transit_distance']
    B_dist=base+between+samecomp+scandB+to_depot+spray; B_time=B_dist/SPEED+man+svc
    zero_visits=sum(v['spray_distance']<=1e-9 for v in visits)
    result={'instance_id':meta['instance_id'],'num_fields':meta['num_fields'],'solver':solver,'checkpoint':meta.get('checkpoint',''),
      'completed':bool(done and summary['returned_to_depot']),'termination_reason':str(info.get('termination_reason')),
      'total_time':total_time,'expected_total_time':expected,'total_time_error':total_time-expected,
      'total_distance':total_dist,'spray_distance':spray,'visits':len(visits),'sorties':len(sorties),'mid_resupplies':sum(v['triggered_resupply'] for v in visits),
      'terminal_returns':sum(v['terminal_return'] for v in visits),'zero_spray_visits':zero_visits,
      'distance_A':{'departure':dep,'inter_field':inter,'same_field':same,'entry_connector':entry,'scan_transit':scan,'exit_connector':exitc,'return':ret,'spray':spray,'sum':A_dist,'total':total_dist,'closure_error':A_dist-total_dist},
      'time_A':{'extra':T_extra,'sum_extra':A_time,'total_time':total_time,'maneuver':man,'service':svc,'closure_total':A_time-total_time,'closure_extra':A_time-T_extra},
      'distance_B':{'depot_to_spray':base,'between_fields_complete':between,'same_field_complete':samecomp,'scan_transit':scandB,'last_spray_to_exit':last_exit,'exit_to_depot':last_return,'spray_to_depot':to_depot,'spray':spray,'sum':B_dist,'total':total_dist,'closure_error':B_dist-total_dist},
      'time_B':{'extra':T_extra,'sum_extra':B_time,'total_time':total_time,'maneuver':man,'service':svc,'closure_total':B_time-total_time,'closure_extra':B_time-T_extra,
                'last_spray_to_exit_time':last_exit/SPEED,'exit_to_depot_time':last_return/SPEED},
      'A_B_extra_difference':A_time-B_time,'summary':{k:summary[k] for k in ('total_time','total_distance','time_work_base','time_nonwork_base','time_maneuver_extra','time_service','total_energy','total_payload','time_resupply_or_return','resupply_count','execution_count','returned_to_depot','coverage_ratio','time_closure_error')}}
    if capture_records:
      result['execution_records']=list(env.execution_records)
      result['uav_trajectory']=summary.get('uav_trajectory',{})
      result['final_summary']={k:v for k,v in summary.items() if k not in ('uav_trajectory','completed_fields')}
    # boundary metrics
    free=[v for v in visits if v['free_choice']]
    result.update({'same_all':sum(v['same_boundary'] for v in visits),'diff_all':sum(not v['same_boundary'] for v in visits),
      'same_ratio_all':sum(v['same_boundary'] for v in visits)/len(visits) if visits else None,
      'free_visits':len(free),'same_free':sum(v['same_boundary'] for v in free),'same_ratio_free':(sum(v['same_boundary'] for v in free)/len(free) if free else None),
      'same_point_ratio_all':sum(v['same_coordinate'] for v in visits)/len(visits) if visits else None,
      'forced_same_only':sum(v['forced_category']=='same_only' for v in visits),'forced_diff_only':sum(v['forced_category']=='different_only' for v in visits),'free_both':sum(v['forced_category']=='both' for v in visits),
      'repeat_visits':sum(v['repeat_visit'] for v in visits),'consecutive_visits':sum(v['consecutive_same_field'] for v in visits),
      'mean_entry_exit_m':sum(v['entry_exit_euclidean_m'] for v in visits)/len(visits) if visits else None,
      'avg_coverage_per_visit':sum(v['new_coverage_m2'] for v in visits)/len(visits) if visits else None,
      'fields_per_sortie':len(visits)/len(sorties) if sorties else None,
      'entry_connector_time':entry/SPEED,'scan_transit_time':scan/SPEED,'exit_connector_time':exitc/SPEED,'pre_transfer_time':(dep+inter+same)/SPEED,
      'return_time':ret/SPEED,'complete_between_time':between/SPEED,'same_complete_time':samecomp/SPEED,'depot_to_spray_time':base/SPEED,'spray_to_depot_time':to_depot/SPEED,
      'return_same_boundary_ratio':sum(visits[i]['same_boundary'] for i in last_visits)/len(last_visits) if last_visits else None,
      'return_same_coordinate_ratio':sum(visits[i]['same_coordinate'] for i in last_visits)/len(last_visits) if last_visits else None,
      'last_spray_to_exit_distance':last_exit,'exit_to_depot_distance':last_return,'last_spray_to_exit_time':last_exit/SPEED,'exit_to_depot_time':last_return/SPEED,
      'inter_field_visits':sum(v['pre_transfer_type']=='inter_field' for v in visits),'same_field_visits':sum(v['pre_transfer_type']=='same_field' for v in visits),'departure_visits':sum(v['pre_transfer_type']=='departure' for v in visits),
      'avg_return_distance':ret/len(sorties) if sorties else None,'return_distance_total':ret,'return_count':len(sorties),
      'A_B_time_difference':A_time-B_time,'visits_list':visits})
    return result

def metadata(scale,seed):
    d=NEST/f'independent{scale}'; ga=json.load(open(d/'runs'/f'instance_{seed}_ga_42.json'))
    cres=list(csv.DictReader(open(d/'controls/rows.csv'))); c={r['model']:r for r in cres if int(r['instance_seed'])==seed}
    acts=json.load(open(d/'controls/actions.json'))
    return d,ga,c,acts

def jobs(seeds_by_scale):
    for scale,seeds in seeds_by_scale.items():
        for seed in seeds:
            d,ga,c,acts=metadata(scale,seed)
            meta={'instance_id':f'instance_{seed}','num_fields':scale,'checkpoint':''}
            yield (scale,seed,'GA_final',ga['best']['actions'],'keys',float(ga['best']['cost']),meta,d,ga,c,acts)
            meta2=dict(meta); 
            yield (scale,seed,'GA_initializer',ga['baseline']['actions'],'keys',float(ga['baseline']['cost']),meta2,d,ga,c,acts)
            for model,label in ((MAIN,'CHANet_u1060'),(AUX,'CHANet_u1200')):
                meta3={'instance_id':f'instance_{seed}','num_fields':scale,'checkpoint':model}
                yield (scale,seed,label,acts[f'{seed}/{model}'],'objects',float(c[model]['total_time']),meta3,d,ga,c,acts)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--smoke',action='store_true'); ap.add_argument('--output',required=True); a=ap.parse_args()
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    sb={10:[1500000],15:[1700000],20:[1800000]} if a.smoke else {s:list(range(base,base+30)) for s,(base,end) in SCALES.items()}
    rows=[]; errors=[]; start=time.monotonic(); jobs_done=0
    for scale,seed,solver,actions,kind,expected,meta,d,ga,c,acts in jobs(sb):
        snap=d/'panel'/f'instance_{seed}.pkl'; env=pickle.loads(snap.read_bytes())
        try:
            r=collect(env,actions,solver,kind,expected,meta); r['snapshot_sha256']=hashlib.sha256(snap.read_bytes()).hexdigest(); r['source_actions']='stored' if solver!='X' else 'regenerated'
            # independent expected source replay time already measured; verify all closures
            checks=[r['distance_A']['closure_error'],r['distance_B']['closure_error'],r['time_A']['closure_total'],r['time_B']['closure_total'],r['A_B_extra_difference'],r['total_time_error']]
            if any(abs(x)>1e-5 for x in checks): errors.append({'instance':seed,'scale':scale,'solver':solver,'checks':checks})
            rows.append(r); jobs_done+=1
        except Exception as exc:
            errors.append({'instance':seed,'scale':scale,'solver':solver,'error':repr(exc)})
            print('ERROR',scale,seed,solver,repr(exc),flush=True)
            if a.smoke: raise
        print(scale,seed,solver,'T',round(r['total_time'],2) if 'r' in locals() and r.get('instance_id')==meta['instance_id'] else 'ERR','done',jobs_done,flush=True)
    elapsed=time.monotonic()-start
    (out/'replay_validation.json').write_text(json.dumps({'instances':90 if not a.smoke else 3,'solvers':list(SOLVERS),'rows':len(rows),'errors':errors,'wall_seconds':elapsed,'regenerated':0,'smoke':a.smoke},indent=2,ensure_ascii=False))
    # write full detail only full
    if not a.smoke:
        (out/'trace_results.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False))
    print(json.dumps({'rows':len(rows),'errors':len(errors),'wall':elapsed},indent=2))
if __name__=='__main__': main()
