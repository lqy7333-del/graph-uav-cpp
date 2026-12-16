"""Classify complete S0 traces into departure, inter/same-field, intra, return, spray."""
import json,math,pickle
from pathlib import Path
from shapely.geometry import LineString,Point
from coverage_env.rl.action_space import CoverageAction
from coverage_env.baseline.nested_ga import action_key,replay
from coverage_env.rl.evaluation.maneuver_eval import replay_recorded

ROOT=Path('/home/ps/Desktop/Graph_planning/graph-uav-episode-10fields')
EXP=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/spatial_screen_s0')
SPEED=8.0

def path_len(path):
    return float(sum(math.dist(tuple(path[i]),tuple(path[i+1])) for i in range(len(path)-1))) if len(path)>1 else 0.0

def split_prefix(path, point):
    """Return (prefix path, suffix path, prefix length) split at projected point."""
    if not path: return [],[],0.0
    line=LineString(path); p=Point(point); s=line.project(p); total=line.length
    if s<=1e-9: return [path[0]],[],0.0
    if s>=total-1e-9: return list(path),[],float(total)
    first=line.interpolate(s)
    pref=[tuple(x) for x in path]
    # find segment containing s
    acc=0.0
    for i in range(len(path)-1):
        a=tuple(path[i]); b=tuple(path[i+1]); seg=math.dist(a,b)
        if acc+seg>=s-1e-9:
            f=(s-acc)/seg if seg>0 else 0.0
            cut=(a[0]+f*(b[0]-a[0]),a[1]+f*(b[1]-a[1]))
            return [tuple(x) for x in path[:i+1]]+[cut],[cut]+[tuple(x) for x in path[i+1:]],float(s)
        acc+=seg
    return list(path),[],float(total)

def collect(env, actions, kind, labels=None):
    env.reset(); recs=[]; segs=[]; actions_out=[]; at_depot=True; current=None; sortie=[]; sorties=[]; cross=[]; returns=[]
    mid=0; final=0; visits=0; total_return_info=0.0
    for idx,item in enumerate(actions):
        if kind=='keys':
            cand=env.get_action_candidates(); mask=env.get_action_mask(cand)
            matches=[a for a,ok in zip(cand,mask) if bool(ok) and action_key(a)==tuple(item)]
            if not matches: raise ValueError(f'invalid replay action {idx}: {item}')
            action=matches[0]; akey=tuple(item)
        else:
            action=CoverageAction(**item); akey=action_key(action)
        before=env.uavs[0].current_position
        state,reward,done,info=env.step(action)
        if not info.get('success',False): raise ValueError(f'failed replay action {idx}: {info.get("termination_reason")}')
        rec=env.execution_records[-1]
        field=rec['field_id']; visits+=1
        was_depot=at_depot
        if was_depot: sortie=[]; at_depot=False
        # entry transit split at entry boundary
        entry_path=rec['entry_transit_path']; pre_path,post_path,pre_len=split_prefix(entry_path,rec['entry_boundary_point'])
        entry_full=path_len(entry_path); post_len=entry_full-pre_len
        exit_len=path_len(rec['exit_transit_path']); scan_len=sum(path_len(p) for p in rec['scan_transit_paths'])
        spray=float(rec['coverage_distance'])
        intra=post_len+scan_len+exit_len
        ret=float(info.get('resupply_or_return_distance',0.0)); total_return_info+=ret
        if was_depot: dep_kind='departure'
        elif current==field: dep_kind='same_field'
        else: dep_kind='inter_field'
        # Cross cluster direct transfer (subset of inter-field).
        is_cross=False; cc_dist=0.0
        if labels and not was_depot and current is not None and current!=field:
            lc=labels.get(current); lf=labels.get(field)
            if lc and lf and lc!=lf:
                is_cross=True; cc_dist=pre_len; cross.append({'from':current,'to':field,'distance':pre_len,'step':idx})
        # return path suffix from info path vs record total path
        base=rec['total_path']; infopath=info.get('path',[]) or []
        ret_path=[]
        if infopath and len(infopath)>=len(base):
            # base path is approximate prefix; compare endpoints loosely
            ret_path=[tuple(x) for x in infopath[len(base)-1:]]
        if ret>1e-6 and path_len(ret_path)<1e-6:
            # fallback: info path is the return leg itself or starts at depot
            if infopath and path_len(infopath)>1e-6 and len(infopath)<len(base):
                ret_path=[tuple(x) for x in infopath]
        recs.append({'step':idx,'field_id':field,'entry_boundary':rec['entry_boundary_id'],'exit_boundary':rec['exit_boundary_id'],
            'entry_point':rec['entry_boundary_point'],'exit_point':rec['exit_boundary_point'],
            'pre_distance':pre_len,'entry_connector':post_len,'scan_transit':scan_len,'exit_connector':exit_len,'intra_connector':intra,
            'spray_distance':spray,'return_distance':ret,'total_record_distance':float(rec['distance']),
            'departure_or_transfer':dep_kind,'cross_cluster':is_cross,'cross_distance':cc_dist,'record_total_path_len':path_len(base)})
        segs += [{'step':idx,'field_id':field,'kind':'departure' if dep_kind=='departure' else ('inter_field' if dep_kind=='inter_field' else 'same_field'),'points':pre_path,'distance':pre_len},
                 {'step':idx,'field_id':field,'kind':'intra_connector','points':post_path,'distance':post_len},
                 {'step':idx,'field_id':field,'kind':'intra_connector','points':[list(p) for p in rec['exit_transit_path']],'distance':exit_len}]
        for stroke in rec['coverage_strokes']:
            segs.append({'step':idx,'field_id':field,'kind':'spray','points':[list(p) for p in stroke],'distance':path_len(stroke)})
        for p in rec['scan_transit_paths']: segs.append({'step':idx,'field_id':field,'kind':'intra_connector','points':[list(x) for x in p],'distance':path_len(p)})
        if ret>1e-6: segs.append({'step':idx,'field_id':field,'kind':'return','points':ret_path,'distance':ret})
        sortie.append(field)
        # Return/resupply flags after action.
        if info.get('resupply_distance',0)>0:
            mid+=1; returns.append({'kind':'resupply','distance':float(info['resupply_distance']),'path':ret_path}); at_depot=True; sorties.append(list(sortie)); sortie=[]
        if info.get('final_return_distance',0)>0 or done:
            final+=1; returns.append({'kind':'final','distance':float(info.get('final_return_distance',0)),'path':ret_path}); sorties.append(list(sortie)); sortie=[]
            at_depot=True
        current=field
        if done: break
    summary=env.get_summary()
    summary2=summary
    # aggregate
    d_dep=sum(r['pre_distance'] for r in recs if r['departure_or_transfer']=='departure')
    d_inter=sum(r['pre_distance'] for r in recs if r['departure_or_transfer']=='inter_field')
    d_same=sum(r['pre_distance'] for r in recs if r['departure_or_transfer']=='same_field')
    d_intra=sum(r['intra_connector'] for r in recs); d_spray=sum(r['spray_distance'] for r in recs); d_return=sum(r['return_distance'] for r in recs)
    d_total=float(summary['total_distance']); d_sum=d_dep+d_inter+d_same+d_intra+d_spray+d_return
    t_total=float(summary['total_time']); t_man=float(summary['time_maneuver_extra']); t_service=float(summary['time_service'])
    t_from_d=d_total/SPEED+t_man+t_service; t_extra=t_total-d_spray/SPEED
    sortie_both=sum(1 for s in sorties if labels and len({labels.get(f) for f in s})>=2)
    return {'completed':bool(info.get('success') and done and summary['returned_to_depot']),'actions_count':visits,'records':recs,'segments':segs,
      'sorties':sorties,'visits':visits,'mid_resupplies':mid,'final_returns':final,'return_legs':mid+final,'cross_cluster':cross,
      'sorties_both_clusters':sortie_both,
      'distance':{'departure':d_dep,'inter_field':d_inter,'same_field':d_same,'intra_connector':d_intra,'spray':d_spray,'return':d_return,'sum':d_sum,'total':d_total,'closure_error':d_sum-d_total},
      'time':{'total':t_total,'maneuver':t_man,'service':t_service,'from_distance':t_from_d,'closure_error':t_from_d-t_total,'work_base':float(summary['time_work_base']),'nonwork_base':float(summary['time_nonwork_base']),'extra':t_extra,'spray_time':d_spray/SPEED,'summary_work':float(summary['time_work_base']),'summary_nonwork':float(summary['time_nonwork_base']),'summary_maneuver':float(summary['time_maneuver_extra']),'summary_service':float(summary['time_service'])},
      'summary':{k:summary[k] for k in ('total_time','total_distance','time_work_base','time_nonwork_base','time_maneuver_extra','time_service','resupply_count','execution_count','returned_to_depot','coverage_ratio','time_closure_error')}}

def main():
    geom=json.loads((EXP/'geometry/geometry_summary.json').read_text()); out=EXP/'classified'; out.mkdir(exist_ok=True); rows=[]; full={}
    for map_id in ('S0M1','S0M2'):
        for scene in ('S1','S2','S3'):
            labels=None
            if scene=='S3':
                for sc in geom['maps'][map_id]['scenes']:
                    if sc['scene_name']=='S3': labels=sc['cluster_labels']
            snap=EXP/'geometry'/map_id/f'{map_id}_{scene}.pkl'; raw_path=EXP/'raw'/f'{map_id}_{scene}_GA.json'; ga=json.loads(raw_path.read_text()); ga_res=ga['result']
            env=pickle.loads(snap.read_bytes()); ga_class=collect(env,ga_res['best']['actions'],'keys',labels)
            # independent replay comparison
            env_g2=pickle.loads(snap.read_bytes())
            rep_ga=replay(env_g2,ga_res['best']['actions'],ga_res['best']['cost'],ga_res['config']['max_steps'])
            ga_class['replay_total']=float(rep_ga['total_time']); ga_class['replay_ok']=abs(float(rep_ga['total_time'])-float(ga_res['best']['cost']))<1e-6
            ga_class['solver']='GA'; ga_class['map_id']=map_id; ga_class['scene']=scene; ga_class['total_time']=float(ga_res['best']['cost']); ga_class['display_total']=float(ga_res['best']['cost'])
            ga_class['search_wall_seconds']=float(ga['result']['search_seconds']); ga_class['wall_seconds']=float(ga['wall_seconds']); ga_class['evaluations']=int(ga_res['evaluations']); ga_class['outer_generations_completed']=int(ga_res['outer_generations_completed']); ga_class['termination']=ga_res['termination']; ga_class['initial_cost']=float(ga_res['baseline']['cost']) if ga_res.get('baseline') and ga_res['baseline'].get('cost') is not None else None
            # CHANet
            raw_ch=json.loads((EXP/'raw'/f'{map_id}_{scene}_CHANet.json').read_text()); ch_res=raw_ch['result']
            env2=pickle.loads(snap.read_bytes()); ch_class=collect(env2,ch_res['actions'],'objects',labels)
            env_ch2=pickle.loads(snap.read_bytes()); rep_ch=replay_recorded(env_ch2,ch_res['actions'])
            ch_class['replay_total']=float(rep_ch['total_time']); ch_class['replay_ok']=abs(float(rep_ch['total_time'])-float(ch_res['total_time']))<1e-6
            ch_class['solver']='CHANet'; ch_class['map_id']=map_id; ch_class['scene']=scene; ch_class['total_time']=float(ch_res['total_time']); ch_class['display_total']=float(ch_res['total_time']); ch_class['search_wall_seconds']=None; ch_class['wall_seconds']=float(raw_ch['wall_seconds']); ch_class['evaluations']=None; ch_class['outer_generations_completed']=None; ch_class['termination']=ch_res['termination_reason']; ch_class['initial_cost']=None
            for c in (ga_class,ch_class):
                c['labels']=labels; rows.append(c)
            full[f'{map_id}_{scene}']={'GA':ga_class,'CHANet':ch_class}
            print(map_id,scene,'GA',ga_class['completed'],ga_class['total_time'],'CH',ch_class['completed'],ch_class['total_time'],'clos',ga_class['distance']['closure_error'],ch_class['distance']['closure_error'],'replay',ga_class['replay_ok'],ch_class['replay_ok'],flush=True)
    (EXP/'classified_runs.json').write_text(json.dumps(full,indent=2,ensure_ascii=False))
    print('DONE',len(rows))
if __name__=='__main__': main()
