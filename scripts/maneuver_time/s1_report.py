"""S1 statistics, tables and figures from fully replayed formal traces."""
import csv,gzip,json,math,statistics
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

D=Path('docs/solver_mechanism_s1'); D.mkdir(exist_ok=True); P=D/'plots'; P.mkdir(exist_ok=True)
SOLVERS=('GA_final','GA_initializer','CHANet_u1060','CHANet_u1200')
MAIN='CHANet_u1060'; COL={'GA_final':'#333333','GA_initializer':'#8c8c8c','CHANet_u1060':'#2e8b57','CHANet_u1200':'#1f77b4'}

def boot_ci(values,seed=20261216,B=10000):
    a=np.asarray(values,float); rng=np.random.default_rng(seed)
    return [float(x) for x in np.percentile([np.mean(rng.choice(a,len(a),replace=True)) for _ in range(B)],[2.5,97.5])]

def perm_p(values,seed=20261216,B=10000):
    a=np.asarray(values,float); obs=abs(float(np.mean(a))); rng=np.random.default_rng(seed)
    hits=0
    for _ in range(B):
        signs=rng.choice([-1.0,1.0],size=len(a),replace=True); hits += abs(float(np.mean(a*signs)))>=obs-1e-12
    return (1+hits)/(B+1)

def paired_stats(a,b,seed=20261216,relative=True):
    pairs=[(float(x),float(y)) for x,y in zip(a,b) if x is not None and y is not None and not (isinstance(x,float) and math.isnan(x)) and not (isinstance(y,float) and math.isnan(y))]
    if not pairs: return {'n':0}
    aa=np.array([x for x,y in pairs]); bb=np.array([y for x,y in pairs]); diff=aa-bb
    return {'n':len(diff),'mean_a':float(aa.mean()),'mean_b':float(bb.mean()),'mean_diff':float(diff.mean()),'median_diff':float(np.median(diff)),
            'ci95':boot_ci(diff,seed),'p_perm':perm_p(diff,seed),'win':int((diff>1e-9).sum()),'tie':int((abs(diff)<=1e-9).sum()),'loss':int((diff<-1e-9).sum()),
            'relative_pct':float(diff.mean()/aa.mean()*100) if relative and abs(aa.mean())>1e-12 else None}

def holm(rows,key='p_perm'):
    order=sorted(range(len(rows)),key=lambda i:rows[i].get(key,1.0)); m=len(rows); last=0.0
    for rank,i in enumerate(order):
        adj=min(1.0,rows[i].get(key,1.0)*(m-rank)); last=max(last,adj); rows[i]['p_holm']=last

def main():
    runs=json.load(open('docs/solver_mechanism_s1/trace_results.json')); runs={(r['num_fields'],r['instance_id'],r['solver']):r for r in runs}
    manifest=list(csv.DictReader(open('docs/solver_mechanism_s1/data_manifest.csv')))
    # Visit records
    vrows=[]
    for r in runs.values():
        for v in r['visits_list']:
            vv=dict(v); vv['checkpoint']=r['checkpoint']; vv['entry_boundary_point']=json.dumps(vv['entry_boundary_point']); vv['exit_boundary_point']=json.dumps(vv['exit_boundary_point'])
            vrows.append(vv)
    with gzip.open(D/'visit_records.csv.gz','wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(vrows[0])); w.writeheader(); w.writerows(vrows)
    # Instance metrics + ledger tables
    im=[]; bs=[]; ca=[]; cb=[]
    for r in runs.values():
        scale=r['num_fields']; iid=r['instance_id']; sol=r['solver']; visits=r['visits_list']
        im.append({'num_fields':scale,'instance_id':iid,'solver':sol,'checkpoint':r['checkpoint'],'completed':r['completed'],'termination_reason':r['termination_reason'],
            'total_time':r['total_time'],'total_distance':r['total_distance'],'spray_distance':r['spray_distance'],'visits':r['visits'],'sorties':r['sorties'],'mid_resupplies':r['mid_resupplies'],'terminal_returns':r['terminal_returns'],
            'same_boundary_all':r['same_all'],'diff_boundary_all':r['diff_all'],'same_ratio_all':r['same_ratio_all'],'free_visits':r['free_visits'],'same_free':r['same_free'],'same_ratio_free':r['same_ratio_free'],
            'same_point_ratio_all':r['same_point_ratio_all'],'forced_same_only':r['forced_same_only'],'forced_diff_only':r['forced_diff_only'],'free_both':r['free_both'],
            'repeat_visits':r['repeat_visits'],'consecutive_visits':r['consecutive_visits'],'mean_entry_exit_m':r['mean_entry_exit_m'],'avg_coverage_per_visit':r['avg_coverage_per_visit'],
            'fields_per_sortie':r['fields_per_sortie'],'entry_connector_time':r['entry_connector_time'],'scan_transit_time':r['scan_transit_time'],'exit_connector_time':r['exit_connector_time'],
            'pre_transfer_time':r['pre_transfer_time'],'return_time':r['return_time'],'complete_between_time':r['complete_between_time'],'same_complete_time':r['same_complete_time'],
            'depot_to_spray_time':r['depot_to_spray_time'],'spray_to_depot_time':r['spray_to_depot_time'],'maneuver_time':r['time_A']['maneuver'],'service_time':r['time_A']['service'],
            'T_extra':r['time_A']['extra'],'A_closure':r['distance_A']['closure_error'],'B_closure':r['distance_B']['closure_error'],'A_B_extra_diff':r['A_B_extra_difference']})
        bs.append({'num_fields':scale,'instance_id':iid,'solver':sol,'visits':r['visits'],'same_all':r['same_all'],'diff_all':r['diff_all'],'same_ratio_all':r['same_ratio_all'],
                   'free_visits':r['free_visits'],'same_free':r['same_free'],'same_ratio_free':r['same_ratio_free'],'forced_same_only':r['forced_same_only'],'forced_diff_only':r['forced_diff_only'],'free_both':r['free_both'],
                   'same_boundary_but_point_diff':sum(1 for v in visits if v['same_boundary'] and not v['same_coordinate']),'same_point_but_boundary_diff':sum(1 for v in visits if v['same_coordinate'] and not v['same_boundary']),
                   'mean_entry_exit_m':r['mean_entry_exit_m'],'exit_connector_zero_ratio':sum(1 for v in visits if v['exit_connector_distance']<=1e-6)/max(1,len(visits))})
        ca.append({'num_fields':scale,'instance_id':iid,'solver':sol,'departure':r['distance_A']['departure'],'inter_field':r['distance_A']['inter_field'],'same_field':r['distance_A']['same_field'],
                   'entry_connector':r['distance_A']['entry_connector'],'scan_transit':r['distance_A']['scan_transit'],'exit_connector':r['distance_A']['exit_connector'],'return':r['distance_A']['return'],'spray':r['distance_A']['spray'],
                   'distance_sum':r['distance_A']['sum'],'total_distance':r['distance_A']['total'],'closure':r['distance_A']['closure_error'],
                   'extra_distance':r['distance_A']['sum']-r['distance_A']['spray'],'extra_time':r['time_A']['extra'],'maneuver':r['time_A']['maneuver'],'service':r['time_A']['service'],'time_closure':r['time_A']['closure_total']})
        cb.append({'num_fields':scale,'instance_id':iid,'solver':sol,'depot_to_spray':r['distance_B']['depot_to_spray'],'between_fields_complete':r['distance_B']['between_fields_complete'],
                   'same_field_complete':r['distance_B']['same_field_complete'],'scan_transit':r['distance_B']['scan_transit'],'spray_to_depot':r['distance_B']['spray_to_depot'],'spray':r['distance_B']['spray'],
                   'distance_sum':r['distance_B']['sum'],'total_distance':r['distance_B']['total'],'closure':r['distance_B']['closure_error'],'extra_time':r['time_B']['extra'],'time_closure':r['time_B']['closure_total']})
    for name,data in (('instance_metrics.csv',im),('boundary_selection.csv',bs),('cost_breakdown_A.csv',ca),('cost_breakdown_B.csv',cb)):
        with open(D/name,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    # keyed metrics for paired tests
    by={(int(r['num_fields']),r['instance_id'],r['solver']):r for r in im}
    seeds={s:sorted({r['instance_id'] for r in im if r['num_fields']==s and r['solver']=='GA_final'}) for s in (10,15,20)}
    prim_specs=[('same_ratio_free','two-both-boundary same ratio'),('exit_connector_time','exit connector time (s)'),('complete_between_time','complete different-field air time (s)')]
    stats=[]
    for scale in (10,15,20):
        for metric,label in prim_specs:
            a=[by[(scale,s,'GA_final')][metric] for s in seeds[scale]]; b=[by[(scale,s,MAIN)][metric] for s in seeds[scale]]
            st=paired_stats(a,b,relative=metric!='same_ratio_free'); st.update({'num_fields':scale,'metric':metric,'label':label,'comparison':'GA_final - CHANet_u1060','primary':True})
            stats.append(st)
    # exploratory paired stats
    extra_metrics=['same_ratio_all','same_point_ratio_all','forced_same_only','forced_diff_only','free_both','visits','entry_connector_time','scan_transit_time','return_time','maneuver_time','T_extra','depot_to_spray_time','between_fields_complete' ,'spray_to_depot_time','same_complete_time']
    # complete uses B time not in im; add from cb
    cbby={(int(r['num_fields']),r['instance_id'],r['solver']):r for r in cb}
    exploratory=[]
    for scale in (10,15,20):
        for metric in extra_metrics:
            if metric=='between_fields_complete': a=[cbby[(scale,s,'GA_final')][metric]/8 for s in seeds[scale]]; b=[cbby[(scale,s,MAIN)][metric]/8 for s in seeds[scale]]
            else: a=[by[(scale,s,'GA_final')][metric] for s in seeds[scale]]; b=[by[(scale,s,MAIN)][metric] for s in seeds[scale]]
            st=paired_stats(a,b,relative=False); st.update({'num_fields':scale,'metric':metric,'label':metric,'comparison':'GA_final - CHANet_u1060','primary':False}); exploratory.append(st)
    # auxiliary model and initialization contrasts (same primary metrics)
    aux=[]
    for scale in (10,15,20):
        for metric,label in prim_specs:
            a=[by[(scale,s,'GA_final')][metric] for s in seeds[scale]]; b=[by[(scale,s,'CHANet_u1200')][metric] for s in seeds[scale]]
            st=paired_stats(a,b,relative=metric!='same_ratio_free'); st.update({'num_fields':scale,'metric':metric,'label':label,'comparison':'GA_final - CHANet_u1200','primary':False}); aux.append(st)
            a2=[by[(scale,s,'GA_initializer')][metric] for s in seeds[scale]]; b2=[by[(scale,s,'GA_final')][metric] for s in seeds[scale]]
            st2=paired_stats(a2,b2,relative=False); st2.update({'num_fields':scale,'metric':metric,'label':label,'comparison':'GA_initializer - GA_final','primary':False}); aux.append(st2)
    holm(stats,'p_perm')
    for r in exploratory+aux: r['p_holm']=None
    allstats=stats+exploratory+aux
    with open(D/'paired_statistics.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(allstats[0])); w.writeheader(); w.writerows(allstats)
    # GA init audit per instance
    manifest_by={(int(r['num_fields']),int(r['seed'])):r for r in manifest}
    initrows=[]
    for scale in (10,15,20):
        for s in seeds[scale]:
            g=by[(scale,s,'GA_final')]; ini=by[(scale,s,'GA_initializer')]; c=by[(scale,s,MAIN)]
            m=manifest_by[(scale,int(s.split('_')[-1]))]
            initrows.append({'num_fields':scale,'instance_id':s,'GA_init_same_all':ini['same_ratio_all'],'GA_final_same_all':g['same_ratio_all'],'CHANet_same_all':c['same_ratio_all'],
                'GA_init_same_free':ini['same_ratio_free'],'GA_final_same_free':g['same_ratio_free'],'CHANet_same_free':c['same_ratio_free'],
                'GA_init_exit_connector':ini['exit_connector_time'],'GA_final_exit_connector':g['exit_connector_time'],'CHANet_exit_connector':c['exit_connector_time'],
                'GA_init_between':ini['complete_between_time'],'GA_final_between':g['complete_between_time'],'CHANet_between':c['complete_between_time'],
                'GA_init_T_extra':ini['T_extra'],'GA_final_T_extra':g['T_extra'],'CHANet_T_extra':c['T_extra'],'GA_init_visits':ini['visits'],'GA_final_visits':g['visits'],'CHANet_visits':c['visits'],
                'GA_termination':m['ga_termination'],'GA_evaluations':m['ga_evaluations'],'GA_fallback_steps':m['ga_fallback_steps'],'GA_skipped_slots':m['ga_skipped_slots'],'GA_fallback_sources':m['ga_fallback_sources'],
                'GA_fallback_ratio':float(m['ga_fallback_steps'])/float(max(1,int(m['ga_final_actions']))),'GA_search_improvement':float(m['ga_init_cost'])-float(m['ga_cost'])})
    with open(D/'ga_initialization_audit.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(initrows[0])); w.writeheader(); w.writerows(initrows)
    # subgroup summaries
    subgroups=[]
    maindf={(int(r['num_fields']),r['instance_id']):r for r in im if r['solver']=='GA_final'}
    cdf={(int(r['num_fields']),r['instance_id']):r for r in im if r['solver']==MAIN}
    for scale in (10,15,20):
        ids=seeds[scale]
        for term in ('evaluation_limit','wall_limit'):
            sids=[s for s in ids if manifest_by[(scale,int(s.split('_')[-1]))]['ga_termination']==term]
            if not sids: continue
            subgroups.append({'num_fields':scale,'GA_termination':term,'n':len(sids),
              'GA_same_free_mean':float(np.mean([maindf[(scale,s)]['same_ratio_free'] for s in sids])),
              'CHANet_same_free_mean':float(np.mean([cdf[(scale,s)]['same_ratio_free'] for s in sids])),
              'GA_exit_mean':float(np.mean([maindf[(scale,s)]['exit_connector_time'] for s in sids])),
              'CHANet_exit_mean':float(np.mean([cdf[(scale,s)]['exit_connector_time'] for s in sids])),
              'GA_between_mean':float(np.mean([maindf[(scale,s)]['complete_between_time'] for s in sids])),
              'CHANet_between_mean':float(np.mean([cdf[(scale,s)]['complete_between_time'] for s in sids]))})
    # equal visit-count vs different visit-count paired instances
    eqrows=[]
    for scale in (10,15,20):
        for group,pred in (('equal',lambda a,b:a==b),('different',lambda a,b:a!=b)):
            sids=[s for s in seeds[scale] if pred(by[(scale,s,'GA_final')]['visits'],by[(scale,s,MAIN)]['visits'])]
            if not sids: continue
            eqrows.append({'num_fields':scale,'group':group,'n':len(sids),
              'exit_diff_mean':float(np.mean([by[(scale,s,'GA_final')]['exit_connector_time']-by[(scale,s,MAIN)]['exit_connector_time'] for s in sids])),
              'between_diff_mean':float(np.mean([by[(scale,s,'GA_final')]['complete_between_time']-by[(scale,s,MAIN)]['complete_between_time'] for s in sids])),
              'same_free_diff_mean':float(np.mean([by[(scale,s,'GA_final')]['same_ratio_free']-by[(scale,s,MAIN)]['same_ratio_free'] for s in sids if by[(scale,s,'GA_final')]['same_ratio_free'] is not None and by[(scale,s,MAIN)]['same_ratio_free'] is not None]))})
    # Representative instances by median exit connector difference (pre-specified)
    reps={}
    for scale in (10,15,20):
        diffs=[(by[(scale,s,'GA_final')]['exit_connector_time']-by[(scale,s,MAIN)]['exit_connector_time'],s) for s in seeds[scale]]
        med=float(np.median([d for d,s in diffs])); best=min(diffs,key=lambda x:(abs(x[0]-med),x[1])); reps[str(scale)]={'instance_id':best[1],'exit_diff':best[0],'median':med}
    (D/'representative_instances.json').write_text(json.dumps(reps,indent=2))
    (D/'subgroup_statistics.csv').write_text('')
    with open(D/'subgroup_statistics.csv','w',newline='') as f:
        if subgroups:
            w=csv.DictWriter(f,fieldnames=list(subgroups[0])); w.writeheader(); w.writerows(subgroups)
    with open(D/'visit_count_groups.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(eqrows[0])); w.writeheader(); w.writerows(eqrows)
    # SUMMARY
    chosen_stats=[r for r in stats if r.get('primary')]
    summary={'instances':90,'methods':['GA_final','GA_initializer','CHANet_u1060','CHANet_u1200'],'replay_rows':len(runs),'visit_rows':len(vrows),
      'primary':[{k:r.get(k) for k in ('num_fields','metric','mean_a','mean_b','mean_diff','median_diff','ci95','p_perm','p_holm','win','tie','loss','relative_pct')} for r in chosen_stats],
      'subgroups':subgroups,'visit_count_groups':eqrows,'representative':reps,'fallback':{'per_action_source':'unavailable in stored formal logs; only aggregate fallback_steps/sources','aggregate_sources':{}},
      'ledger':{'max_distance_A_closure_error':max(abs(r['A_closure']) for r in im),'max_distance_B_closure_error':max(abs(r['B_closure']) for r in im),'max_AB_extra_diff':max(abs(r['A_B_extra_diff']) for r in im)},'test':'pending'}
    # aggregate fallback counts
    src={}
    for r in initrows:
        d=json.loads(r['GA_fallback_sources'] or '{}');
        for k,v in d.items(): src[k]=src.get(k,0)+int(v)
    summary['fallback']['aggregate_sources']=src
    # Additional descriptive summaries
    scale_summary=[]
    for scale in (10,15,20):
        for sol in SOLVERS:
            xs=[by[(scale,s,sol)] for s in seeds[scale]]
            scale_summary.append({'num_fields':scale,'solver':sol,
              'visits_mean':float(np.mean([x['visits'] for x in xs])),
              'same_ratio_all_visit_weighted':sum(x['same_boundary_all'] for x in xs)/sum(x['visits'] for x in xs),
              'same_ratio_all_instance_mean':float(np.mean([x['same_ratio_all'] for x in xs])),
              'same_ratio_free_instance_mean':float(np.mean([x['same_ratio_free'] for x in xs if x['same_ratio_free'] is not None])),
              'free_visits_total':sum(x['free_visits'] for x in xs),'forced_same_total':sum(x['forced_same_only'] for x in xs),'forced_diff_total':sum(x['forced_diff_only'] for x in xs),
              'exit_connector_mean':float(np.mean([x['exit_connector_time'] for x in xs])),'entry_connector_mean':float(np.mean([x['entry_connector_time'] for x in xs])),
              'scan_transit_mean':float(np.mean([x['scan_transit_time'] for x in xs])),'complete_between_mean':float(np.mean([x['complete_between_time'] for x in xs])),
              'T_extra_mean':float(np.mean([x['T_extra'] for x in xs])),
              'exit_distance_per_covered_area':sum(x['exit_connector_time']*8 for x in xs)/sum(x['avg_coverage_per_visit']*x['visits'] for x in xs),
              'exit_zero_ratio':sum(1 for r in bs for _ in [] ) if False else None})
    # same vs different boundary exit connector
    exit_groups=[]
    for scale in (10,15,20):
        for sol in SOLVERS:
            vis=[v for r in [runs[(scale,s,sol)] for s in seeds[scale]] for v in r['visits_list']]
            for same in (True,False):
                vv=[v for v in vis if v['same_boundary']==same]
                exit_groups.append({'num_fields':scale,'solver':sol,'same_boundary':same,'visits':len(vv),'mean_exit_connector_time':float(np.mean([v['exit_connector_distance']/8 for v in vv])) if vv else None,'zero_exit_ratio':float(np.mean([v['exit_connector_distance']<=1e-6 for v in vv])) if vv else None})
    free_counts=[]
    for scale in (10,15,20):
        for sol in SOLVERS:
            xs=[by[(scale,s,sol)] for s in seeds[scale]]; free_counts.append({'num_fields':scale,'solver':sol,'instances_with_no_free_visits':sum(x['free_visits']==0 for x in xs),'instances_with_no_free_definition':sum(x['same_ratio_free'] is None for x in xs)})
    # fallback correlation summary
    fb=[]
    for sc in (10,15,20):
        rr=[x for x in initrows if x['num_fields']==sc]
        fallback=[x['GA_fallback_ratio'] for x in rr]; same=[x['GA_final_same_free'] for x in rr]; exitc=[x['GA_final_exit_connector'] for x in rr]
        valid=[(f,s2) for f,s2 in zip(fallback,same) if s2 is not None]
        corr=float(np.corrcoef([a for a,b in valid],[b for a,b in valid])[0,1]) if len(valid)>2 and np.std([a for a,b in valid])>0 else None
        fb.append({'num_fields':sc,'fallback_steps_total':sum(int(x['GA_fallback_steps']) for x in rr),'fallback_ratio_mean':float(np.mean(fallback)),'fallback_ratio_max':float(np.max(fallback)),'corr_fallback_vs_final_same_free':corr})
    # representative trace field difference in the selected instances
    reps_detail={}
    for scale in (10,15,20):
        iid=reps[str(scale)]['instance_id']; g=runs[(scale,iid,'GA_final')]; c=runs[(scale,iid,MAIN)]
        field_diff={}
        for v in g['visits_list']: field_diff[v['field_id']]=field_diff.get(v['field_id'],0)+v['exit_connector_distance']/8
        for v in c['visits_list']: field_diff[v['field_id']]=field_diff.get(v['field_id'],0)-v['exit_connector_distance']/8
        reps_detail[str(scale)]={'instance_id':iid,'exit_diff':reps[str(scale)]['exit_diff'],'field_exit_diff_s':field_diff}
    summary['scale_summary']=scale_summary; summary['same_vs_diff_exit']=exit_groups; summary['free_definition']=free_counts; summary['fallback_by_scale']=fb; summary['representative_detail']=reps_detail
    (D/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    # FIG 1
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),sharey=True)
    for ax,metric,title in ((axes[0],'same_ratio_all','all visits'),(axes[1],'same_ratio_free','both exit types feasible')):
        x=np.arange(3); w=.26
        for i,sol in enumerate(('GA_initializer','GA_final','CHANet_u1060')):
            vals=[np.mean([by[(sc,s,sol)][metric] for s in seeds[sc] if by[(sc,s,sol)][metric] is not None]) for sc in (10,15,20)]
            ax.bar(x+(i-1)*w,vals,w,label={'GA_initializer':'GA init','GA_final':'GA final','CHANet_u1060':'CHANet'}[sol],color=COL[sol])
        ax.set_xticks(x); ax.set_xticklabels(['10 fields','15 fields','20 fields']); ax.set_title(title); ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('same-boundary entry/exit ratio'); axes[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(P/'boundary_selection.png',dpi=300,bbox_inches='tight'); fig.savefig(P/'boundary_selection.pdf',bbox_inches='tight'); plt.close(fig)
    # FIG 2 internal connectors
    fig,axes=plt.subplots(1,3,figsize=(13,4.2),sharey=True)
    for ax,metric,title in zip(axes,('entry_connector_time','scan_transit_time','exit_connector_time'),('entry connector','scan transit','exit connector')):
        x=np.arange(3); w=.35
        for i,sol in enumerate(('GA_final','CHANet_u1060')):
            vals=[np.mean([by[(sc,s,sol)][metric] for s in seeds[sc]]) for sc in (10,15,20)]
            ax.bar(x+(i-.5)*w,vals,w,label={'GA_final':'GA','CHANet_u1060':'CHANet'}[sol],color=COL[sol])
        ax.set_xticks(x); ax.set_xticklabels(['10','15','20']); ax.set_title(title); ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('seconds per instance'); axes[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(P/'internal_connectors.png',dpi=300,bbox_inches='tight'); fig.savefig(P/'internal_connectors.pdf',bbox_inches='tight'); plt.close(fig)
    # FIG 3 complete air savings
    fig,axes=plt.subplots(1,3,figsize=(14,4.3),sharey=True)
    comps=[('depot_to_spray_time','depot→first spray'),('complete_between_time','between fields'),('same_complete_time','same field'),('scan_transit_time','scan transit'),('spray_to_depot_time','last spray→depot'),('maneuver_time','maneuver')]
    for ax,scale in zip(axes,(10,15,20)):
        vals=[np.mean([by[(scale,s,'GA_final')][k]-by[(scale,s,MAIN)][k] for s in seeds[scale]]) for k,_ in comps]
        vals.append(np.mean([by[(scale,s,'GA_final')]['T_extra']-by[(scale,s,MAIN)]['T_extra'] for s in seeds[scale]]))
        ax.bar(range(7),vals,color=['#4c72b0','#1f4e9c','#8172b3','#8c8c8c','#c44e52','#dd8452','#2e8b57']); ax.axhline(0,color='k',lw=.7); ax.set_xticks(range(7)); ax.set_xticklabels([x[1] for x in comps]+['net'],rotation=35,ha='right',fontsize=7); ax.set_title(f'{scale} fields'); ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('GA − CHANet (s); positive = CHANet saves'); fig.tight_layout(); fig.savefig(P/'complete_air.png',dpi=300,bbox_inches='tight'); fig.savefig(P/'complete_air.pdf',bbox_inches='tight'); plt.close(fig)
    # FIG 4 per-instance exit scatter
    fig,axes=plt.subplots(1,3,figsize=(13,4.2),sharex=False,sharey=False)
    for ax,scale in zip(axes,(10,15,20)):
        a=[by[(scale,s,'GA_final')]['exit_connector_time'] for s in seeds[scale]]; b=[by[(scale,s,MAIN)]['exit_connector_time'] for s in seeds[scale]]
        ax.scatter(a,b,s=18,color='#2e8b57',alpha=.8); lim=[min(a+b),max(a+b)]; ax.plot(lim,lim,'--',color='gray',lw=.8); ax.set_xlabel('GA exit connector (s)'); ax.set_ylabel('CHANet exit connector (s)'); ax.set_title(f'{scale} fields'); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(P/'exit_connector_scatter.png',dpi=300,bbox_inches='tight'); fig.savefig(P/'exit_connector_scatter.pdf',bbox_inches='tight'); plt.close(fig)
    print(json.dumps(summary['primary'],indent=2)[:8000])
if __name__=='__main__': main()
