"""S2 paired G0/G1 analysis using the S1 replay/cost ledgers."""
import csv,json,math,pickle,statistics
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.maneuver_time.s1_trace import collect

EXP=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/spatial_screen_s2'); RAW=EXP/'raw'; OUT=Path('docs/spatial_screen_s2'); PL=OUT/'plots'; PL.mkdir(parents=True,exist_ok=True)
COMP=[('depot_to_spray','depot→first spray'),('between_fields_complete','complete inter-field'),('same_field_complete','same-field re-entry'),('scan_transit','scan transit'),('spray_to_depot','return (last spray→depot)'),('maneuver','maneuver')]

def dep_centroid_metrics(env,r):
    dp=env.depot.get_position(); cent={f.field_id:f.centroid for f in env.fields}; rows=[]
    for sid in sorted({v['sortie_id'] for v in r['visits_list']}):
        vs=[v for v in r['visits_list'] if v['sortie_id']==sid]; first=vs[0]['field_id']; last=vs[-1]['field_id']
        rows.append({'sortie':sid,'first_field':first,'last_field':last,'first_depot_centroid_m':math.dist(dp,cent[first]),'last_depot_centroid_m':math.dist(dp,cent[last]),'return_distance':sum(v['return_distance'] for v in vs)})
    return {'first_depot_centroid_mean':statistics.mean(x['first_depot_centroid_m'] for x in rows),'last_depot_centroid_mean':statistics.mean(x['last_depot_centroid_m'] for x in rows),'avg_return_distance':sum(x['return_distance'] for x in rows)/len(rows),'sortie_details':rows}

def main():
    geom=json.loads((EXP/'geometry_summary.json').read_text()); pairs=geom['pairs']; solver_rows=[]; per_rows=[]; cost_rows=[]; histrows=[]; replay=[]; manifest=[]
    for i,p in enumerate(pairs,1):
        per={}
        for mp in ('G0','G1'):
            seed=p[f'{mp}_seed']; entry=next(x for x in geom['pairs'] if x['pair']==i)
            # geometry snapshot path
            snap=EXP/'geometry'/f'S2_{mp}_{i}.pkl'; rawga=json.load(open(RAW/f'S2_{mp}_{i}_GA.json')); rawch=json.load(open(RAW/f'S2_{mp}_{i}_CHANet.json'))
            env=(__import__('pickle').loads(snap.read_bytes()))
            meta={'instance_id':f'S2_{mp}_{i}','num_fields':20,'checkpoint':''}
            ga=collect(env,rawga['result']['best']['actions'],'GA_final','keys',float(rawga['result']['best']['cost']),meta)
            env=pickle.loads(snap.read_bytes()); meta2={'instance_id':f'S2_{mp}_{i}','num_fields':20,'checkpoint':str(rawch['checkpoint'])}
            ch=collect(env,rawch['result']['actions'],'CHANet_u1060','objects',float(rawch['result']['total_time']),meta2)
            ga_extra=ga['time_A']['extra']; ch_extra=ch['time_A']['extra']; ga_total=ga['total_time']; ch_total=ch['total_time']
            base=rawga['result']['baseline']; init_extra=float(base['cost'])-float(base['summary']['time_work_base'])
            init_extra=float(base['cost'])-float(base['summary']['time_work_base'])
            for sol,r,raw in (('GA',ga,rawga),('CHANet',ch,rawch)):
                env_snap=pickle.loads(snap.read_bytes()); dm=dep_centroid_metrics(env_snap,r); fb=False
                if sol=='GA':
                    fb=raw['result']['best'].get('fallback_steps',0); fs=raw['result']['best'].get('fallback_sources',{}); evaln=raw['result']['evaluations']; outer=raw['result']['outer_generations_completed']; wall=raw['result']['search_seconds']; term=raw['result']['termination']; solve=raw['wall_seconds']; init=float(base['cost']) if base.get('cost') is not None else None
                else:
                    fs={}; evaln=None; outer=None; wall=None; term=raw['result']['termination_reason']; solve=raw['wall_seconds']; init=None
                comps={'depot_to_spray':r['distance_B']['depot_to_spray']/8,'between_fields_complete':r['distance_B']['between_fields_complete']/8,'same_field_complete':r['distance_B']['same_field_complete']/8,'scan_transit':r['distance_B']['scan_transit']/8,'spray_to_depot':r['distance_B']['spray_to_depot']/8,'maneuver':r['time_B']['maneuver'],'service':r['time_B']['service'],'net':r['time_B']['extra']}
                row={'pair':i,'map':mp,'seed':seed,'solver':sol,'total_time':r['total_time'],'spray_time':r['spray_distance']/8,'T_extra':r['time_A']['extra'],'entry_connector':r['time_A'].get('entry_connector',r['distance_A']['entry_connector']/8) if 'entry_connector' in r['time_A'] else r['distance_A']['entry_connector']/8,
                  'exit_connector':r['distance_A']['exit_connector']/8,'visits':r['visits'],'returns':r['mid_resupplies']+r['terminal_returns'],'mid_resupplies':r['mid_resupplies'],'same_boundary_ratio':r['same_ratio_all'],'same_ratio_free':r['same_ratio_free'],
                  'fields_per_sortie':r['fields_per_sortie'],'first_depot_centroid_m':dm['first_depot_centroid_mean'],'last_depot_centroid_m':dm['last_depot_centroid_mean'],'avg_return_distance':dm['avg_return_distance'],
                  'evaluations':evaln,'outer_rounds':outer,'search_wall':wall,'solve_wall':solve,'termination':term,'fallback_steps':fb,'fallback_ratio':(fb/r['visits'] if sol=='GA' else None),'fallback_sources':json.dumps(fs,sort_keys=True),'init_total':init,
                  'completed':r['completed'],'init_extra':init_extra if sol=='GA' else None,'distance_A_closure':r['distance_A']['closure_error'],'distance_B_closure':r['distance_B']['closure_error'],'time_A_closure':r['time_A']['closure_total'],'time_B_closure':r['time_B']['closure_total'],'A_B_diff':r['A_B_extra_difference'],'replay_total_error':r['total_time_error'],
                  **{k:comps[k] for k in ('depot_to_spray','between_fields_complete','same_field_complete','scan_transit','spray_to_depot','maneuver','service','net')}}
                solver_rows.append(row); replay.append({'pair':i,'map':mp,'solver':sol,'total_time_error':r['total_time_error'],'A_closure':r['distance_A']['closure_error'],'B_closure':r['distance_B']['closure_error'],'time_A':r['time_A']['closure_total'],'time_B':r['time_B']['closure_total'],'A_B':r['A_B_extra_difference'],'completed':r['completed']})
                manifest.append({'pair':i,'map':mp,'seed':seed,'solver':sol,'snapshot':str(snap),'GA_result':str(RAW/f'S2_{mp}_{i}_GA.json') if sol=='GA' else '', 'actions_source':'stored'})
                if sol=='GA':
                    for h in raw['result']['history']: histrows.append({'pair':i,'map':mp,'seed':seed,'evaluation':h['evaluation'],'completed':h['completed'],'cost':h['cost'],'best_so_far':h['best'],'reason':h['reason'],'improved':h['improved']})
            # pair assembly
            per[mp]={'map_seed':seed,'GA_total':ga_total,'CH_total':ch_total,'GA_extra':ga_extra,'CH_extra':ch_extra,'saving':ga_extra-ch_extra,'improvement':(ga_extra-ch_extra)/ga_extra*100,
              'GA_init_total':float(base['cost']),'GA_final_total':ga_total,'GA_init_extra':init_extra,'GA_final_extra':ga_extra,'GA_search_improvement_total':float(base['cost'])-ga_total,'GA_search_improvement_extra':init_extra-ga_extra,
              'GA_eval':rawga['result']['evaluations'],'GA_outer':rawga['result']['outer_generations_completed'],'GA_wall':rawga['wall_seconds'],'CH_wall':rawch['wall_seconds'],
              'fallback_steps':rawga['result']['best'].get('fallback_steps',0),'fallback_sources':rawga['result']['best'].get('fallback_sources',{}),'GA_visits':ga['visits'],'CH_visits':ch['visits'],'returns_GA':ga['mid_resupplies']+ga['terminal_returns'],'returns_CH':ch['mid_resupplies']+ch['terminal_returns']}
        per_rows.append({'pair':i,'G0_seed':p['G0_seed'],'G1_seed':p['G1_seed'],'G0_GA_extra':per['G0']['GA_extra'],'G0_CH_extra':per['G0']['CH_extra'],'G0_saving':per['G0']['saving'],'G0_improvement':per['G0']['improvement'],
            'G1_GA_extra':per['G1']['GA_extra'],'G1_CH_extra':per['G1']['CH_extra'],'G1_saving':per['G1']['saving'],'G1_improvement':per['G1']['improvement'],
            'G0_GA_total':per['G0']['GA_total'],'G0_CH_total':per['G0']['CH_total'],'G1_GA_total':per['G1']['GA_total'],'G1_CH_total':per['G1']['CH_total'],
            'G0_CH_completed':True,'G1_CH_completed':True,'G0_GA_eval':per['G0']['GA_eval'],'G1_GA_eval':per['G1']['GA_eval'],'G0_GA_outer':per['G0']['GA_outer'],'G1_GA_outer':per['G1']['GA_outer'],'G0_GA_wall':per['G0']['GA_wall'],'G1_GA_wall':per['G1']['GA_wall']})
    # CSV names
    with open(OUT/'runs.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(solver_rows[0])); w.writeheader(); w.writerows(solver_rows)
    # paired comparison
    pcrows=[]
    for pr in per_rows:
        pcrows.append({'pair':pr['pair'],'G0_saving':pr['G0_saving'],'G1_saving':pr['G1_saving'],'advantage_change':pr['G1_saving']-pr['G0_saving'],
          'G0_improvement_pct':pr['G0_improvement'],'G1_improvement_pct':pr['G1_improvement'],'improvement_change_pp':pr['G1_improvement']-pr['G0_improvement']})
    meanrow={k:(statistics.mean(x[k] for x in pcrows) if k!='pair' else 'mean') for k in pcrows[0]}; pcrows.append(meanrow)
    with open(OUT/'paired_comparison.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(pcrows[0])); w.writeheader(); w.writerows(pcrows)
    # per instance summary
    with open(OUT/'per_instance.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(per_rows[0])); w.writeheader(); w.writerows(per_rows)
    # cost components table
    with open(OUT/'cost_components.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(solver_rows[0])); w.writeheader(); w.writerows(solver_rows)
    # GA histories
    with open(OUT/'ga_candidate_history.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(histrows[0])); w.writeheader(); w.writerows(histrows)
    # aggregate means and source
    agg={'pairs':pcrows[:-1],'mean':meanrow}
    for mp in ('G0','G1'):
        rs=[r for r in solver_rows if r['map']==mp and r['solver']=='GA']; cs=[r for r in solver_rows if r['map']==mp and r['solver']=='CHANet']
        agg[mp]={'GA_total_mean':statistics.mean(r['total_time'] for r in rs),'CH_total_mean':statistics.mean(r['total_time'] for r in cs),'GA_extra_mean':statistics.mean(r['T_extra'] for r in rs),'CH_extra_mean':statistics.mean(r['T_extra'] for r in cs),
          'saving_mean':statistics.mean(r['T_extra'] for r in rs)-statistics.mean(r['T_extra'] for r in cs),'GA_win':sum(r['total_time']<c['total_time'] for r,c in zip(rs,cs)),'CH_win':sum(c['total_time']<r['total_time'] for r,c in zip(rs,cs)),'tie':sum(abs(c['total_time']-r['total_time'])<1e-9 for r,c in zip(rs,cs)),
          'GA_init_total_mean':statistics.mean(r['init_total'] for r in rs),'GA_final_total_mean':statistics.mean(r['total_time'] for r in rs),'GA_init_extra_mean':statistics.mean(r['init_extra'] for r in rs),
          'GA_init_improvement_total_mean':statistics.mean(r['init_total']-r['total_time'] for r in rs),'GA_eval_mean':statistics.mean(r['evaluations'] for r in rs),'GA_outer_mean':statistics.mean(r['outer_rounds'] for r in rs),'GA_wall_mean':statistics.mean(r['search_wall'] for r in rs),'CH_wall_mean':statistics.mean(r['solve_wall'] for r in cs),
          'GA_visits_mean':statistics.mean(r['visits'] for r in rs),'CH_visits_mean':statistics.mean(r['visits'] for r in cs),'GA_returns_mean':statistics.mean(r['returns'] for r in rs),'CH_returns_mean':statistics.mean(r['returns'] for r in cs),
          'GA_exit_mean':statistics.mean(r['exit_connector'] for r in rs),'CH_exit_mean':statistics.mean(r['exit_connector'] for r in cs),'GA_fallback_mean':statistics.mean(r['fallback_ratio'] for r in rs)}
    agg['component_mean_savings']={}
    for k,label in COMP+[('net','net')]:
        agg['component_mean_savings'][k]={'G0':statistics.mean(r[k] for r in solver_rows if r['map']=='G0' and r['solver']=='GA')-statistics.mean(r[k] for r in solver_rows if r['map']=='G0' and r['solver']=='CHANet'),
           'G1':statistics.mean(r[k] for r in solver_rows if r['map']=='G1' and r['solver']=='GA')-statistics.mean(r[k] for r in solver_rows if r['map']=='G1' and r['solver']=='CHANet')}
    for k,v in agg['component_mean_savings'].items(): v['change']=v['G1']-v['G0']
    # replay validation
    val={'traces':len(replay),'completed':sum(bool(x['completed']) for x in replay),'errors':sum(1 for x in replay if abs(x['total_time_error'])>1e-6 or abs(x['A_closure'])>1e-5 or abs(x['B_closure'])>1e-5 or abs(x['time_A'])>1e-6 or abs(x['time_B'])>1e-6 or abs(x['A_B'])>1e-6),
      'max_total_time_error':max(abs(x['total_time_error']) for x in replay),'max_A_closure':max(abs(x['A_closure']) for x in replay),'max_B_closure':max(abs(x['B_closure']) for x in replay),'max_A_B':max(abs(x['A_B']) for x in replay),'wall_seconds':None,'regenerated':0}
    (OUT/'replay_validation.json').write_text(json.dumps(val,indent=2)); (OUT/'summary.json').write_text(json.dumps(agg,indent=2,ensure_ascii=False))
    # Figure 2 extra bars
    fig,ax=plt.subplots(figsize=(10,4.5)); xs=np.arange(len(per_rows)*2); vals=[]; labels=[]; colors=[]
    for i,pr in enumerate(per_rows):
        for off,(mp,field) in enumerate((('G0','GA_extra'),('G0','CH_extra'),('G1','GA_extra'),('G1','CH_extra'))):
            pass
    # simpler grouped bars by pair x scene
    fig,ax=plt.subplots(figsize=(11,4.5)); x=np.arange(6); w=.35
    for i,(mp,pr) in enumerate([(m,p) for p in per_rows for m in ('G0','G1')]):
        xpos=2*(pr['pair']-1)+(0 if mp=='G0' else 1); ax.bar(xpos-w/2,pr[f'{mp}_GA_extra'],w,color='#333',label='GA' if i==0 else None); ax.bar(xpos+w/2,pr[f'{mp}_CH_extra'],w,color='#2e8b57',label='CHANet' if i==0 else None)
    ax.set_xticks(range(6)); ax.set_xticklabels([f"pair {p['pair']} G0" for p in per_rows]+[f"pair {p['pair']} G1" for p in per_rows],rotation=25,ha='right'); ax.set_ylabel('T_extra (s)'); ax.set_title('S2 extra work time: GA vs CHANet'); ax.legend(); ax.grid(axis='y',alpha=.2); fig.tight_layout(); fig.savefig(PL/'extra_time.png',dpi=300,bbox_inches='tight'); fig.savefig(PL/'extra_time.pdf',bbox_inches='tight'); plt.close(fig)
    # Figure 3 improvement slope
    fig,ax=plt.subplots(figsize=(7,4.5));
    for pr in per_rows: ax.plot([0,1],[pr['G0_improvement'],pr['G1_improvement']],marker='o',label=f"pair {pr['pair']}")
    ax.axhline(0,color='k',lw=.8); ax.plot([0,1],[meanrow['G0_improvement_pct'],meanrow['G1_improvement_pct']],color='black',lw=2.5,label='mean'); ax.set_xticks([0,1]); ax.set_xticklabels(['G0','G1']); ax.set_ylabel('relative improvement of T_extra (%)'); ax.set_title('S2 G0→G1 relative improvement'); ax.legend(fontsize=7); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(PL/'improvement_change.png',dpi=300,bbox_inches='tight'); fig.savefig(PL/'improvement_change.pdf',bbox_inches='tight'); plt.close(fig)
    # Figure 4 cost source
    fig,ax=plt.subplots(figsize=(10,4.5)); comps=['depot_to_spray','between_fields_complete','same_field_complete','spray_to_depot','maneuver','net']; x=np.arange(6); w=.35
    ax.bar(x-w/2,[agg['component_mean_savings'][k]['G0'] for k in comps],w,label='G0',color='#333'); ax.bar(x+w/2,[agg['component_mean_savings'][k]['G1'] for k in comps],w,label='G1',color='#2e8b57'); ax.axhline(0,color='k',lw=.8); ax.set_xticks(x); ax.set_xticklabels(['departure','between fields','same field','return','maneuver','net'],rotation=20); ax.set_ylabel('GA − CHANet saving (s)'); ax.set_title('S2 cost-source savings: positive = CHANet better'); ax.legend(); ax.grid(axis='y',alpha=.2); fig.tight_layout(); fig.savefig(PL/'cost_sources.png',dpi=300,bbox_inches='tight'); fig.savefig(PL/'cost_sources.pdf',bbox_inches='tight'); plt.close(fig)
    print(json.dumps(agg,indent=2)[:8000])
if __name__=='__main__': main()
