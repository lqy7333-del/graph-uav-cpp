"""S0 tables, scientific summaries and figures (no search)."""
import csv,json,math,statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

EXP=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/spatial_screen_s0')
P=EXP/'plots'; P.mkdir(exist_ok=True)
COLS={'GA':'#333333','CHANet':'#2e8b57'}; CCOL={'departure':'#4c72b0','inter_field':'#1f4e9c','same_field':'#8172b3','intra_connector':'#8c8c8c','return':'#c44e52','maneuver':'#dd8452'}
labels={'GA':'Nested GA','CHANet':'CHANet (greedy)'}

def main():
    geom=json.load(open(EXP/'geometry/geometry_summary.json')); runs=json.load(open(EXP/'classified_runs.json')); raw=json.load(open(EXP/'raw/search_summary.json'))
    # geometry table
    geomrows=[]
    for mid,m in geom['maps'].items():
        for s in m['scenes']:
            x=s['metrics']; geomrows.append({'map_id':mid,'base_seed':m['base_seed'],'scene':s['scene'],'scene_code':s['scene_name'],
                **{k:x[k] for k in ('field_area_total_m2','task_discrete_coverage_m2','grid_point_count','mean_nn_boundary_m','mean_nn_centroid_m','mean_pairwise_centroid_m','mean_depot_centroid_m','min_depot_boundary_m','cluster_min_boundary_m','field_count','overlaps','outside_workspace','geometry_fingerprint')},
                'snapshot_sha256':s['snapshot_sha256']})
    with open(EXP/'geometry_table.csv','w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(geomrows[0])); w.writeheader(); w.writerows(geomrows)
    # table 1
    t1=[]; t2=[]; t3=[]; initrows=[]; qrows=[]
    for sc,v in runs.items():
        g=v['GA']; c=v['CHANet']; ge=g['time']['extra']; ce=c['time']['extra']; saving=ge-ce; imp=(saving/ge*100) if ge else None
        t1.append({'map':g['map_id'],'scene':g['scene'],'GA_extra_s':ge,'CHANet_extra_s':ce,'net_saving_extra_s':saving,'improvement_pct':imp,
                   'GA_total_s':g['total_time'],'CHANet_total_s':c['total_time'],'total_delta_s':g['total_time']-c['total_time'],
                   'GA_completed':g['completed'],'CHANet_completed':c['completed']})
        comps={'departure':(g['distance']['departure']-c['distance']['departure'])/8,
               'inter_field':(g['distance']['inter_field']-c['distance']['inter_field'])/8,
               'same_field':(g['distance']['same_field']-c['distance']['same_field'])/8,
               'intra_connector':(g['distance']['intra_connector']-c['distance']['intra_connector'])/8,
               'return':(g['distance']['return']-c['distance']['return'])/8,
               'maneuver':g['time']['maneuver']-c['time']['maneuver']}
        comps['total']=sum(comps.values())
        t2.append({'map':g['map_id'],'scene':g['scene'],**{k:comps[k] for k in ('departure','inter_field','same_field','intra_connector','return','maneuver','total')},'closure_vs_extra':comps['total']-saving})
        for sol,x in (('GA',g),('CHANet',c)):
            t3.append({'map':x['map_id'],'scene':x['scene'],'solver':sol,'visits':x['visits'],'returns_total':x['return_legs'],'mid_route_resupplies':x['mid_resupplies'],'final_returns':x['final_returns'],
                       'cross_cluster_moves':len(x['cross_cluster']),'cross_cluster_distance_m':sum(z['distance'] for z in x['cross_cluster']),
                       'sorties':len(x['sorties']),'fields_per_sortie':x['visits']/len(x['sorties']) if x['sorties'] else None,
                       'cross_cluster_sorties':x['sorties_both_clusters'],'evaluations':x['evaluations'],'outer_rounds_completed':x['outer_generations_completed'],
                       'search_wall_s':x['search_wall_seconds'],'solve_wall_s':x['wall_seconds'],'termination':x['termination']})
        initrows.append({'map':g['map_id'],'scene':g['scene'],'GA_initial_s':g['initial_cost'],'GA_final_s':g['total_time'],'GA_search_improvement_s':g['initial_cost']-g['total_time'] if g['initial_cost'] is not None else None,
                         'GA_evaluations':g['evaluations'],'GA_outer_rounds':g['outer_generations_completed'],'CHANet_final_s':c['total_time']})
    for m in ('S0M1','S0M2'):
        d=runs[f'{m}_S1']; sp=runs[f'{m}_S2']; cl=runs[f'{m}_S3']
        qrows.append({'map':m,'delta_sparse_extra_s':sp['GA']['time']['extra']-sp['CHANet']['time']['extra']-(d['GA']['time']['extra']-d['CHANet']['time']['extra']),
            'delta_cluster_extra_s':cl['GA']['time']['extra']-cl['CHANet']['time']['extra']-(d['GA']['time']['extra']-d['CHANet']['time']['extra']),
            'delta_sparse_total_s':sp['GA']['total_time']-sp['CHANet']['total_time']-(d['GA']['total_time']-d['CHANet']['total_time']),
            'delta_cluster_total_s':cl['GA']['total_time']-cl['CHANet']['total_time']-(d['GA']['total_time']-d['CHANet']['total_time'])})
    for name,data in (('table1_overall.csv',t1),('table2_sources.csv',t2),('table3_behavior.csv',t3),('initialization.csv',initrows),('delta_questions.csv',qrows)):
        with open(EXP/name,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    # plots
    scenes=['S1','S2','S3']
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),sharey=True)
    for ax,m in zip(axes,('S0M1','S0M2')):
        x=np.arange(3); w=.35
        for i,sol in enumerate(('GA','CHANet')):
            vals=[runs[f'{m}_{s}'][sol]['time']['extra'] for s in scenes]; ax.bar(x+(i-.5)*w,vals,w,label=labels[sol],color=COLS[sol])
        ax.set_xticks(x); ax.set_xticklabels(['dense','sparse','two-cluster']); ax.set_title(f'{m} — T_extra'); ax.grid(axis='y',alpha=.25)
    axes[0].set_ylabel('total time minus straight-spray time (s)'); axes[0].legend(); fig.tight_layout(); fig.savefig(P/'extra_time_comparison.png',dpi=200,bbox_inches='tight'); fig.savefig(P/'extra_time_comparison.svg',bbox_inches='tight'); plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(14,7),sharex=True)
    for row,m in zip(axes,('S0M1','S0M2')):
        for ax,s in zip(row,scenes):
            g=runs[f'{m}_{s}']['GA']; c=runs[f'{m}_{s}']['CHANet']
            comps=['departure','inter_field','same_field','intra_connector','return','maneuver']
            vals=[]
            for k in comps:
                vals.append((g['distance'][k]-c['distance'][k])/8 if k in g['distance'] else g['time']['maneuver']-c['time']['maneuver'])
            vals.append(g['time']['extra']-c['time']['extra'])
            ax.bar(range(7),vals,color=[CCOL[k] for k in comps]+['#2e8b57']); ax.axhline(0,color='k',lw=.7); ax.set_xticks(range(7)); ax.set_xticklabels([k.replace('_',' ') for k in comps]+['total'],rotation=35,ha='right',fontsize=7); ax.set_title(f'{m} {s}'); ax.grid(axis='y',alpha=.2)
    axes[0,0].set_ylabel('saving (s), positive = CHANet lower'); fig.tight_layout(); fig.savefig(P/'component_savings.png',dpi=200,bbox_inches='tight'); fig.savefig(P/'component_savings.svg',bbox_inches='tight'); plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(14,7))
    for row,m in zip(axes,('S0M1','S0M2')):
        for ax,s in zip(row,scenes):
            g=runs[f'{m}_{s}']['GA']; gd=json.load(open(EXP/'raw'/f'{m}_{s}_GA.json'))['result']; hist=gd['history']; xs=[h['evaluation'] for h in hist if h.get('best') is not None]; ys=[h['best'] for h in hist if h.get('best') is not None]
            ax.plot(xs,ys,marker='o',ms=2,color='#333333'); ax.axhline(runs[f'{m}_{s}']['CHANet']['total_time'],color='#2e8b57',ls='--',label='CHANet total')
            ax.set_title(f'{m} {s}'); ax.set_xlabel('candidate evaluation'); ax.set_ylabel('best complete total (s)'); ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7); fig.tight_layout(); fig.savefig(P/'ga_history.png',dpi=200,bbox_inches='tight'); fig.savefig(P/'ga_history.svg',bbox_inches='tight'); plt.close(fig)
    # One real trajectory comparison (map2 cluster): true segments, no invented routes.
    sc='S0M2_S3'; fig,axes=plt.subplots(1,2,figsize=(13,5.8)); ext=[]
    for ax,sol in zip(axes,('GA','CHANet')):
        envx=geom['maps']['S0M2']['scenes']; lab=None
        for s in envx:
            if s['scene_name']=='S3': lab=s['cluster_labels']
        # fields
        snap=EXP/'geometry'/'S0M2'/'S0M2_S3.pkl'; import pickle
        env=pickle.loads(snap.read_bytes())
        for f in env.fields:
            xs,ys=f.xy_polygon.exterior.xy; ax.fill(xs,ys,color='#d9e8d0',edgecolor='#555',lw=.5); ax.text(f.centroid[0],f.centroid[1],str(f.field_id).split('-')[-1],ha='center',va='center',fontsize=6)
        dx,dy=env.depot.get_position(); ax.plot(dx,dy,'*',color='black',ms=12)
        segs=runs[sc][sol]['segments']; cc={'spray':'#2ca02c','departure':'#1f4e9c','inter_field':'#1f4e9c','same_field':'#9467bd','return':'#d62728','intra_connector':'#888888'}
        for s in segs:
            if not s.get('points') or len(s['points'])<2 or s['distance']<=1e-8: continue
            pts=np.array([tuple(p) for p in s['points']]); ax.plot(pts[:,0],pts[:,1],color=cc.get(s['kind'],'k'),lw=1.1 if s['kind'] in ('spray','return') else .8,alpha=.75)
        ax.set_aspect('equal'); ax.set_title(f"{sol}: {'%.1f'%runs[sc][sol]['total_time']} s total, {'%.1f'%runs[sc][sol]['time']['extra']} s extra")
        ax.grid(alpha=.15); ext.append(ax.axis())
    xs=[]; ys=[]
    env0=pickle.loads((EXP/'geometry'/'S0M2'/'S0M2_S3.pkl').read_bytes())
    for f in env0.fields:
        bb=f.xy_polygon.bounds; xs += [bb[0],bb[2]]; ys += [bb[1],bb[3]]
    dx0,dy0=env0.depot.get_position(); xs.append(dx0); ys.append(dy0)
    for ax in axes: ax.set_xlim(min(xs)-50,max(xs)+50); ax.set_ylim(min(ys)-80,max(ys)+80); ax.set_aspect('equal')
    axes[0].set_ylabel('y (m)'); axes[0].set_xlabel('x (m)'); axes[1].set_xlabel('x (m)')
    axes[1].legend(handles=[Patch(color='#2ca02c',label='spray'),Patch(color='#1f4e9c',label='departure/inter-field'),Patch(color='#d62728',label='return'),Patch(color='#9467bd',label='same-field re-entry'),Patch(color='#888888',label='intra connector')],fontsize=6)
    fig.suptitle('S0M2 S3 true execution traces (no invented routes)'); fig.tight_layout(); fig.savefig(P/'trajectory_comparison.png',dpi=200,bbox_inches='tight'); fig.savefig(P/'trajectory_comparison.svg',bbox_inches='tight'); plt.close(fig)
    # summary JSON
    summary={'geometry_rows':geomrows,'table1':t1,'table2':t2,'table3':t3,'initialization':initrows,'deltas':qrows,'search_wall_formal_seconds':raw.get('wall_seconds'),
             'formal_ga_searches':6,'formal_chanet_episodes':6}
    (EXP/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    print(json.dumps({'table1':t1,'deltas':qrows},indent=2)[:12000])
if __name__=='__main__': main()
