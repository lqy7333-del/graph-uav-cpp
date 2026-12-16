"""S1 representative true-path figures, selected from pre-frozen median rule."""
import csv,json,pickle,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,Patch
from scripts.maneuver_time.s0_classify import collect

D=Path('docs/solver_mechanism_s1'); P=D/'plots'; P.mkdir(exist_ok=True)
ROOT=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments'); NEST=ROOT/'nested_ga'
COL={'spray':'#2ca02c','departure':'#1f4e9c','inter_field':'#1f4e9c','same_field':'#9467bd','return':'#d62728','intra_connector':'#888888'}
LEG=[Patch(color='#2ca02c',label='spray'),Patch(color='#1f4e9c',label='departure/inter-field'),Patch(color='#d62728',label='return'),Patch(color='#9467bd',label='same-field re-entry'),Patch(color='#888888',label='entry/exit/scan connector')]

def add_arrows(ax,segs,step=1):
    for idx,s in enumerate(segs):
        if s['kind']=='spray' and idx%4: continue
        pts=s.get('points') or []
        if len(pts)<2 or s['distance']<25: continue
        # place one arrow near 60% of the polyline
        arr=np.array([tuple(p) for p in pts]); seglen=np.linalg.norm(np.diff(arr,axis=0),axis=1); tot=seglen.sum()
        if tot<=0: continue
        target=.6*tot; acc=0; p0=p1=None
        for i,l in enumerate(seglen):
            if acc+l>=target:
                f=(target-acc)/l if l>0 else 0; p0=arr[i]; p1=arr[i]+f*(arr[i+1]-arr[i]); break
            acc+=l
        if p0 is None: continue
        ax.add_patch(FancyArrowPatch(tuple(p0),tuple(p1),arrowstyle='-|>',mutation_scale=7,color=COL.get(s['kind'],'k'),lw=.8,alpha=.8))

def draw(ax,env,segs,visits,field_zoom,title):
    for f in env.fields:
        xs,ys=f.xy_polygon.exterior.xy; ax.fill(xs,ys,color='#eef3e8',edgecolor='#555',lw=.5)
        ax.text(f.centroid[0],f.centroid[1],str(f.field_id).split('-')[-1],ha='center',va='center',fontsize=6)
    dx,dy=env.depot.get_position(); ax.plot(dx,dy,'*',color='black',ms=12); ax.annotate(' depot',(dx,dy),textcoords='offset points',xytext=(5,-7),fontsize=7)
    for s in segs:
        if not s.get('points') or len(s['points'])<2: continue
        pts=np.array([tuple(p) for p in s['points']]); ax.plot(pts[:,0],pts[:,1],color=COL.get(s['kind'],'k'),lw=.8 if s['kind']=='spray' else .7,alpha=.75)
    add_arrows(ax,segs)
    # boundary markers on the selected field
    for v in visits:
        if v['field_id']==field_zoom:
            ax.plot(*v['entry_boundary_point'],marker='>',color='#006400',ms=4); ax.plot(*v['exit_boundary_point'],marker='<',color='#8b0000',ms=4)
    ax.set_aspect('equal'); ax.set_title(title); ax.grid(alpha=.15); ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
    # inset zoom of one field
    f=env.get_field(field_zoom); bb=f.xy_polygon.bounds; m=30
    ia=ax.inset_axes([0.56,0.56,0.40,0.40])
    for ff in env.fields:
        xs,ys=ff.xy_polygon.exterior.xy
        if ff.field_id==field_zoom: ia.fill(xs,ys,color='#e3efd8',edgecolor='#333',lw=.7)
    for s in segs:
        if not s.get('points') or len(s['points'])<2: continue
        pts=np.array([tuple(p) for p in s['points']]); ia.plot(pts[:,0],pts[:,1],color=COL.get(s['kind'],'k'),lw=.8,alpha=.85)
    for v in visits:
        if v['field_id']==field_zoom:
            ia.plot(*v['entry_boundary_point'],marker='>',color='#006400',ms=4); ia.plot(*v['exit_boundary_point'],marker='<',color='#8b0000',ms=4)
    ia.set_xlim(bb[0]-m,bb[2]+m); ia.set_ylim(bb[1]-m,bb[3]+m); ia.set_aspect('equal'); ia.set_xticks([]); ia.set_yticks([]); ia.set_title(f'field {field_zoom}',fontsize=6,pad=1)
    return bb,m

def main():
    reps=json.load(open(D/'representative_instances.json')); tr=json.load(open(D/'trace_results.json')); by={(r['num_fields'],r['instance_id'],r['solver']):r for r in tr}
    manifest={r['instance_id']:r for r in csv.DictReader(open(D/'data_manifest.csv'))}
    for scale in (10,15,20):
        iid=reps[str(scale)]['instance_id']; m=manifest[iid]; seed=int(m['seed']); d=NEST/f'independent{scale}'
        env=pickle.loads((d/'panel'/f'instance_{seed}.pkl').read_bytes()); ga=json.load(open(d/'runs'/f'instance_{seed}_ga_42.json')); acts=json.load(open(d/'controls/actions.json'))
        r_ga=by[(scale,iid,'GA_final')]; r_ch=by[(scale,iid,'CHANet_u1060')]
        # choose field with largest absolute exit-connector difference in this already-selected instance
        g={}; c={}
        for v in r_ga['visits_list']: g[v['field_id']]=g.get(v['field_id'],0)+v['exit_connector_distance']
        for v in r_ch['visits_list']: c[v['field_id']]=c.get(v['field_id'],0)+v['exit_connector_distance']
        field_zoom=min(env.fields,key=lambda f:(-abs(g.get(f.field_id,0)-c.get(f.field_id,0)),str(f.field_id))).field_id
        # replay stored actions for true segment geometry
        seg_ga=collect(pickle.loads((d/'panel'/f'instance_{seed}.pkl').read_bytes()),ga['best']['actions'],'keys',None)
        seg_ch=collect(pickle.loads((d/'panel'/f'instance_{seed}.pkl').read_bytes()),acts[f'{seed}/A10_u1060'],'objects',None)
        fig,axes=plt.subplots(1,2,figsize=(13,6))
        bbs=[]
        for ax,r,segs,title in ((axes[0],r_ga,seg_ga['segments'],f'GA: {r_ga["total_time"]:.1f} s total, {r_ga["time_A"]["extra"]:.1f} s extra'),(axes[1],r_ch,seg_ch['segments'],f'CHANet: {r_ch["total_time"]:.1f} s total, {r_ch["time_A"]["extra"]:.1f} s extra')):
            bbs.append(draw(ax,env,segs,r['visits_list'],field_zoom,title))
        # common extent including depot
        xs=[]; ys=[]
        for f in env.fields:
            bb=f.xy_polygon.bounds; xs += [bb[0],bb[2]]; ys += [bb[1],bb[3]]
        dx,dy=env.depot.get_position(); xs.append(dx); ys.append(dy)
        for ax in axes: ax.set_xlim(min(xs)-70,max(xs)+70); ax.set_ylim(min(ys)-90,max(ys)+90); ax.set_aspect('equal')
        axes[1].legend(handles=LEG,fontsize=6,loc='lower right')
        fig.suptitle(f'S1 {scale} fields — representative {iid} (exit-connector difference closest to median); zoom field {field_zoom}'); fig.tight_layout()
        stem=P/f'representative_paths_{scale}'; fig.savefig(stem.with_suffix('.png'),dpi=300,bbox_inches='tight'); fig.savefig(stem.with_suffix('.pdf'),bbox_inches='tight'); fig.savefig(stem.with_suffix('.svg'),bbox_inches='tight'); plt.close(fig)
        # segment data
        rows=[]
        for sol,segs in (('GA_final',seg_ga['segments']),('CHANet_u1060',seg_ch['segments'])):
            for s in segs: rows.append({'num_fields':scale,'instance_id':iid,'solver':sol,'step':s['step'],'field_id':s['field_id'],'kind':s['kind'],'distance_m':s['distance'],'points_json':json.dumps(s.get('points',[]))})
        with open(P/f'representative_paths_{scale}.csv','w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(scale,iid,field_zoom,reps[str(scale)])
if __name__=='__main__': main()
