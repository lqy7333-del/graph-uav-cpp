"""S3 representative true trajectory plot from archived replay coordinates."""
import gzip,json,math,statistics
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path('docs/scale_extension_s3'); EXP=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/nested_ga'); TR=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/nested_ga/scale_extension_s3/traces')
def load_json_gz(p):
 with gzip.open(p,'rt') as f: return json.load(f)
def main():
 rows=load_json_gz(D/'trace_results.json.gz'); by={(int(r['instance_seed']),r['solver']):r for r in rows}; seeds=sorted({int(r['instance_seed']) for r in rows if r['num_fields']==30})
 diffs=[]
 for s in seeds:
  g=by[(s,'GA_final')]; c=by[(s,'A10_u1060')]; diffs.append((g['return_time']-c['return_time'],s))
 vals=[x for x,_ in diffs]; med=float(np.median(vals)); diff,seed=min(diffs,key=lambda x:(abs(x[0]-med),x[1]))
 # Prefer a same-field visit pair with different exit choices and closest coverage.
 best=None
 for f in {v['field_id'] for v in by[(seed,'GA_final')]['visits_list']}:
  gv=[v for v in by[(seed,'GA_final')]['visits_list'] if v['field_id']==f]; cv=[v for v in by[(seed,'A10_u1060')]['visits_list'] if v['field_id']==f]
  for a in gv:
   for b in cv:
    if a['exit_boundary_id']==b['exit_boundary_id']: continue
    val=(abs(a['new_coverage_m2']-b['new_coverage_m2']),f,float(a['new_coverage_m2']+b['new_coverage_m2']))
    if best is None or val<best[0]: best=(val,f,a,b)
 if best is None:
  meta={'fields':30,'selected_seed':seed,'return_time_difference':diff,'median_return_time_difference':med,'same_field_different_exit_pair_found':False}
  (D/'representative_paths.json').write_text(json.dumps(meta,indent=2)); print('NO PAIR',meta); return
 _,field,a,b=best
 # Load archived records for the two solvers.
 R={}
 for label in ('GA_final','A10_u1060'): R[label]=load_json_gz(TR/label/f'instance_{seed}.json.gz')
 env=None
 import pickle
 env=pickle.loads((EXP/f'independent30/panel/instance_{seed}.pkl').read_bytes())
 fig,axes=plt.subplots(1,3,figsize=(22,7),gridspec_kw={'width_ratios':[2.1,1.2,1.2]})
 for ax,label,color in ((axes[0],'GA_final','#1f4e79'),(axes[0],'A10_u1060','#2e8b57'),(axes[1],'GA_final','#1f4e79'),(axes[1],'A10_u1060','#2e8b57')):
  # draw each solver's full route once in left, selected-field snippets in right
  pass
 for ax in axes:
  for f in env.fields:
   x,y=f.xy_polygon.exterior.xy; ax.plot(x,y,color='#999',lw=.4); ax.fill(x,y,color='#f4f4f4',alpha=.25)
  dx,dy=env.depot.get_position(); ax.plot(dx,dy,'*',color='black',ms=12)
  ax.set_aspect('equal'); ax.grid(alpha=.15)
 # routes: use final total_path from records + mission trajectory for return; select only relevant
 for label,color in (('GA_final','#1f4e79'),('A10_u1060','#2e8b57')):
  recs=R[label]['execution_records']; traj=R[label]['uav_trajectory']
  # left: trajectory polyline(s), plus all visit total_paths (records)
  for path in traj.values() if isinstance(traj,dict) else traj:
   xs=[q[0] for q in path]; ys=[q[1] for q in path]; axes[0].plot(xs,ys,color=color,lw=.7,alpha=.5)
  for rec in recs:
   tp=rec.get('total_path') or []
   if tp: axes[0].plot([q[0] for q in tp],[q[1] for q in tp],color=color,lw=.45,alpha=.55)
  # right: selected field records and entry/exit/cover strokes
  for rec in recs:
   if rec.get('field_id')!=field: continue
   for key in ('entry_transit_path','coverage_path','exit_transit_path','total_path'):
    path=rec.get(key) or []
    if path: axes[1].plot([q[0] for q in path],[q[1] for q in path],color=color,lw=1.2 if key=='total_path' else .7,alpha=.8)
   for key in ('coverage_strokes','scan_transit_paths'):
    for path in rec.get(key) or []:
     if path: axes[1].plot([q[0] for q in path],[q[1] for q in path],color=color,lw=.5,alpha=.6)
   for key,marker in (('entry_boundary_point','o'),('exit_boundary_point','X')):
    q=rec.get(key)
    if q: axes[1].plot(q[0],q[1],marker=marker,color=color,ms=6)
 # limits
 fld=env.get_field(field); x0,y0,x1,y1=fld.xy_polygon.bounds; pad=max(x1-x0,y1-y0)*.35
 axes[1].set_xlim(x0-pad,x1+pad); axes[1].set_ylim(y0-pad,y1+pad)
 # Final return leg for each solver (suffix of archived mission trajectory after last action exit).
 def final_return(label,color):
  traj=list(R[label]['uav_trajectory'].values())[0]
  rec=R[label]['execution_records'][-1]; q=rec['exit_boundary_point']; idx=0
  for i,p in enumerate(traj):
   if math.dist(p,q)<1e-6: idx=i
  seg=traj[idx:]
  axes[2].plot([p[0] for p in seg],[p[1] for p in seg],color=color,lw=1.6,alpha=.9)
  axes[2].plot(q[0],q[1],marker='X',color=color,ms=8)
 final_return('GA_final','#1f4e79'); final_return('A10_u1060','#2e8b57')
 dx,dy=env.depot.get_position(); axes[2].plot(dx,dy,'*',color='black',ms=14)
 # map bounds based on route/fields/depot (global)
 allxs=[]; allys=[]
 for f in env.fields:
  bb=f.xy_polygon.bounds; allxs += [bb[0],bb[2]]; allys += [bb[1],bb[3]]
 allxs += [dx]; allys += [dy]
 axes[0].set_xlim(min(allxs)-50,max(allxs)+50); axes[0].set_ylim(min(allys)-50,max(allys)+50)
 axes[0].set_title(f"30 fields seed {seed} — full route (GA blue, CHANet green)")
 axes[1].set_title(f"field {field} — local entry/exit/scan detail")
 axes[2].set_title('final return leg: last spray exit → depot')
 axes[1].set_xlabel('x (m)'); axes[0].set_ylabel('y (m)'); axes[2].set_xlabel('x (m)'); axes[2].set_ylabel('y (m)')
 from matplotlib.lines import Line2D
 axes[0].legend(handles=[Line2D([0],[0],color='#1f4e79',lw=1,label='GA'),Line2D([0],[0],color='#2e8b57',lw=1,label='CHANet A10 u1060')],loc='best',fontsize=8)
 axes[2].legend(handles=[Line2D([0],[0],color='#1f4e79',lw=1,label='GA return'),Line2D([0],[0],color='#2e8b57',lw=1,label='CHANet return')],loc='best',fontsize=8)
 meta={'fields':30,'selected_seed':seed,'return_time_difference':diff,'median_return_time_difference':med,'same_field_different_exit_pair_found':True,'field_id':field,'GA_exit_boundary':a['exit_boundary_id'],'CHANet_exit_boundary':b['exit_boundary_id'],'GA_coverage_m2':a['new_coverage_m2'],'CHANet_coverage_m2':b['new_coverage_m2'],'GA_step':a['step_id'],'CHANet_step':b['step_id'],'selection':'seed closest to median GA-CHANet return-time difference; within that instance, same-field pair with different exit IDs and closest visit coverage'}
 (D/'representative_paths.json').write_text(json.dumps(meta,indent=2))
 fig.tight_layout(); fig.savefig(D/'plots/fig8_representative_paths_30.png',dpi=300,bbox_inches='tight'); fig.savefig(D/'plots/fig8_representative_paths_30.pdf',bbox_inches='tight'); plt.close(fig)
 print(json.dumps(meta,indent=2))
if __name__=='__main__': main()
