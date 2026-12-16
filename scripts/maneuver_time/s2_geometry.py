"""S2 geometry-only G0/G1 generation, G1 filters and pre-run matching."""
import copy,csv,hashlib,itertools,json,math,pickle,statistics,time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from pathlib import Path
from coverage_env.env.instance_generator import InstanceGenerator
from coverage_env.rl.trainer.episode import instance_fingerprint

ROOT=Path('/home/ps/Desktop/Graph_planning/graph-uav-episode-10fields')
EXP=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/spatial_screen_s2')
CFG0=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/nested_ga/independent20/panel/resolved_config.json')
G0_BASE=2200000; G1_BASE=2300000; G1_MAX=500
COL={'small':'#4c72b0','medium':'#55a868','large':'#c44e52'}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def bounds(env,cfg):
 tr=env.fields[0].coordinate_transformer; w=cfg['environment']['workspace']; pts=[tr.to_xy(lat,lon) for lat in (w['min_lat'],w['max_lat']) for lon in (w['min_lon'],w['max_lon'])]; xs=[p[0] for p in pts]; ys=[p[1] for p in pts]; return min(xs),min(ys),max(xs),max(ys)

def metrics(env,cfg,workspace):
 fs=env.fields; n=len(fs); areas=[f.area for f in fs]
 nnb=[min(f.xy_polygon.distance(fs[j].xy_polygon) for j in range(n) if j!=i) for i,f in enumerate(fs)]
 nnc=[min(math.dist(f.centroid,fs[j].centroid) for j in range(n) if j!=i) for i,f in enumerate(fs)]
 aspects=[]; comps=[]; directions=[]
 for f in fs:
  rr=f.xy_polygon.minimum_rotated_rectangle; co=list(rr.exterior.coords); lens=[math.dist(co[k],co[k+1]) for k in range(len(co)-1)]; aspects.append(max(lens)/min(lens)); comps.append(4*math.pi*f.area/(f.perimeter**2)); directions.append(f.orientation)
 task=sum(p.point_area for f in fs for p in f.grid_points); pl=math.ceil(task*0.003/50)
 small=sum(5000<=a<=8000 for a in areas); med=sum(8000<a<=14000 for a in areas); large=sum(14000<=a<=20000 for a in areas)
 overlaps=[]; outside=[]
 for i in range(n):
  if not fs[i].xy_polygon.is_valid or fs[i].xy_polygon.area<=0: overlaps.append([fs[i].field_id,'invalid'])
  for j in range(i+1,n):
   if fs[i].xy_polygon.intersection(fs[j].xy_polygon).area>1e-6: overlaps.append([fs[i].field_id,fs[j].field_id])
  x0,y0,x1,y1=fs[i].xy_polygon.bounds
  if x0<workspace[0]-1e-6 or y0<workspace[1]-1e-6 or x1>workspace[2]+1e-6 or y1>workspace[3]+1e-6: outside.append(fs[i].field_id)
 env.reset(); acts=env.get_action_candidates(); mask=env.get_action_mask(acts); feas={a.field_id for a,ok in zip(acts,mask) if bool(ok)}
 depmin=min(env.depot.distance_to_field(f) for f in fs); depavg=statistics.mean(math.dist(env.depot.get_position(),f.centroid) for f in fs)
 return {'field_area_total_m2':sum(areas),'task_discrete_coverage_m2':task,'payload_min_frames':pl,'mean_nn_boundary_m':statistics.mean(nnb),'mean_nn_centroid_m':statistics.mean(nnc),
   'nn_within20_fraction':sum(d<=20 for d in nnb)/n,'field_area_cv':statistics.pstdev(areas)/statistics.mean(areas),'small_count':small,'medium_count':med,'large_count':large,
   'max_task_field_m2':max(sum(p.point_area for p in f.grid_points) for f in fs),'small_task_fields':sum(sum(p.point_area for p in f.grid_points)<0.5*50/0.003 for f in fs),
   'mean_aspect':statistics.mean(aspects),'max_aspect':max(aspects),'fields_aspect_gt1_8':sum(a>1.8 for a in aspects),'mean_compactness':statistics.mean(comps),
   'min_aspect':min(aspects),'depot_nearest_boundary_m':depmin,'depot_mean_centroid_m':depavg,'initial_feasible_fields':len(feas),'initial_all_feasible':len(feas)==n,
   'field_count':n,'overlaps':overlaps,'outside_workspace':outside,'area_bounds_ok':all(5000<=a<=20000 for a in areas),'valid_shape':all(f.xy_polygon.is_valid and f.xy_polygon.area>0 for f in fs),
   'field_areas':areas,'field_ids':[f.field_id for f in fs],'depot_position':list(env.depot.get_position()),'geometry_fingerprint':instance_fingerprint(env)}

def g1_pass(m):
 return (m['field_count']==20 and m['valid_shape'] and m['area_bounds_ok'] and not m['overlaps'] and not m['outside_workspace'] and m['initial_all_feasible']
   and 8<=m['mean_nn_boundary_m']<=15 and m['nn_within20_fraction']>=0.8
   and 75<=m['depot_nearest_boundary_m']<=125 and 4<=m['small_count']<=8 and 6<=m['medium_count']<=10 and 4<=m['large_count']<=8
   and m['field_area_cv']>=0.30 and m['max_task_field_m2']>16667 and m['small_task_fields']>=2 and 12<=m['payload_min_frames']<=17)

def main():
 EXP.mkdir(parents=True,exist_ok=True); start=time.time(); cfg0=json.loads(CFG0.read_text()); cfg1=copy.deepcopy(cfg0); cfg1['field_generator']['layout']['depot_offset_m']={'min':75.0,'max':125.0}
 # seed collision check
 prior=set(); hits=[]
 for p in Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments').rglob('manifest.json'):
  try:
   d=json.loads(p.read_text()); ss={int(x['seed']) for x in d.get('instances',[]) if x.get('seed') is not None}; hits += [(str(p),s) for s in ss if 2200000<=s<2200200 or 2300000<=s<2300500]
  except Exception: pass
 # G0 first three valid seeds
 g0=[]; g0attempts=[]; seed=G0_BASE
 while len(g0)<3:
  try:
   env=InstanceGenerator(cfg0).generate(num_fields=20,seed=seed,randomize_each_reset=False,randomize_uav=False); workspace=bounds(env,cfg0); m=metrics(env,cfg0,workspace)
   ok=m['field_count']==20 and m['valid_shape'] and m['area_bounds_ok'] and not m['overlaps'] and not m['outside_workspace'] and m['initial_all_feasible']
   g0attempts.append({'seed':seed,'accepted':bool(ok),'failure':'' if ok else 'base geometry/action check'})
   if ok: g0.append((seed,env,cfg0,workspace,m))
  except Exception as exc: g0attempts.append({'seed':seed,'accepted':False,'failure':f'{type(exc).__name__}: {exc}'})
  seed+=1
  if seed>G0_BASE+200: raise RuntimeError('G0 seed budget exhausted')
 # G1 pool 500 candidates
 g1valid=[]; g1attempts=[]; reasons={}
 for seed in range(G1_BASE,G1_BASE+G1_MAX):
  rec={'seed':seed,'accepted':False,'failure':''}
  try:
   env=InstanceGenerator(cfg1).generate(num_fields=20,seed=seed,randomize_each_reset=False,randomize_uav=False); workspace=bounds(env,cfg1); m=metrics(env,cfg1,workspace)
   checks={'count':m['field_count']==20,'shape':m['valid_shape'],'area_bounds':m['area_bounds_ok'],'no_overlap':not m['overlaps'],'no_outside':not m['outside_workspace'],'initial_feasible':m['initial_all_feasible'],
     'compact_nn':8<=m['mean_nn_boundary_m']<=15,'compact_80':m['nn_within20_fraction']>=0.8,'depot':75<=m['depot_nearest_boundary_m']<=125,
     'area_mix':4<=m['small_count']<=8 and 6<=m['medium_count']<=10 and 4<=m['large_count']<=8,'cv':m['field_area_cv']>=0.30,
     'large_task':m['max_task_field_m2']>16667,'multi_small':m['small_task_fields']>=2,'payload_frames':12<=m['payload_min_frames']<=17}
   failed=[k for k,v in checks.items() if not v]
   rec['failed_checks']=failed; rec['accepted']=not failed; rec['metrics']=m
   if not failed: g1valid.append((seed,env,cfg1,workspace,m))
   else:
    for k in failed: reasons[k]=reasons.get(k,0)+1
  except Exception as exc: rec['failure']=f'{type(exc).__name__}: {exc}'; rec['failed_checks']=['generation']; reasons['generation']=reasons.get('generation',0)+1
  g1attempts.append(rec)
 # matching (5% first, uniform relax to 8% only if needed)
 def match_for(threshold):
  cands=[]; best=None
  for i,(s0,e0,c0,w0,m0) in enumerate(g0):
   opts=[]
   for j,(s1,e1,c1,w1,m1) in enumerate(g1valid):
    rel=abs(m1['task_discrete_coverage_m2']-m0['task_discrete_coverage_m2'])/m0['task_discrete_coverage_m2']
    if rel<=threshold and abs(m1['payload_min_frames']-m0['payload_min_frames'])<=1: opts.append((rel,j))
   cands.append(opts)
  for a in cands[0]:
   for b in cands[1]:
    if b[1]==a[1]: continue
    for c in cands[2]:
     if c[1] in (a[1],b[1]): continue
     val=(a[0]+b[0]+c[0],(g0[0][0],g1valid[a[1]][0]),(g0[1][0],g1valid[b[1]][0]),(g0[2][0],g1valid[c[1]][0]))
     if best is None or val<best: best=val
  return best,cands
 best,cands=match_for(0.05); threshold=.05
 if best is None: best,cands=match_for(0.08); threshold=.08
 if best is None: raise RuntimeError('No one-to-one G0/G1 match under 5%/8%')
 pairs=[]
 for i,(s0,g0seed) in enumerate([(g0[0][0],best[1][0])]): pass
 # best tuple stores mapping lists in order
 maps=[(g0[0],g1valid[[x[1] for x in cands[0] if False] if False else 0])]
 # Recover selected G1 indices directly
 selected=None
 for a in cands[0]:
  for b in cands[1]:
   if b[1]==a[1]: continue
   for c in cands[2]:
    if c[1] in (a[1],b[1]): continue
    val=(a[0]+b[0]+c[0],(g0[0][0],g1valid[a[1]][0]),(g0[1][0],g1valid[b[1]][0]),(g0[2][0],g1valid[c[1]][0]))
    if val==best: selected=(a[1],b[1],c[1])
 if selected is None: raise RuntimeError('matching reconstruction failed')
 # save
 out=EXP/'geometry'; out.mkdir(exist_ok=True); maps=[]
 for i,idx in enumerate(selected,1):
  seed,env,cfg,workspace,m=g1valid[idx]
  maps.append({'pair':i,'map':'G1','seed':seed,'env':env,'metrics':m,'workspace':workspace,'source':'G1'})
 for i,(seed,env,cfg,workspace,m) in enumerate(g0,1):
  maps.append({'pair':i,'map':'G0','seed':seed,'env':env,'metrics':m,'workspace':workspace,'source':'G0'})
 rows=[]; summary={'g0_seeds':[x[0] for x in g0],'g1_seed_range':[G1_BASE,G1_BASE+G1_MAX-1],'g1_valid_count':len(g1valid),'g1_rejection_reasons':reasons,'matching_threshold':threshold,
   'seed_collision_hits':hits,'geometry_seconds':None,'pairs':[], 'fields':[], 'notes':'G1 filters are geometry/action only; no solver run before selection.'}
 for mp in maps:
  path=out/f"S2_{mp['map']}_{mp['pair']}.pkl"; path.write_bytes(pickle.dumps(mp['env'],protocol=pickle.HIGHEST_PROTOCOL)); mp['snapshot']=str(path); mp['snapshot_sha256']=sha(path)
  rr={'map':mp['map'],'pair':mp['pair'],'seed':mp['seed'],'snapshot_sha256':mp['snapshot_sha256'],**{k:v for k,v in mp['metrics'].items() if k not in ('field_areas','field_ids')}}
  rows.append(rr)
 # pair mapping details
 for i in range(3):
  a=next(x for x in maps if x['map']=='G0' and x['pair']==i+1); b=next(x for x in maps if x['map']=='G1' and x['pair']==i+1)
  summary['pairs'].append({'pair':i+1,'G0_seed':a['seed'],'G1_seed':b['seed'],'task_G0':a['metrics']['task_discrete_coverage_m2'],'task_G1':b['metrics']['task_discrete_coverage_m2'],
    'rel_area_diff':abs(b['metrics']['task_discrete_coverage_m2']-a['metrics']['task_discrete_coverage_m2'])/a['metrics']['task_discrete_coverage_m2'],'payload_G0':a['metrics']['payload_min_frames'],'payload_G1':b['metrics']['payload_min_frames']})
 summary['geometry_seconds']=time.time()-start
 # geometry table
 with open(EXP/'geometry_table.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
 # plot 3x2
 fig,axes=plt.subplots(3,2,figsize=(13,15))
 for r in range(3):
  pair=[]; 
  for c,name in ((0,'G0'),(1,'G1')):
   mp=next(x for x in maps if x['map']==name and x['pair']==r+1); pair.append(mp)
  xs=[]; ys=[]
  for mp in pair:
   for f in mp['env'].fields:
    bb=f.xy_polygon.bounds; xs += [bb[0],bb[2]]; ys += [bb[1],bb[3]]
   dx,dy=mp['env'].depot.get_position(); xs.append(dx); ys.append(dy)
  for c,mp in enumerate(pair):
   ax=axes[r,c]; env=mp['env']
   for f in env.fields:
    a=f.area; cls='small' if a<=8000 else ('medium' if a<=14000 else 'large'); xs2,ys2=f.xy_polygon.exterior.xy; ax.fill(xs2,ys2,color=COL[cls],alpha=.65,edgecolor='black',lw=.5); ax.text(f.centroid[0],f.centroid[1],f"{str(f.field_id).split('-')[-1]}\n{a/1000:.1f}k",ha='center',va='center',fontsize=5)
   dx,dy=env.depot.get_position(); ax.plot(dx,dy,'*',color='black',ms=11); ax.annotate('depot',(dx,dy),textcoords='offset points',xytext=(4,-6),fontsize=7)
   ax.set_xlim(min(xs)-40,max(xs)+40); ax.set_ylim(min(ys)-40,max(ys)+40); ax.set_aspect('equal'); ax.set_title(f"{mp['map']} pair {r+1} — seed {mp['seed']} — task {mp['metrics']['task_discrete_coverage_m2']/1000:.1f}k m²")
   ax.grid(alpha=.15); ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
 axes[0,0].legend(handles=[Patch(color=COL['small'],label='5–8k m²'),Patch(color=COL['medium'],label='8–14k m²'),Patch(color=COL['large'],label='14–20k m²')],fontsize=6)
 fig.tight_layout(); fig.savefig(EXP/'plots'/'six_maps.png',dpi=300,bbox_inches='tight') if False else None
 (EXP/'plots').mkdir(exist_ok=True); fig.savefig(EXP/'plots'/'six_maps.png',dpi=300,bbox_inches='tight'); fig.savefig(EXP/'plots'/'six_maps.pdf',bbox_inches='tight'); plt.close(fig)
 (EXP/'geometry_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
 (EXP/'g1_pool.csv').write_text('') if False else None
 with open(EXP/'g1_pool.csv','w',newline='') as f:
  w=csv.writer(f); w.writerow(['seed','task_discrete_m2','payload_min_frames','mean_nn_boundary_m','field_area_cv','small','medium','large','depot_nearest_m','accepted'])
  for rec in g1attempts: w.writerow([rec['seed'],rec.get('metrics',{}).get('task_discrete_coverage_m2'),rec.get('metrics',{}).get('payload_min_frames'),rec.get('metrics',{}).get('mean_nn_boundary_m'),rec.get('metrics',{}).get('field_area_cv'),rec.get('metrics',{}).get('small_count'),rec.get('metrics',{}).get('medium_count'),rec.get('metrics',{}).get('large_count'),rec.get('metrics',{}).get('depot_nearest_boundary_m'),rec.get('accepted',False)])
 (EXP/'geometry_attempts.json').write_text(json.dumps({'g0':g0attempts,'g1':g1attempts},indent=2,ensure_ascii=False))
 print(json.dumps({k:v for k,v in summary.items() if k not in ('fields',)},indent=2)[:7000])
if __name__=='__main__': main()
