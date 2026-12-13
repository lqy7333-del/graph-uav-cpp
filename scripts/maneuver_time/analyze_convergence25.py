"""Analysis/export/plot for the capacity-25 convergence-stopped experiment."""
import csv,gzip,hashlib,json,statistics
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/framework/convergence25/results')
M2=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/framework/m2_payload/report/m2_cells.csv')
OUT=Path('docs/framework_convergence25'); OUT.mkdir(parents=True,exist_ok=True)
METHODS=('cc','divide_then_plan','plan_then_divide'); LAB={'cc':'CC','divide_then_plan':'D→P','plan_then_divide':'P→D'}
COL={'cc':'#333333','divide_then_plan':'#1f4e9c','plan_then_divide':'#2e8b57'}
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
rows=[]; genrows=[]; histrows=[]; errors=[]
for f in sorted(BASE.glob('instance_*.json')):
 d=json.loads(f.read_text()); s=d['summary']; r=d['result']
 if d.get('result') is None: errors.append({'issue':'missing full result','file':f.name}); continue
 B=[float(x) for x in r['best_by_generation']]; conv=r.get('convergence') or {}
 if not r.get('best') or not r['best'].get('completed'): errors.append({'issue':'no complete incumbent','file':f.name})
 if not conv.get('stopped'): errors.append({'issue':'not convergence-stopped','file':f.name})
 if len(B)-1!=int(r['outer_generations_completed']): errors.append({'issue':'B/generation mismatch','file':f.name})
 if abs(B[-1]-float(r['best']['cost']))>1e-6: errors.append({'issue':'B final vs incumbent','file':f.name})
 if abs(float(s['wall_error']))>1e-9: errors.append({'issue':'replay error','file':f.name})
 if abs(float(s['convergence']['generation'])-float(r['outer_generations_completed']))>0: errors.append({'issue':'conv gen mismatch','file':f.name})
 for g,b in enumerate(B):
  rec=r['outer_records'][g] if g < len(r['outer_records']) else {}
  genrows.append({'instance_id':s['instance_id'],'num_fields':10,'payload_capacity':25.0,'method':s['method'],'search_seed':42,'generation':g,'best_so_far_s':b,
   'population_size':rec.get('population_size'),'attempted':rec.get('attempted'),'completed_quotas':rec.get('completed_quotas'),
   'produced_children':rec.get('produced_children'),'distinct_chromosomes':rec.get('distinct_chromosomes')})
 for h in r['history']:
  histrows.append({'instance_id':s['instance_id'],'num_fields':10,'payload_capacity':25.0,'method':s['method'],'search_seed':42,
   'evaluation':h['evaluation'],'completed':bool(h['completed']),'candidate_time_s':h.get('cost') if h['completed'] else None,'best_so_far_s':h.get('best')})
 rows.append({'instance_id':s['instance_id'],'seed':s['seed'],'num_fields':10,'payload_capacity':25.0,'method':s['method'],'search_seed':42,
  'termination':s['termination'],'convergence_generation':conv.get('generation'),'window_start':conv.get('window_start'),'window_improvement':conv.get('improvement'),
  'evaluations':s['evaluations'],'history_rows':len(r['history']),'initial_b0_s':B[0] if B else None,'final_best_s':float(r['best']['cost']),
  'search_wall_seconds':s['search_seconds'],'replay_wall_error':s['wall_error'],'source_file':f'convergence25/results/{f.name}',
  'outer_generations_attempted':s['outer_generations_attempted'],'distinct_last_generation':r['outer_records'][-1].get('distinct_chromosomes') if r.get('outer_records') else None,
  'history_type':'full_candidate','method_label':{'cc':'新提出的路径规划框架（CC）','divide_then_plan':'先划分再规划（D→P）','plan_then_divide':'先规划再划分（P→D）'}[s['method']]})
keys=[(r['instance_id'],r['payload_capacity'],r['method'],r['search_seed']) for r in rows]
if len(rows)!=60 or len(set(keys))!=60: errors.append({'issue':'run count/key','n':len(rows),'unique':len(set(keys))})
# M2 pairing
m2={}
for r in csv.DictReader(open(M2)):
 if float(r['capacity'])==25.0: m2[(r['map_id'],r['method'])]=float(r['cost'])
for r in rows:
 r['m2_budget_end_s']=m2.get((r['instance_id'],r['method']))
 r['extended_saving_s']=None if r['m2_budget_end_s'] is None else r['m2_budget_end_s']-r['final_best_s']
# write
for name,data in (('runs.csv',rows),('generation_history.csv',genrows)):
 with open(OUT/name,'w',newline='') as fh:
  w=csv.DictWriter(fh,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
with gzip.open(OUT/'evaluation_history.csv.gz','wt',newline='') as fh:
 w=csv.DictWriter(fh,fieldnames=list(histrows[0])); w.writeheader(); w.writerows(histrows)
# stats
stats={'runs':len(rows),'errors':errors,'by_method':{},'endpoint_differences':{},'extended_savings':{},'common':{'capacity':25.0,'maps':20}}
for m in METHODS:
 xs=[r for r in rows if r['method']==m]; gens=[r['convergence_generation'] for r in xs]; evs=[r['evaluations'] for r in xs]; walls=[r['search_wall_seconds'] for r in xs]; saves=[r['extended_saving_s'] for r in xs if r['extended_saving_s'] is not None]
 stats['by_method'][m]={'n':len(xs),'converged':sum(r['termination']=='convergence_plateau' for r in xs),
  'generations_median':statistics.median(gens),'generations_min':min(gens),'generations_max':max(gens),
  'evaluations_median':statistics.median(evs),'evaluations_min':min(evs),'evaluations_max':max(evs),
  'search_wall_median':statistics.median(walls),'search_wall_min':min(walls),'search_wall_max':max(walls),
  'final_mean':statistics.mean(r['final_best_s'] for r in xs),'m2_mean':statistics.mean(r['m2_budget_end_s'] for r in xs),
  'extended_saving_mean':statistics.mean(saves)}
by={(r['instance_id'],r['method']):r for r in rows}
def boot(v):
 rng=np.random.default_rng(20261213); a=np.asarray(v,float); return np.asarray([np.mean(rng.choice(a,len(a),replace=True)) for _ in range(10000)])
for other in ('divide_then_plan','plan_then_divide'):
 diffs=[]; wins=ties=losses=0
 for s in sorted({r['instance_id'] for r in rows}):
  d=by[(s,other)]['final_best_s']-by[(s,'cc')]['final_best_s']; diffs.append(d)
  if d>1e-6: wins+=1
  elif d<-1e-6: losses+=1
  else: ties+=1
 a=np.asarray(diffs); b=boot(a); stats['endpoint_differences'][other]={'mean':float(a.mean()),'median':float(np.median(a)),'ci95':[float(np.percentile(b,2.5)),float(np.percentile(b,97.5))],
  'wins_other_slower':wins,'ties':ties,'losses_other_faster':losses,'per_map':[{'instance_id':s,'diff':d} for s,d in zip(sorted({r['instance_id'] for r in rows}),diffs)]}
# plot fixed 20-map mean, hold at each run's final after convergence
seeds=sorted({r['instance_id'] for r in rows}); curves={}
for m in METHODS:
 maxgen=max(by[(s,m)]['convergence_generation'] for s in seeds); ys=[]
 for g in range(maxgen+1):
  vals=[]
  for s in seeds:
   r=by[(s,m)]; B=json.load(open(BASE/Path(r['source_file']).name))['result']['best_by_generation']
   vals.append(B[g] if g<len(B) else B[-1])
  ys.append(statistics.mean(vals))
 curves[m]=ys
 stats['by_method'][m]['last_plot_generation']=len(curves[m])-1
fig,ax=plt.subplots(figsize=(8.2,5.2))
for m in METHODS:
 xs=list(range(len(curves[m]))); ax.plot(xs,curves[m],color=COL[m],lw=2,label=LAB[m]); ax.scatter([xs[-1]],[curves[m][-1]],color=COL[m],s=28,zorder=3)
 ax.annotate(f"{curves[m][-1]:.1f}s @ g{xs[-1]}",(xs[-1],curves[m][-1]),textcoords='offset points',xytext=(6,6 if m!='divide_then_plan' else -14),fontsize=8,color=COL[m])
ax.set_xlabel('completed outer generation (initial population = g0)'); ax.set_ylabel('mean best complete mission time over 20 maps (s)')
ax.set_title('Convergence-stopped GA, payload capacity 25')
ax.grid(alpha=.25); ax.legend(); fig.text(.01,.01,'After a map reaches its own stop, its final value is held for the fixed 20-map mean. Curves end at the last map convergence for each method.',fontsize=7)
fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig(OUT/'convergence25.png',dpi=220,bbox_inches='tight'); fig.savefig(OUT/'convergence25.pdf',bbox_inches='tight'); plt.close(fig)
stats['all_converged']=sum(r['termination']=='convergence_plateau' for r in rows); stats['history_rows_total']=len(histrows); stats['generation_rows_total']=len(genrows); stats['max_history_replay_error']=max(r['replay_wall_error'] for r in rows); stats['extended_savings']={m:stats['by_method'][m]['extended_saving_mean'] for m in METHODS}; stats['m2_endpoint_differences']={m:statistics.mean(by[(s,m)]['m2_budget_end_s']-by[(s,'cc')]['m2_budget_end_s'] for s in seeds) for m in ('divide_then_plan','plan_then_divide')}; stats['output_files']={'evaluation_history.csv.gz':sha(OUT/'evaluation_history.csv.gz'),'runs.csv':sha(OUT/'runs.csv'),'generation_history.csv':sha(OUT/'generation_history.csv'),'convergence25.png':sha(OUT/'convergence25.png'),'convergence25.pdf':sha(OUT/'convergence25.pdf')}
(OUT/'validation.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False))
print(json.dumps(stats,indent=2)[:12000])
