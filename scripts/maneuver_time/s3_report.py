"""Five-scale analysis for S3 (40 unavailable): stats, cost/return mechanism, budget, figures."""
import csv,gzip,json,math,pickle,statistics
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/home/ps/Desktop/Graph_planning/graph-uav-episode-10fields'); DOC=ROOT/'docs/scale_extension_s3'; EXP=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/nested_ga')
S1=ROOT/'docs/solver_mechanism_s1'; MAIN='A10_u1060'; MODELS=('GA_final','GA_initializer','A10_u1060','A10_u1200','A30_u1060','A30_u1200'); SCALES=(10,15,20,30); SPEED=8.0
D=DOC; D.mkdir(exist_ok=True); (D/'plots').mkdir(exist_ok=True)

def boot_ci(values,seed=20261216,B=10000):
 a=np.asarray(values,float); rng=np.random.default_rng(seed); return [float(x) for x in np.percentile([np.mean(rng.choice(a,len(a),replace=True)) for _ in range(B)],[2.5,97.5])]
def perm_p(values,seed=20261216,B=10000):
 a=np.asarray(values,float); obs=abs(float(np.mean(a))); rng=np.random.default_rng(seed); hits=0
 for _ in range(B):
  signs=rng.choice([-1.0,1.0],size=len(a),replace=True); hits+=abs(float(np.mean(a*signs)))>=obs-1e-12
 return (1+hits)/(B+1)
def paired(a,b,rel=True):
 pairs=[(float(x),float(y)) for x,y in zip(a,b) if x is not None and y is not None and math.isfinite(float(x)) and math.isfinite(float(y))]
 if not pairs: return {'n':0}
 aa=np.array([x for x,y in pairs]); bb=np.array([y for x,y in pairs]); dif=aa-bb
 return {'n':len(dif),'mean_a':float(aa.mean()),'mean_b':float(bb.mean()),'mean_diff':float(dif.mean()),'median_diff':float(np.median(dif)),'ci95':boot_ci(dif),'p_perm':perm_p(dif),'win':int((dif>1e-9).sum()),'tie':int((abs(dif)<=1e-9).sum()),'loss':int((dif<-1e-9).sum()),'relative_pct':float(dif.mean()/aa.mean()*100) if rel and abs(aa.mean())>1e-12 else None}
def pct(xs,p): return float(np.percentile(np.asarray(xs,float),p))
def return_metrics(r):
 sorties={}
 for v in r['visits_list']: sorties.setdefault(v['sortie_id'],[]).append(v)
 lasts=[vs[-1] for vs in sorties.values()]
 inter=[v for v in r['visits_list'] if v['pre_transfer_type']=='inter_field']; same=[v for v in r['visits_list'] if v['pre_transfer_type']=='same_field']; deps=[v for v in r['visits_list'] if v['pre_transfer_type']=='departure']
 return {'return_count':len(sorties),'return_same_boundary_ratio':sum(v['same_boundary'] for v in lasts)/len(lasts) if lasts else None,
  'return_same_coordinate_ratio':sum(v['same_coordinate'] for v in lasts)/len(lasts) if lasts else None,
  'last_spray_to_exit_distance':sum(v['exit_connector_distance'] for v in lasts),'last_spray_to_exit_time':sum(v['exit_connector_distance'] for v in lasts)/SPEED,
  'exit_to_base_distance':sum(v['return_distance'] for v in lasts),'exit_to_base_time':sum(v['return_distance'] for v in lasts)/SPEED,
  'avg_return_distance':sum(v['return_distance'] for v in lasts)/len(lasts) if lasts else None,'avg_return_basic_time':sum(v['return_distance'] for v in lasts)/len(lasts)/SPEED if lasts else None,
  'complete_return_per_return_distance':(sum(v['exit_connector_distance']+v['return_distance'] for v in lasts)/len(lasts)) if lasts else None,
  'complete_return_per_return_time':(sum(v['exit_connector_distance']+v['return_distance'] for v in lasts)/len(lasts)/SPEED) if lasts else None,
  'inter_field_count':len(inter),'inter_field_avg_distance':statistics.mean(v['pre_transfer_distance'] for v in inter) if inter else None,
  'same_field_count':len(same),'same_field_avg_distance':statistics.mean(v['pre_transfer_distance'] for v in same) if same else None,
  'departure_count':len(deps),'departure_avg_distance':statistics.mean(v['pre_transfer_distance'] for v in deps) if deps else None,
  'intra_field_connection_time':sum(v['entry_connector_distance']+v['scan_transit_distance']+v['exit_connector_distance'] for v in r['visits_list'])/SPEED}
def load_traces():
 s1=json.load(open(S1/'trace_results.json')); s3=json.load(gzip.open(D/'trace_results.json.gz','rt'))
 for r in s1:
  if r.get('solver')=='CHANet_u1060': r['solver']='A10_u1060'
  elif r.get('solver')=='CHANet_u1200': r['solver']='A10_u1200'
 for r in s1+s3:
  r['instance_id']=r.get('instance_id') or f"instance_{r.get('instance_seed')}"; r['return_metrics']=return_metrics(r); r['completed']=bool(r['completed'])
 return s1+s3
def run_summaries(scale):
 base=EXP/f'independent{scale}'; man=json.load(open(base/'panel/manifest.json')); seeds=[int(x['seed']) for x in man['instances']]
 rows=[]
 for seed in seeds:
  p=base/'runs'/f'instance_{seed}_ga_42.json'; d=json.load(open(p)); rows.append((seed,d))
 return rows
def controls_rows(scale):
 if scale==10: p=ROOT/'docs/nested_ga_independent10_seed42/controls_rows.csv'
 elif scale in (15,20): p=ROOT/f'docs/nested_ga_scale_results/independent{scale}_controls_rows.csv'
 else: p=EXP/f'independent{scale}/controls/rows.csv'
 rows=list(csv.DictReader(open(p))); return {(int(r['instance_seed']),r['model']):r for r in rows}
def main():
 traces=load_traces(); seeds={s:sorted({r['instance_id'] for r in traces if int(r['num_fields'])==s and r['solver']=='GA_final'}) for s in SCALES}
 energy={}
 ep=D/'energy_archive.csv'
 if ep.exists():
  for r in csv.DictReader(open(ep)): energy[(int(r['scale']),int(r['seed']),r['solver'])]=r
 for r in traces:
  s=int(r['num_fields']); seed=int(r['instance_id'].split('_')[-1]); key=(s,seed,r['solver'])
  if key in energy:
   r['last_field_depot_centroid_mean']=float(energy[key]['last_field_centroid_mean']) if energy[key]['last_field_centroid_mean'] not in ('','None') else None
   r['summary']['total_energy']=float(energy[key]['total_energy'])
 by={(int(r['num_fields']),r['instance_id'],r['solver']):r for r in traces}
 # scale summary main and model table
 ss=[]
 for s in SCALES:
  for sol in (MODELS if s==30 else ('GA_final','A10_u1060')):
   rs=[by[(s,i,sol)] for i in seeds[s]]; rets=[r['return_metrics'] for r in rs]; cmps=[]
   for r in rs:
    return_metrics_cache=r['return_metrics']
    cmps.append({'depot_to_spray':r['distance_B']['depot_to_spray']/SPEED,'between_fields_complete':r['distance_B']['between_fields_complete']/SPEED,'same_field_complete':r['distance_B']['same_field_complete']/SPEED,'scan_transit':r['distance_B']['scan_transit']/SPEED,
      'last_spray_to_exit':return_metrics_cache['last_spray_to_exit_time'],'exit_to_base':return_metrics_cache['exit_to_base_time'],'maneuver':r['time_A']['maneuver'],'service':r['time_A']['service'],'net':r['time_A']['extra']})
   ss.append({'num_fields':s,'solver':sol,'n':len(rs),'completed':sum(r['completed'] for r in rs),'mean_total_time':statistics.mean(r['total_time'] for r in rs),'mean_spray_time':statistics.mean(r['spray_distance']/SPEED for r in rs),
     'mean_T_extra':statistics.mean(r['time_A']['extra'] for r in rs),'mean_distance':statistics.mean(r['total_distance'] for r in rs),'mean_visits':statistics.mean(r['visits'] for r in rs),'mean_resupplies':statistics.mean(r['mid_resupplies'] for r in rs),'mean_returns':statistics.mean(q['return_count'] for q in rets),
     'mean_maneuver':statistics.mean(r['time_A']['maneuver'] for r in rs),'mean_service':statistics.mean(r['time_A']['service'] for r in rs),'mean_coverage':statistics.mean(float(r['summary'].get('coverage_ratio',0.0)) for r in rs),
     'mean_energy':statistics.mean(float(r['summary'].get('total_energy')) for r in rs) if s==30 else (statistics.mean(float(energy[(s,int(r['instance_id'].split('_')[-1]),sol)]['total_energy']) for r in rs) if any((s,int(r['instance_id'].split('_')[-1]),sol) in energy for r in rs) else None),
     'mean_return_same_boundary_ratio':statistics.mean(q['return_same_boundary_ratio'] for q in rets),'mean_return_same_coordinate_ratio':statistics.mean(q['return_same_coordinate_ratio'] for q in rets),
     'mean_avg_return_distance':statistics.mean(q['avg_return_distance'] for q in rets),'mean_avg_return_basic_time':statistics.mean(q['avg_return_basic_time'] for q in rets),
     'mean_complete_return_per_return_distance':statistics.mean(q['complete_return_per_return_distance'] for q in rets),'mean_complete_return_per_return_time':statistics.mean(q['complete_return_per_return_time'] for q in rets),
     'mean_last_field_centroid':statistics.mean(float(r['last_field_depot_centroid_mean']) for r in rs) if 'last_field_depot_centroid_mean' in rs[0] else (statistics.mean(float(energy[(s,int(r['instance_id'].split('_')[-1]),sol)]['last_field_centroid_mean']) for r in rs) if any((s,int(r['instance_id'].split('_')[-1]),sol) in energy for r in rs) else None),
     'mean_last_spray_to_exit':statistics.mean(q['last_spray_to_exit_time'] for q in rets),'mean_exit_to_base':statistics.mean(q['exit_to_base_time'] for q in rets),'mean_inter_field_count':statistics.mean(q['inter_field_count'] for q in rets),
     'mean_inter_field_avg_distance':statistics.mean(q['inter_field_avg_distance'] for q in rets if q['inter_field_avg_distance'] is not None) if any(q['inter_field_avg_distance'] is not None for q in rets) else None,
     'mean_same_field_count':statistics.mean(q['same_field_count'] for q in rets),'mean_intra_field_connection_time':statistics.mean(q['intra_field_connection_time'] for q in rets),
     **{('mean_'+k):statistics.mean(c[k] for c in cmps) for k in ('depot_to_spray','between_fields_complete','same_field_complete','scan_transit','last_spray_to_exit','exit_to_base','maneuver','service','net')}})
 with open(D/'scale_summary.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(ss[0])); w.writeheader(); w.writerows(ss)
 sby={(x['num_fields'],x['solver']):x for x in ss}
 # main comparisons and figures data
 mainrows=[]
 for s in SCALES:
  ga=[by[(s,i,'GA_final')] for i in seeds[s]]; ch=[by[(s,i,MAIN)] for i in seeds[s]]
  a=[r['time_A']['extra'] for r in ga]; b=[r['time_A']['extra'] for r in ch]; st=paired(a,b); st['num_fields']=s; st['metric']='T_extra'; st['comparison']='GA_final - A10_u1060'; st['p_holm']=min(1.0,st['p_perm']*2) if s==30 else None
  mainrows.append(st)
 # total time row
 for s in SCALES:
  ga=[by[(s,i,'GA_final')] for i in seeds[s]]; ch=[by[(s,i,MAIN)] for i in seeds[s]]; st=paired([r['total_time'] for r in ga],[r['total_time'] for r in ch]); st.update(num_fields=s,metric='total_time',comparison='GA_final - A10_u1060',p_holm=None); mainrows.append(st)
 # 30 auxiliary incl A30 and initializer
 aux=[]
 for base,cand in (('GA_final','A10_u1200'),('GA_final','A30_u1060'),('GA_final','A30_u1200'),('A10_u1060','A30_u1060'),('A10_u1200','A30_u1200'),('GA_initializer','GA_final')):
  for metric in ('T_extra','total_time'):
   a,b=[],[]
   for i in seeds[30]:
    a.append(by[(30,i,base)][metric if metric=='total_time' else 'time_A']['extra' if metric=='T_extra' else 'total_time'] if metric=='T_extra' else by[(30,i,base)]['total_time'])
    b.append(by[(30,i,cand)][metric if metric=='total_time' else 'time_A']['extra' if metric=='T_extra' else 'total_time'] if metric=='T_extra' else by[(30,i,cand)]['total_time'])
   st=paired(a,b); st.update(num_fields=30,metric=metric,comparison=f'{base} - {cand}',p_holm=None); aux.append(st)
 # return/exit/inter mechanism main by scale
 mech=[]
 for s in SCALES:
  ga=[by[(s,i,'GA_final')] for i in seeds[s]]; ch=[by[(s,i,MAIN)] for i in seeds[s]]
  for metric,getter in [('return_same_boundary_ratio',lambda r:r['return_metrics']['return_same_boundary_ratio']),('return_same_coordinate_ratio',lambda r:r['return_metrics']['return_same_coordinate_ratio']),
     ('avg_return_distance',lambda r:r['return_metrics']['avg_return_distance']),('avg_return_basic_time',lambda r:r['return_metrics']['avg_return_basic_time']),('last_field_centroid',lambda r:r.get('last_field_depot_centroid_mean',None)),
     ('last_spray_to_exit_time',lambda r:r['return_metrics']['last_spray_to_exit_time']),('exit_to_base_distance',lambda r:r['return_metrics']['exit_to_base_distance']),('inter_field_avg_distance',lambda r:r['return_metrics']['inter_field_avg_distance']),
     ('inter_field_count',lambda r:r['return_metrics']['inter_field_count']),('same_field_count',lambda r:r['return_metrics']['same_field_count']),('intra_field_connection_time',lambda r:r['return_metrics']['intra_field_connection_time'])]:
   a=[getter(r) for r in ga]; b=[getter(r) for r in ch]; st=paired(a,b,rel=False); st.update(num_fields=s,metric=metric,comparison='GA_final - A10_u1060'); mech.append(st)
 with open(D/'main_statistics.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(mainrows[0])); w.writeheader(); w.writerows(mainrows)
 with open(D/'auxiliary_statistics.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(aux[0])); w.writeheader(); w.writerows(aux)
 with open(D/'mechanism_statistics.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(mech[0])); w.writeheader(); w.writerows(mech)
 # GA budget and common evaluation
 budget=[]; histories={}
 for s in SCALES:
  rr=run_summaries(s); evals=[]; walls=0; outer=[]; fullq=[]; partq=[]; fall=[]; lastref=[]; initonly=0; noinitial=0; a10={i:by[(s,i,MAIN)]['time_A']['extra'] for i in seeds[s]}
  for seed,d in rr:
   evals.append(d['evaluations']); walls+=d['termination']=='wall_limit'; outer.append(d['outer_generations_completed']); fullq.append(sum(q['completed'] for q in d['inner_quotas'])); partq.append(sum(not q['completed'] for q in d['inner_quotas'])); fall.append(d['best'].get('fallback_steps',0)/max(1,d['best']['summary']['execution_count'])); lastref.append(max([h['evaluation'] for h in d['history'] if h.get('improved')],default=0));
   if d['outer_generations_completed']==0: initonly+=1
   if d['evaluations']<2: noinitial+=1
   histories.setdefault(s,[]).append((seed,d))
  budget.append({'num_fields':s,'n':len(rr),'wall_limit_count':walls,'wall_limit_rate':walls/len(rr),'eval_min':min(evals),'eval_mean':statistics.mean(evals),'eval_median':statistics.median(evals),'eval_max':max(evals),
   'outer_min':min(outer),'outer_mean':statistics.mean(outer),'outer_max':max(outer),'full_quota_mean':statistics.mean(fullq),'partial_quota_mean':statistics.mean(partq),'fallback_ratio_mean':statistics.mean(fall),
   'initial_generation_only_count':initonly,'no_initial_incumbent_count':noinitial,'last_refresh_eval_median':statistics.median(lastref),'last_refresh_eval_min':min(lastref),'last_refresh_eval_max':max(lastref),
   'candidate_seconds_mean':statistics.mean(d['search_seconds']/max(1,d['evaluations']) for _,d in rr)})
 common=[]
 for s in SCALES:
  a10={i:by[(s,i,MAIN)]['total_time'] for i in seeds[s]}
  mi=min(d['evaluations'] for _,d in histories[s]); vals=[]
  for seed,d in histories[s]:
   best=next((h['best'] for h in d['history'] if h['evaluation']==mi),None)
   if best is None: raise RuntimeError(f'missing history at {mi} {s} {seed}')
   vals.append(best-a10[f'instance_{seed}'])
  common.append({'num_fields':s,'common_evaluation':mi,'metric':'total_time','mean_GA_total_minus_CHANet_total':statistics.mean(vals),'n':len(vals)})
 with open(D/'ga_budget.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(budget[0])); w.writeheader(); w.writerows(budget)
 with open(D/'common_budget.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(common[0])); w.writeheader(); w.writerows(common)
 # Cross-scale common evaluation index and trend with stratified instance bootstrap.
 global_min=min(x['common_evaluation'] for x in common); cross=[]
 for s in SCALES:
  vals=[]; ga={}; a10={i:by[(s,i,MAIN)]['total_time'] for i in seeds[s]}
  for seed,d in histories[s]:
   h=next((h for h in d['history'] if h['evaluation']==global_min),None)
   if h is None: raise RuntimeError(f'missing global common history {s} {global_min} {seed}')
   vals.append(h['best']-a10[f'instance_{seed}'])
  cross.append({'global_common_evaluation':global_min,'num_fields':s,'mean_GA_total_minus_CHANet_total':statistics.mean(vals),'n':len(vals)})
 with open(D/'common_budget_cross_scale.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(cross[0])); w.writeheader(); w.writerows(cross)
 # Instance-level scale slope, stratified bootstrap within each scale.
 xs=[]; ys=[]; rys=[]; grouped={}
 for s in SCALES:
  ga=[by[(s,i,'GA_final')] for i in seeds[s]]; ch=[by[(s,i,MAIN)] for i in seeds[s]]
  for g,c in zip(ga,ch):
   d=g['time_A']['extra']-c['time_A']['extra']; xs.append(s); ys.append(d); rys.append(d/g['time_A']['extra']*100); grouped.setdefault(s,[]).append((s,d,d/g['time_A']['extra']*100))
 def slope(vals):
  xx=np.array([v[0] for v in vals],float); yy=np.array([v[1] for v in vals],float); return float(np.polyfit(xx,yy,1)[0])
 base_slope=slope(list(zip(xs,ys))); rel_slope=slope(list(zip(xs,rys)))
 rng=np.random.default_rng(20261216); boot_abs=[]; boot_rel=[]
 for _ in range(10000):
  smp=[]; rel=[]
  for s in SCALES:
   arr=grouped[s]; n=len(arr); idx=rng.integers(0,n,n)
   smp += [(arr[k][0],arr[k][1]) for k in idx]; rel += [(arr[k][0],arr[k][2]) for k in idx]
  boot_abs.append(slope(smp)); boot_rel.append(slope(rel))
 trend={'available_scales':list(SCALES),'n_instances':len(xs),'absolute_slope_seconds_per_field':base_slope,'absolute_ci95':[float(np.percentile(boot_abs,2.5)),float(np.percentile(boot_abs,97.5))],
        'relative_slope_percent_per_field':rel_slope,'relative_ci95':[float(np.percentile(boot_rel,2.5)),float(np.percentile(boot_rel,97.5))],'bootstrap':'stratified within scale, 10,000, seed 20261216','note':'10/15/20/30 are different maps; instance-level descriptive trend; 40 absent'}
 (D/'scale_trend.json').write_text(json.dumps(trend,indent=2,ensure_ascii=False))
 # Return-count equality by scale (main pair).
 equal_counts={}
 for s in SCALES:
  eq=sum(by[(s,i,'GA_final')]['return_metrics']['return_count']==by[(s,i,MAIN)]['return_metrics']['return_count'] for i in seeds[s]); equal_counts[str(s)]={'equal':eq,'n':len(seeds[s])}
 # runtime from archived rows and current controls
 runtimes=[]
 for s in SCALES:
  cr=controls_rows(s)
  if s==30:
   ch=[float(cr[(int(i.split('_')[-1]),MAIN)]['eval_wall_seconds']) for i in seeds[s]]; ga=[d['search_seconds'] for _,d in run_summaries(s)]; tr=[d['transitions'] for _,d in run_summaries(s)]; ev=[d['evaluations'] for _,d in run_summaries(s)]; vis=[by[(s,i,MAIN)]['visits'] for i in seeds[s]]
  else:
   ch=[float(cr[(int(i.split('_')[-1]),MAIN)]['eval_wall_seconds']) for i in seeds[s]]; rr=run_summaries(s); ga=[d['search_seconds'] for _,d in rr]; tr=[d['transitions'] for _,d in rr]; ev=[d['evaluations'] for _,d in rr]; vis=[by[(s,i,MAIN)]['visits'] for i in seeds[s]]
  runtimes.append({'num_fields':s,'GA_mean':statistics.mean(ga),'GA_median':statistics.median(ga),'GA_p90':pct(ga,90),'GA_p95':pct(ga,95),'GA_max':max(ga),'CHANet_mean':statistics.mean(ch),'CHANet_median':statistics.median(ch),'CHANet_p90':pct(ch,90),'CHANet_p95':pct(ch,95),'CHANet_max':max(ch),'ratio':statistics.mean(ga)/statistics.mean(ch),'GA_evals_mean':statistics.mean(ev),'GA_per_candidate':statistics.mean(ga)/statistics.mean(ev),'GA_per_decision':statistics.mean(ga)/statistics.mean(tr),'CHANet_per_decision':statistics.mean(ch)/statistics.mean(vis)})
 with open(D/'runtime.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(runtimes[0])); w.writeheader(); w.writerows(runtimes)
 # summaries and CSV for figures
 summary={'scales':SCALES,'models':['GA_final','A10_u1060','A10_u1200','A30_u1060','A30_u1200','GA_initializer'],'main':mainrows,'aux':aux,'mechanism':mech,'scale_summary':ss,'ga_budget':budget,'common_budget':common,'common_budget_cross_scale':cross,'scale_trend':trend,'return_count_equality':equal_counts,'runtime':runtimes,'constraints':{'40_fields':'not generated; 0/100 geometry candidates; no formal 40-field results'}}
 (D/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
 # Figure 1
 x=np.arange(5); gvals=[sby.get((s,'GA_final'),{}).get('mean_T_extra') for s in SCALES]+[None]; cvals=[sby.get((s,MAIN),{}).get('mean_T_extra') for s in SCALES]+[None]
 fig,ax=plt.subplots(figsize=(8,4.5)); ax.bar(x-.18,[v if v is not None else 0 for v in gvals],.36,label='GA'); ax.bar(x+.18,[v if v is not None else 0 for v in cvals],.36,label='CHANet A10 u1060'); ax.set_xticks(x); ax.set_xticklabels(['10','15','20','30','40\n(unavailable)']); ax.set_ylabel('T_extra (s)'); ax.set_title('Extra work time by field count'); ax.legend(); ax.grid(axis='y',alpha=.2); fig.tight_layout(); fig.savefig(D/'plots/fig1_extra_time.png',dpi=300,bbox_inches='tight'); fig.savefig(D/'plots/fig1_extra_time.pdf',bbox_inches='tight'); plt.close(fig)
 # Figure 2/3
 fig,ax=plt.subplots(figsize=(8,4.5)); vals=[next(x['mean_diff'] for x in mainrows if x['num_fields']==s and x['metric']=='T_extra') for s in SCALES]; cis=[next(x['ci95'] for x in mainrows if x['num_fields']==s and x['metric']=='T_extra') for s in SCALES]; ax.bar(x[:4],vals,.55); ax.errorbar(x[:4],vals,yerr=[[v-c[0] for v,c in zip(vals,cis)],[c[1]-v for v,c in zip(vals,cis)]],fmt='none',capsize=4); ax.axhline(0,color='k',lw=.8); ax.set_xticks(x); ax.set_xticklabels(['10','15','20','30','40\n(unavailable)']); ax.set_ylabel('GA - CHANet T_extra (s)'); ax.set_title('Net saving with instance-bootstrap 95% CI'); ax.grid(axis='y',alpha=.2); fig.tight_layout(); fig.savefig(D/'plots/fig2_savings_ci.png',dpi=300,bbox_inches='tight'); fig.savefig(D/'plots/fig2_savings_ci.pdf',bbox_inches='tight'); plt.close(fig)
 fig,ax=plt.subplots(figsize=(8,4.5)); rel=[next(x['relative_pct'] for x in mainrows if x['num_fields']==s and x['metric']=='T_extra') for s in SCALES]; ax.bar(x[:4],rel,.55); ax.axhline(0,color='k',lw=.8); ax.set_xticks(x); ax.set_xticklabels(['10','15','20','30','40\n(unavailable)']); ax.set_ylabel('relative improvement (%)'); ax.set_title('Relative T_extra improvement'); ax.grid(axis='y',alpha=.2); fig.tight_layout(); fig.savefig(D/'plots/fig3_improvement.png',dpi=300,bbox_inches='tight'); fig.savefig(D/'plots/fig3_improvement.pdf',bbox_inches='tight'); plt.close(fig)
 # Figure 4 runtime log
 fig,ax=plt.subplots(figsize=(8,4.5)); ax.plot(x[:4],[r['GA_mean'] for r in runtimes],marker='o',label='GA search'); ax.plot(x[:4],[r['CHANet_mean'] for r in runtimes],marker='o',label='CHANet A10 u1060'); ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels(['10','15','20','30','40\n(unavailable)']); ax.set_ylabel('seconds per instance'); ax.set_title('Online episode/search time'); ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(D/'plots/fig4_runtime.png',dpi=300,bbox_inches='tight'); fig.savefig(D/'plots/fig4_runtime.pdf',bbox_inches='tight'); plt.close(fig)
 # Figure 5 components
 comps=[('depot_to_spray','departure'),('between_fields_complete','between fields'),('same_field_complete','same field'),('scan_transit','scan'),('last_spray_to_exit','last spray→exit'),('exit_to_base','exit→base'),('maneuver','maneuver'),('net','net')]
 fig,ax=plt.subplots(figsize=(10,4.5)); w=.2; scaleidx=np.arange(len(comps));
 for j,s in enumerate(SCALES):
  vals=[]
  for k,_ in comps: vals.append(sby[(s,'GA_final')]['mean_'+k]-sby[(s,MAIN)]['mean_'+k])
  ax.bar(scaleidx+(j-1.5)*w,vals,w,label=str(s))
 ax.axhline(0,color='k',lw=.8); ax.set_xticks(scaleidx); ax.set_xticklabels([lab for _,lab in comps],rotation=25,ha='right'); ax.set_ylabel('GA - CHANet saving (s)'); ax.set_title('Cost-source savings by scale (positive = CHANet saves)'); ax.legend(ncol=4,fontsize=7); ax.grid(axis='y',alpha=.2); fig.tight_layout(); fig.savefig(D/'plots/fig5_cost_components.png',dpi=300,bbox_inches='tight'); fig.savefig(D/'plots/fig5_cost_components.pdf',bbox_inches='tight'); plt.close(fig)
 # Figure 6 return distance and same boundary
 fig,axes=plt.subplots(1,2,figsize=(11,4.2));
 for ax,key,title in ((axes[0],'mean_avg_return_distance','Mean return distance per sortie (m)'),(axes[1],'mean_return_same_boundary_ratio','Return entry/exit same boundary')):
  ax.plot(x[:4],[sby[(s,'GA_final')][key] for s in SCALES],marker='o',label='GA'); ax.plot(x[:4],[sby[(s,MAIN)][key] for s in SCALES],marker='o',label='CHANet'); ax.set_xticks(x); ax.set_xticklabels(['10','15','20','30','40\nNA']); ax.set_title(title); ax.grid(alpha=.2); ax.legend()
 fig.tight_layout(); fig.savefig(D/'plots/fig6_return.png',dpi=300,bbox_inches='tight'); fig.savefig(D/'plots/fig6_return.pdf',bbox_inches='tight'); plt.close(fig)
 # Figure 7 convergence 30
 fig,ax=plt.subplots(figsize=(9,4.5))
 for seed,d in histories[30]: ax.plot([h['evaluation'] for h in d['history']],[h['best'] for h in d['history']],lw=.7,alpha=.6)
 ax.set_xlabel('evaluation'); ax.set_ylabel('best complete total time (s)'); ax.set_title('30-field GA histories (40 unavailable)'); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(D/'plots/fig7_convergence.png',dpi=300,bbox_inches='tight'); fig.savefig(D/'plots/fig7_convergence.pdf',bbox_inches='tight'); plt.close(fig)
 # table1/2/3 CSV
 with open(D/'table1_quality.csv','w',newline='') as f:
  w=csv.writer(f); w.writerow(['fields','mean_returns','GA_T_extra','CHANet_T_extra','net_saving','improvement_pct','CI95_low','CI95_high'])
  for s in SCALES:
   st=next(x for x in mainrows if x['num_fields']==s and x['metric']=='T_extra'); w.writerow([s,sby[(s,'GA_final')]['mean_returns'],st['mean_a'],st['mean_b'],st['mean_diff'],st['relative_pct'],st['ci95'][0],st['ci95'][1]])
  w.writerow([40,'','','','','','',''])
 with open(D/'table2_efficiency.csv','w',newline='') as f:
  w=csv.writer(f); w.writerow(['fields','GA_online_s','CHANet_online_s','time_ratio','GA_evaluations','wall_limit_rate'])
  for s,r in zip(SCALES,runtimes): b=next(x for x in budget if x['num_fields']==s); w.writerow([s,r['GA_mean'],r['CHANet_mean'],r['ratio'],r['GA_evals_mean'],b['wall_limit_rate']])
  w.writerow([40,'','','','',''])
 # Quality metrics across available scales (main pair); 40 explicitly absent.
 qrows=[]
 for s in SCALES:
  ga=[by[(s,i,'GA_final')] for i in seeds[s]]; ch=[by[(s,i,MAIN)] for i in seeds[s]]; qg=sby[(s,'GA_final')]; qc=sby[(s,MAIN)]; st=next(x for x in mainrows if x['num_fields']==s and x['metric']=='T_extra')
  qrows.append({'fields':s,'GA_completed':sum(r['completed'] for r in ga),'CHANet_completed':sum(r['completed'] for r in ch),'GA_total_time':qg['mean_total_time'],'CHANet_total_time':qc['mean_total_time'],'GA_T_extra':qg['mean_T_extra'],'CHANet_T_extra':qc['mean_T_extra'],'net_saving':st['mean_diff'],'improvement_pct':st['relative_pct'],
   'GA_total_distance':qg['mean_distance'],'CHANet_total_distance':qc['mean_distance'],'GA_nonwork_distance':statistics.mean(r['summary']['time_nonwork_base']*SPEED for r in ga),'CHANet_nonwork_distance':statistics.mean(r['summary']['time_nonwork_base']*SPEED for r in ch),
   'GA_maneuver':qg['mean_maneuver'],'CHANet_maneuver':qc['mean_maneuver'],'GA_visits':qg['mean_visits'],'CHANet_visits':qc['mean_visits'],'GA_mid_resupplies':qg['mean_resupplies'],'CHANet_mid_resupplies':qc['mean_resupplies'],'GA_returns':qg['mean_returns'],'CHANet_returns':qc['mean_returns'],'GA_coverage':qg['mean_coverage'],'CHANet_coverage':qc['mean_coverage'],'GA_energy':qg['mean_energy'],'CHANet_energy':qc['mean_energy']})
 with open(D/'quality_metrics.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(qrows[0])); w.writeheader(); w.writerows(qrows)
 # Per-instance and cost-component tables for S3.
 perout=[]; pairedrows=[]; costrows=[]
 for i in seeds[30]:
  ga=by[(30,i,'GA_final')]; ch=by[(30,i,MAIN)]; rr=lambda sol: by[(30,i,sol)]
  perout.append({'instance_seed':int(i.split('_')[-1]),'GA_total':ga['total_time'],'GA_T_extra':ga['time_A']['extra'],'A10_total':ch['total_time'],'A10_T_extra':ch['time_A']['extra'],
    'saving':ga['time_A']['extra']-ch['time_A']['extra'],'improvement_pct':(ga['time_A']['extra']-ch['time_A']['extra'])/ga['time_A']['extra']*100,
    'GA_init_total':next(d for seed,d in histories[30] if f'instance_{seed}'==i)['baseline']['cost'],'GA_init_extra':next(d for seed,d in histories[30] if f'instance_{seed}'==i)['baseline']['cost']-next(d for seed,d in histories[30] if f'instance_{seed}'==i)['baseline']['summary']['time_work_base'],
    'A10_u1200_total':rr('A10_u1200')['total_time'],'A10_u1200_T_extra':rr('A10_u1200')['time_A']['extra'],'A30_u1060_total':rr('A30_u1060')['total_time'],'A30_u1060_T_extra':rr('A30_u1060')['time_A']['extra'],'A30_u1200_total':rr('A30_u1200')['total_time'],'A30_u1200_T_extra':rr('A30_u1200')['time_A']['extra'],
    'GA_returns':ga['return_metrics']['return_count'],'A10_returns':ch['return_metrics']['return_count'],'equal_return_count':ga['return_metrics']['return_count']==ch['return_metrics']['return_count'],
    'GA_avg_return_distance':ga['return_metrics']['avg_return_distance'],'A10_avg_return_distance':ch['return_metrics']['avg_return_distance'],'GA_complete_return_per_return':ga['return_metrics']['complete_return_per_return_distance'],'A10_complete_return_per_return':ch['return_metrics']['complete_return_per_return_distance'],
    'GA_return_same_boundary_ratio':ga['return_metrics']['return_same_boundary_ratio'],'A10_return_same_boundary_ratio':ch['return_metrics']['return_same_boundary_ratio'],'GA_same_boundary_ratio_all':ga['same_ratio_all'],'A10_same_boundary_ratio_all':ch['same_ratio_all'],
    'GA_T_extra':ga['time_A']['extra'],'A10_T_extra':ch['time_A']['extra']})
  pairedrows.append({'instance_seed':int(i.split('_')[-1]),'GA_T_extra':ga['time_A']['extra'],'CHANet_T_extra':ch['time_A']['extra'],'saving':ga['time_A']['extra']-ch['time_A']['extra'],'improvement_pct':(ga['time_A']['extra']-ch['time_A']['extra'])/ga['time_A']['extra']*100,'GA_total':ga['total_time'],'CHANet_total':ch['total_time'],'total_saving':ga['total_time']-ch['total_time']})
 for i in seeds[30]:
  for sol in ('GA_final','GA_initializer','A10_u1060','A10_u1200','A30_u1060','A30_u1200'):
   r=by[(30,i,sol)]; rm=r['return_metrics']; costrows.append({'instance_seed':int(i.split('_')[-1]),'solver':sol,'depot_to_spray':r['distance_B']['depot_to_spray']/SPEED,'between_fields_complete':r['distance_B']['between_fields_complete']/SPEED,'same_field_complete':r['distance_B']['same_field_complete']/SPEED,'scan_transit':r['distance_B']['scan_transit']/SPEED,'last_spray_to_exit':rm['last_spray_to_exit_time'],'exit_to_base':rm['exit_to_base_time'],'maneuver':r['time_A']['maneuver'],'service':r['time_A']['service'],'T_extra':r['time_A']['extra'],'closure':r['time_B']['closure_total']})
 for name,data in (('per_instance.csv',perout),('paired_comparison.csv',pairedrows),('cost_components.csv',costrows)):
  with open(D/name,'w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
 with open(D/'table_a30.csv','w',newline='') as f:
  w=csv.writer(f); w.writerow(['model','n','completed','mean_total_time','mean_T_extra','mean_returns','mean_visits','mean_energy'])
  for sol in ('GA_final','A10_u1060','A10_u1200','A30_u1060','A30_u1200','GA_initializer'):
   q=sby[(30,sol)]; w.writerow([sol,q['n'],q['completed'],q['mean_total_time'],q['mean_T_extra'],q['mean_returns'],q['mean_visits'],q['mean_energy']])
 with open(D/'table3_mechanism.csv','w',newline='') as f:
  w=csv.writer(f); w.writerow(['fields','last_spray_to_exit','exit_to_base','inter_field','same_reentry','scan','departure','maneuver','net'])
  for s in SCALES:
   vals=[sby[(s,'GA_final')]['mean_'+k]-sby[(s,MAIN)]['mean_'+k] for k in ('last_spray_to_exit','exit_to_base','between_fields_complete','same_field_complete','scan_transit','depot_to_spray','maneuver','net')]; w.writerow([s]+vals)
  w.writerow([40,'','','','','','','',''])
 print(json.dumps({'main':mainrows,'aux':aux,'runtime':runtimes,'budget':budget,'common':common},indent=1)[:10000])
if __name__=='__main__': main()
