"""Export verified per-candidate histories of formal framework runs.

Read-only over frozen formal results. No search or plotting is performed.
"""
import argparse, csv, gzip, hashlib, json, math
from pathlib import Path

BASE = Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/framework')
METHODS = ('cc', 'divide_then_plan', 'plan_then_divide')
METHOD_LABELS = {'cc':'新提出的路径规划框架（CC）', 'divide_then_plan':'先划分再规划（D→P）', 'plan_then_divide':'先规划再划分（P→D）'}

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    a = ap.parse_args(); out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    all_hist = []; runs = []; errors = []; checks = {}
    for fields, run_name in ((10,'formal10_run'),(20,'formal20_run')):
        run_dir = BASE/run_name
        rows = json.loads((run_dir/'rows.json').read_text())
        row_by = {(r['id'], r['method']): r for r in rows}
        manifest = json.loads((BASE/f'formal{fields}_manifest.json').read_text())
        manifest_ids = [x['id'] for x in manifest['instances']]
        # Load result files and index by identity.
        by = {}
        for p in sorted(run_dir.glob('*.json')):
            try: d = json.loads(p.read_text())
            except Exception: continue
            if 'identity' in d and 'result' in d:
                key=(d['identity']['id'], d['identity']['method'])
                if key in by: errors.append({'issue':'duplicate result identity','key':key})
                by[key]=(p,d)
        expected = set(row_by)
        if set(by) != expected:
            errors.append({'issue':'result/row identity mismatch','scale':fields,'missing':sorted(expected-set(by)),'extra':sorted(set(by)-expected)})
        if sorted(manifest_ids) != sorted({r['id'] for r in rows}):
            errors.append({'issue':'manifest/rows ids mismatch','scale':fields})
        # per-map method uniqueness
        for iid in manifest_ids:
            for m in METHODS:
                if (iid,m) not in by: errors.append({'issue':'missing run','scale':fields,'id':iid,'method':m})
        first_complete=[]; max_eval=[]; method_counts={m:0 for m in METHODS}; wall_counts={m:0 for m in METHODS}
        for iid in manifest_ids:
            for m in METHODS:
                if (iid,m) not in by: continue
                p,d = by[(iid,m)]; result=d['result']; r=row_by[(iid,m)]
                if abs(float(result['best']['cost']) - float(r['total_time'])) > 1e-6:
                    errors.append({'issue':'final cost/row mismatch','scale':fields,'id':iid,'method':m,'history':result['best']['cost'],'row':r['total_time'],'file':str(p)})
                h = result.get('history')
                if not isinstance(h,list):
                    errors.append({'issue':'history absent','scale':fields,'id':iid,'method':m,'file':str(p)}); continue
                evals=[x.get('evaluation') for x in h]
                if evals != list(range(1,len(h)+1)):
                    errors.append({'issue':'evaluation sequence gap/duplicate','scale':fields,'id':iid,'method':m,'file':str(p),'first':evals[:5],'last':evals[-5:],'n':len(evals)})
                best=math.inf; prev_best=math.inf; first=None; last_best=None
                for hrow in h:
                    e=int(hrow['evaluation']); completed=bool(hrow.get('completed'))
                    cost=hrow.get('cost') if completed else None
                    if cost is not None:
                        cost=float(cost)
                        if first is None: first=e
                        best=min(best,cost); last_best=best
                    if best > prev_best + 1e-9:
                        errors.append({'issue':'best-so-far increased','scale':fields,'id':iid,'method':m,'evaluation':e,'file':str(p)})
                    prev_best=best
                    recorded=hrow.get('best')
                    if recorded is not None and best != math.inf and abs(float(recorded)-best) > 1e-9:
                        errors.append({'issue':'recorded best mismatch','scale':fields,'id':iid,'method':m,'evaluation':e,'file':str(p),'recorded':recorded,'computed':best})
                    all_hist.append({'num_fields':fields,'instance_id':iid,'method':m,'search_seed':42,
                        'evaluation':e,'completed':completed,'candidate_time_s':None if cost is None else cost,
                        'best_so_far_s':None if best == math.inf else best})
                first_complete.append(first); max_eval.append(evals[-1] if evals else 0)
                method_counts[m]+=1; wall_counts[m]+=1 if r['termination']=='wall_limit' else 0
                runs.append({'num_fields':fields,'instance_id':iid,'method':m,'search_seed':42,
                    'termination_reason':r['termination'],'reported_evaluations':int(result['evaluations']),
                    'history_rows':len(h),'final_best_s':float(result['best']['cost']),
                    'source_file':f'framework/{run_name}/{p.name}',
                    'history_type':'full_candidate','method_label':METHOD_LABELS[m],
                    'search_source':'formal_result_history'})
                if len(h)!=int(result['evaluations']):
                    errors.append({'issue':'history rows != reported evaluations','scale':fields,'id':iid,'method':m,'rows':len(h),'reported':result['evaluations']})
        checks[str(fields)]={'runs':sum(method_counts.values()),'method_counts':method_counts,'wall_counts':wall_counts,
            'first_complete_max':max(x for x in first_complete if x is not None),
            'max_common_evaluation':min(max_eval),'max_evaluation':max(max_eval),
            'final_mean_total':{m:round(sum(row_by[(i,m)]['total_time'] for i in manifest_ids if (i,m) in row_by)/30,6) for m in METHODS}}
    # uniqueness and complete coverage
    keys=[(r['num_fields'],r['instance_id'],r['method'],r['search_seed']) for r in runs]
    if len(keys)!=len(set(keys)): errors.append({'issue':'duplicate run key','keys':len(keys),'unique':len(set(keys))})
    if len(all_hist)!=sum(r['history_rows'] for r in runs): errors.append({'issue':'history row total mismatch'})
    # sorted deterministic
    all_hist.sort(key=lambda x:(x['num_fields'],x['instance_id'],METHODS.index(x['method']),x['evaluation']))
    runs.sort(key=lambda x:(x['num_fields'],x['instance_id'],METHODS.index(x['method'])))
    # write only after all checks (errors still produce partial audited files)
    hist_cols=['num_fields','instance_id','method','search_seed','evaluation','completed','candidate_time_s','best_so_far_s']
    with gzip.open(out/'evaluation_history.csv.gz','wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=hist_cols); w.writeheader(); w.writerows(all_hist)
    run_cols=['num_fields','instance_id','method','search_seed','termination_reason','reported_evaluations','history_rows','final_best_s','source_file','history_type','method_label','search_source']
    with open(out/'runs.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=run_cols); w.writeheader(); w.writerows(runs)
    validation={'runs':len(runs),'history_rows':len(all_hist),'errors':len(errors),'error_records':errors[:100],
        'checks':checks,'unique_run_keys':len(set(keys)),'history_types':{'full_candidate':len(runs),'refresh_only':0,'missing':0},
        'source_root':'/home/ps/Desktop/Graph_planning/graph-uav-experiments','output_files':{'evaluation_history.csv.gz':sha(out/'evaluation_history.csv.gz'),'runs.csv':sha(out/'runs.csv')}}
    (out/'validation.json').write_text(json.dumps(validation,indent=2,ensure_ascii=False))
    print(json.dumps(validation,indent=2))
if __name__=='__main__': main()
