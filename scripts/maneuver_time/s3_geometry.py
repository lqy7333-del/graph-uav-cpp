"""Build a frozen S3 30/40-field panel by fixed-order generation (no policy)."""
import argparse,copy,csv,hashlib,json,math,pickle,statistics,time
from pathlib import Path
from coverage_env.env.instance_generator import InstanceGenerator,GeometryGenerationError
from coverage_env.env.fixed_instance_pool import write_bank
from coverage_env.rl.trainer.episode import instance_fingerprint

CFG=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/nested_ga/formal10_resolved_config.json')

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def metrics(env,cfg):
    fs=env.fields; n=len(fs); areas=[f.area for f in fs]
    nnb=[min(f.xy_polygon.distance(fs[j].xy_polygon) for j in range(n) if j!=i) for i,f in enumerate(fs)]
    nnc=[min(math.dist(f.centroid,fs[j].centroid) for j in range(n) if j!=i) for i,f in enumerate(fs)]
    comps=[4*math.pi*f.area/max(f.perimeter,1e-9)**2 for f in fs]
    overlaps=[]; outside=[]; w=cfg['environment']['workspace']; tr=env.fields[0].coordinate_transformer
    # Workspace bounds in the shared local frame.
    ws=[]; 
    for lat in (w['min_lat'],w['max_lat']):
        for lon in (w['min_lon'],w['max_lon']): ws.append(tr.to_xy(lat,lon))
    bounds=(min(x for x,_ in ws),min(y for _,y in ws),max(x for x,_ in ws),max(y for _,y in ws))
    for i in range(n):
        if not fs[i].xy_polygon.is_valid or fs[i].xy_polygon.area<=0: overlaps.append([fs[i].field_id,'invalid'])
        for j in range(i+1,n):
            if fs[i].xy_polygon.intersection(fs[j].xy_polygon).area>1e-6: overlaps.append([fs[i].field_id,fs[j].field_id])
        x0,y0,x1,y1=fs[i].xy_polygon.bounds
        if x0<bounds[0]-1e-6 or y0<bounds[1]-1e-6 or x1>bounds[2]+1e-6 or y1>bounds[3]+1e-6: outside.append(fs[i].field_id)
    env.reset(); acts=env.get_action_candidates(); mask=env.get_action_mask(acts); feas={a.field_id for a,ok in zip(acts,mask) if bool(ok)}
    task=sum(p.point_area for f in fs for p in f.grid_points); frames=math.ceil(task*0.003/50)
    depnearest=min(env.depot.distance_to_field(f) for f in fs)
    depmean=statistics.mean(math.dist(env.depot.get_position(),f.centroid) for f in fs)
    return {'fields':n,'field_area_min_m2':min(areas),'field_area_max_m2':max(areas),'field_area_total_m2':sum(areas),
      'task_discrete_coverage_m2':task,'theoretical_payload_frames_min':frames,'mean_nn_boundary_m':statistics.mean(nnb),
      'mean_nn_centroid_m':statistics.mean(nnc),'field_area_cv':statistics.pstdev(areas)/statistics.mean(areas),
      'mean_compactness':statistics.mean(comps),'depot_nearest_boundary_m':depnearest,'depot_mean_centroid_m':depmean,
      'initial_feasible_fields':len(feas),'initial_all_feasible':len(feas)==n,'overlaps':overlaps,'outside_workspace':outside,
      'field_ids':[f.field_id for f in fs],'field_areas':areas,'depot_position':list(env.depot.get_position()),'fingerprint':instance_fingerprint(env)}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--fields',type=int,required=True); ap.add_argument('--base-seed',type=int,required=True); ap.add_argument('--max-candidates',type=int,default=100); ap.add_argument('--out',required=True)
    a=ap.parse_args(); out=Path(a.out); root=out.parent; root.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists(): raise FileExistsError('panel already exists')
    cfg=json.loads(CFG.read_text()); cfg['environment']['num_fields']={'min':a.fields,'max':a.fields}; cfg['environment']['num_fields_strategy']='uniform'
    gen=InstanceGenerator(cfg); envs=[]; seeds=[]; rows=[]; failures=[]; t0=time.time()
    for seed in range(a.base_seed,a.base_seed+a.max_candidates):
        try: env=gen.generate(num_fields=a.fields,seed=seed,randomize_each_reset=False,randomize_uav=False)
        except GeometryGenerationError as exc:
            failures.append({'seed':seed,'kind':'expected_geometry','error':str(exc)}); rows.append({'seed':seed,'accepted':False,'failure':str(exc)}); continue
        except Exception as exc:
            failures.append({'seed':seed,'kind':'unexpected','error':f'{type(exc).__name__}: {exc}'}); rows.append({'seed':seed,'accepted':False,'failure':f'{type(exc).__name__}: {exc}'}); break
        if len(env.fields)!=a.fields: raise RuntimeError(f'field count mismatch at seed {seed}: {len(env.fields)}')
        m=metrics(env,cfg)
        if not m['initial_all_feasible']: raise RuntimeError(f'initial resource infeasibility at seed {seed}: {m["initial_feasible_fields"]}/{a.fields}')
        if m['overlaps'] or m['outside_workspace'] or not all(5000<=x<=20000 for x in m['field_areas']):
            reason='overlap' if m['overlaps'] else ('outside_workspace' if m['outside_workspace'] else 'area_outside_5000_20000')
            failures.append({'seed':seed,'kind':'geometry_validation','error':reason})
            rows.append({'seed':seed,'accepted':False,'failure':'geometry_validation:'+reason}); continue
        envs.append(env); seeds.append(seed); rows.append({'seed':seed,'accepted':True,'failure':'',**m}); 
        if len(envs)>=30: break
    log={'fields':a.fields,'base_seed':a.base_seed,'max_candidates':a.max_candidates,'candidates_examined':len(rows),'accepted':len(envs),'expected_geometry_failures':sum(1 for f in failures if f['kind']=='expected_geometry'),'other_failures':sum(1 for f in failures if f['kind']!='expected_geometry'),'failures':failures,'seconds':time.time()-t0,'accepted_seeds':seeds,'config':cfg}
    # Geometry table always retained for audit, including a failed scan.
    keys=['seed','accepted','failure']+[k for k in rows[0] if k not in ('seed','accepted','failure')] if rows else ['seed','accepted','failure']
    with (root/'geometry_table.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader()
        for r in rows: w.writerow({k:r.get(k) for k in keys})
    if len(envs)<30:
        log['panel_frozen']=False; log['reason']=f'only {len(envs)} of 30 valid instances in {a.max_candidates} candidates'
        (root/'geometry_generation_log.json').write_text(json.dumps(log,indent=2,ensure_ascii=False)); print(json.dumps({k:v for k,v in log.items() if k not in ('config','failures')},indent=2)); raise SystemExit(2)
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'nonempty panel directory {out}')
    manifest=write_bank(out,cfg,envs,seeds)
    for s,e in zip(seeds,envs): (out/f'instance_{s}.pkl').write_bytes(pickle.dumps(e,protocol=pickle.HIGHEST_PROTOCOL))
    (out/'resolved_config.json').write_text(json.dumps(cfg,indent=2,ensure_ascii=False))
    log.update(panel_frozen=True,manifest_sha256=sha(out/'manifest.json'),instances_sha256=manifest['bank_sha256'],snapshot_sha256={str(s):sha(out/f'instance_{s}.pkl') for s in seeds},
               fingerprints={str(s):instance_fingerprint(e) for s,e in zip(seeds,envs)})
    (root/'geometry_generation_log.json').write_text(json.dumps(log,indent=2,ensure_ascii=False))
    print(json.dumps({k:v for k,v in log.items() if k not in ('config','failures','snapshot_sha256','fingerprints')},indent=2))
if __name__=='__main__': main()
