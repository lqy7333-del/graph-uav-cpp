"""Resumable sequential seed42 nested-GA queue with integrity checks (S3)."""
import argparse,hashlib,json,pickle,subprocess,time,traceback
from dataclasses import asdict
from pathlib import Path
from coverage_env.baseline.nested_ga import GAConfig,NestedGA,replay
from coverage_env.rl.trainer.episode import instance_fingerprint

ROOT=Path('/home/ps/Desktop/Graph_planning/graph-uav-episode-10fields')

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def valid_result(data,snap_path,seed,fields,config):
    req=('config','baseline','best','evaluations','history','inner_quotas','outer_records',
         'refresh_records','termination','instance_seed','snapshot_sha256','search_seed','search_seconds')
    for k in req: require(k in data,f'missing field {k}')
    require(int(data['instance_seed'])==int(seed),'result seed mismatch')
    require(int(data['search_seed'])==42,'result search seed mismatch')
    require(data.get('snapshot_sha256')==sha(snap_path),'snapshot hash mismatch')
    require(data['config']==asdict(config),'GA config mismatch')
    require(data['best'].get('completed') is True,'no complete incumbent')
    require(len(data['refresh_records'])>0,'no refresh-action records')
    require(abs(data['refresh_records'][-1]['cost']-data['best']['cost'])<1e-9,'last refresh is not final best')
    require(data['refresh_records'][-1]['actions']==data['best']['actions'],'last refresh actions are not final best')
    require(any(r['actions']==data['best']['actions'] for r in data['refresh_records']),'final best actions not in refresh records')
    require(int(data['evaluations'])<=config.max_evaluations,'evaluation budget exceeded')
    env=pickle.loads(Path(snap_path).read_bytes())
    require(len(env.fields)==fields,'snapshot field count mismatch')
    replay(env,data['best']['actions'],data['best']['cost'],config.max_steps)
    # Every refresh record must carry a complete action list; the final best trace
    # above is independently replayed. Refresh traces are retained for later
    # common-budget analysis and are replayed when that analysis is run.
    for i,r in enumerate(data['refresh_records']):
        require(bool(r.get('actions')) and all(k in r for k in ('evaluation','seconds','cost','actions')),f'incomplete refresh {i}')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--panel',required=True); ap.add_argument('--output',required=True)
    ap.add_argument('--expected-manifest-sha',required=True); ap.add_argument('--expected-code-sha',required=True)
    a=ap.parse_args(); panel=Path(a.panel); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    manpath=panel/'manifest.json'; require(sha(manpath)==a.expected_manifest_sha,'panel manifest hash mismatch')
    manifest=json.loads(manpath.read_text()); entries=manifest['instances']; require(len(entries)==30,f'need 30 instances, got {len(entries)}')
    fields=int(entries[0]['field_count']); require(fields in (30,40),f'unsupported fields {fields}')
    cfg=GAConfig(outer_population=4,outer_generations=6,inner_population=8,inner_generations=2,
                 max_evaluations=385,wall_seconds=1800.0,max_steps=500,seed=42)
    for e in entries:
        require(int(e['field_count'])==fields,'mixed field counts')
    head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    require(head==a.expected_code_sha,f'code SHA changed on resume: {head} != {a.expected_code_sha}')
    meta={'run_kind':'S3 formal nested-GA','code_sha':head,'panel':str(panel),'panel_manifest_sha256':a.expected_manifest_sha,
          'fields':fields,'instances':30,'search_seed':42,'ga_config':asdict(cfg),
          'record_refresh_actions':True,'resume_policy':'validate; skip complete valid; stop on invalid'}
    mpath=out/'metadata.json'
    if mpath.exists():
        old=json.loads(mpath.read_text())
        for k,v in meta.items(): require(old.get(k)==v,f'metadata mismatch on resume: {k}')
        require('started_at' in old,'metadata missing started_at')
    else:
        meta['started_at']=time.strftime('%Y-%m-%dT%H:%M:%S%z')
        tmp=mpath.with_suffix('.tmp'); tmp.write_text(json.dumps(meta,indent=2,ensure_ascii=False)); tmp.replace(mpath)
    started=time.time(); done=0
    for entry in entries:
        seed=int(entry['seed']); snap=panel/f'instance_{seed}.pkl'; require(snap.exists(),f'missing snapshot {seed}')
        require(instance_fingerprint(pickle.loads(snap.read_bytes()))==entry['fingerprint'],f'snapshot fingerprint mismatch {seed}')
        dest=out/f'instance_{seed}_ga_42.json'
        if dest.exists():
            try:
                data=json.loads(dest.read_text()); valid_result(data,snap,seed,fields,cfg)
            except Exception:
                (out/f'INVALID_{seed}.diagnostic.txt').write_text(traceback.format_exc())
                raise
            print('skip-valid',seed,flush=True); done+=1; continue
        env=pickle.loads(snap.read_bytes()); before=time.monotonic()
        result=NestedGA(env,cfg,record_refresh_actions=True).run()
        result.update(instance_seed=seed,snapshot_sha256=sha(snap),search_seed=42,queue_wall_seconds=time.monotonic()-before)
        # Result object itself must contain complete, replayable final actions and all refresh traces.
        require(result['best']['completed'] and result.get('refresh_records'),'incomplete search result')
        tmp=dest.with_suffix('.tmp'); tmp.write_text(json.dumps(result,indent=2,allow_nan=False)); tmp.replace(dest)
        # Validate the newly written file before moving on.
        valid_result(json.loads(dest.read_text()),snap,seed,fields,cfg)
        done+=1
        print(seed,'cost',round(result['best']['cost'],3),'eval',result['evaluations'],'term',result['termination'],
              'outer',result['outer_generations_completed'],'wall',round(result['search_seconds'],1),f'done={done}/30',flush=True)
    (out/'queue.finished').write_text(json.dumps({'finished_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'wall_seconds':time.time()-started,
        'done':done,'code_sha':head,'manifest_sha':a.expected_manifest_sha},indent=2))
    print('QUEUE_COMPLETE',done,'wall',time.time()-started,flush=True)
if __name__=='__main__': main()
