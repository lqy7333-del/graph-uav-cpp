"""S3 sequential frozen-model controls on one panel (no NN, no model selection)."""
import argparse,copy,hashlib,json,pickle,subprocess,time
from pathlib import Path
import torch
from coverage_env.rl.decoder.action_decoder import CoveragePolicy
from coverage_env.rl.evaluation.maneuver_eval import run_episode,replay_recorded,_policy_choice_factory
from coverage_env.rl.evaluation.nested_ga_controls import initializer_choice
from coverage_env.rl.ppo.ppo import PPOAgent

MODELS={'A10_u1060':('A10_u1060','82d67f410750cc525e1a9d23a9a542bea3bdd51ce789669cd16067818d70bc14'),
        'A10_u1200':('A10_u1200','10adbffca211cbb711793d3b2d19182a0ec66329cf40151ce8523185d0c63ab4'),
        'A30_u1060':('A30_u1060','48cc6a438ae272cf1592455eb963ee4acb0c33870389dab6a13d569bb68cc496'),
        'A30_u1200':('A30_u1200','3fbd50d3aee6a8e4103fc4822a8498db660ce2078d0fc0248f644dc2d8bb473a')}
KEYS=('completed','termination_reason','total_time','time_work_base','time_nonwork_base','time_maneuver_extra','time_service','total_distance','coverage_ratio','steps','failed_steps','visits','resupplies','time_closure_error')

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_policy(path,template):
    torch.cuda.synchronize(); t=time.perf_counter(); ck=torch.load(path,map_location='cpu',weights_only=False); cfg=copy.deepcopy(ck['resolved_config'])
    actor=CoveragePolicy(template,config=cfg).cuda(); agent=PPOAgent(actor,cfg,device='cuda')
    agent.load_checkpoint(path,map_location='cuda',restore_rng=False,load_optimizers=False); agent.actor.eval(); torch.cuda.synchronize()
    return _policy_choice_factory(agent.actor),time.perf_counter()-t

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--panel',required=True); ap.add_argument('--output',required=True)
    ap.add_argument('--a10-best',required=True); ap.add_argument('--a10-final',required=True); ap.add_argument('--a30-best',required=True); ap.add_argument('--a30-final',required=True)
    a=ap.parse_args(); panel=Path(a.panel); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    paths={'A10_u1060':Path(a.a10_best),'A10_u1200':Path(a.a10_final),'A30_u1060':Path(a.a30_best),'A30_u1200':Path(a.a30_final)}
    for label,p in paths.items(): assert sha(p)==MODELS[label][1],f'{label} hash mismatch'
    snaps=sorted(panel.glob('instance_*.pkl')); assert len(snaps)==30,f'need 30 snapshots, got {len(snaps)}'
    meta_path=out/'run_metadata.json'; meta={'panel':str(panel),'panel_manifest_sha256':sha(panel/'manifest.json'),'code_sha':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'models':list(MODELS)}
    if meta_path.exists():
        old=json.loads(meta_path.read_text())
        for k,v in meta.items(): assert old.get(k)==v,f'control metadata mismatch: {k}'
    else:
        tmp=meta_path.with_suffix('.tmp'); tmp.write_text(json.dumps(meta,indent=2)); tmp.replace(meta_path)
    rows_all=[]; actions_all={}; model_info={}
    # Initializer first (CPU; no network).
    init_rows={}; init_actions={}
    if (out/'rows_ga_initializer.json').exists() and (out/'actions_ga_initializer.json').exists():
        init_rows={int(r['instance_seed']):r for r in json.load(open(out/'rows_ga_initializer.json'))}; init_actions=json.load(open(out/'actions_ga_initializer.json'))
        assert len(init_rows)==30 and len(init_actions)==30
    else:
      for sp in snaps:
        seed=int(sp.stem.split('_')[-1]); env0=pickle.loads(sp.read_bytes()); t=time.perf_counter(); res=run_episode(copy.deepcopy(env0),initializer_choice,record=True); wall=time.perf_counter()-t
        rep=replay_recorded(copy.deepcopy(env0),res['actions']); ok=(bool(rep['completed'])==bool(res['completed']) and rep['termination_reason']==res['termination_reason'] and abs(float(rep['total_time'])-float(res['total_time']))<1e-6)
        row={k:res[k] for k in KEYS}; row.update(instance_seed=seed,snapshot_sha256=sha(sp),model='ga_initializer',replay_ok=ok,eval_wall_seconds=wall,device='CPU')
        init_rows[seed]=row; init_actions[str(seed)]=res['actions']
      for name,obj in (('rows_ga_initializer.json',[init_rows[k] for k in sorted(init_rows)]),('actions_ga_initializer.json',init_actions)):
        tmp=out/(name+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)); tmp.replace(out/name)
    rows_all+=list(init_rows.values()); actions_all.update({f'{s}/ga_initializer':v for s,v in init_actions.items()}); model_info['ga_initializer']={'device':'CPU','load_wall_seconds':0}
    # Four frozen policies, one model at a time, all episodes sequential for timing.
    for label in ('A10_u1060','A10_u1200','A30_u1060','A30_u1200'):
        rows={}; acts={}
        if (out/f'rows_{label}.json').exists() and (out/f'actions_{label}.json').exists():
            rows={int(r['instance_seed']):r for r in json.load(open(out/f'rows_{label}.json'))}; acts=json.load(open(out/f'actions_{label}.json')); assert len(rows)==30 and len(acts)==30
            rows_all+=list(rows.values()); actions_all.update({f'{s}/{label}':v for s,v in acts.items()}); model_info[label]={'device':rows[next(iter(rows))].get('device'),'load_wall_seconds':None,'checkpoint':str(paths[label]),'sha256':MODELS[label][1]}; continue
        template=pickle.loads(snaps[0].read_bytes()); choose,load_wall=load_policy(paths[label],template); device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
        for sp in snaps:
            seed=int(sp.stem.split('_')[-1]); env0=pickle.loads(sp.read_bytes())
            torch.cuda.synchronize(); t=time.perf_counter(); res=run_episode(copy.deepcopy(env0),choose,record=True); torch.cuda.synchronize(); wall=time.perf_counter()-t
            rep=replay_recorded(copy.deepcopy(env0),res['actions']); ok=(bool(rep['completed'])==bool(res['completed']) and rep['termination_reason']==res['termination_reason'] and abs(float(rep['total_time'])-float(res['total_time']))<1e-6)
            row={k:res[k] for k in KEYS}; row.update(instance_seed=seed,snapshot_sha256=sha(sp),model=label,replay_ok=ok,eval_wall_seconds=wall,device=device)
            rows[seed]=row; acts[str(seed)]=res['actions']; print(label,seed,round(row['total_time'],2),row['completed'],ok,round(wall,3),flush=True)
        for name,obj in ((f'rows_{label}.json',[rows[k] for k in sorted(rows)]),(f'actions_{label}.json',acts)):
            tmp=out/(name+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)); tmp.replace(out/name)
        rows_all+=list(rows.values()); actions_all.update({f'{s}/{label}':v for s,v in acts.items()}); model_info[label]={'device':device,'load_wall_seconds':load_wall,'checkpoint':str(paths[label]),'sha256':MODELS[label][1]}
    keys=['instance_seed','snapshot_sha256','model','completed','termination_reason','total_time','time_work_base','time_nonwork_base','time_maneuver_extra','time_service','total_distance','coverage_ratio','steps','failed_steps','visits','resupplies','time_closure_error','replay_ok','eval_wall_seconds','device']
    import csv
    with (out/'rows.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows([{k:r.get(k) for k in keys} for r in rows_all])
    (out/'actions.json').write_text(json.dumps(actions_all,ensure_ascii=False))
    summary={'panel':str(panel),'fields':int(json.loads((panel/'manifest.json').read_text())['instances'][0]['field_count']),'models':{},'rows':len(rows_all),'code_sha':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'checkpoints':{k:{'path':str(v),'sha256':MODELS[k][1]} for k,v in paths.items()}}
    for label in ('ga_initializer',)+tuple(MODELS):
        rr=[r for r in rows_all if r['model']==label]
        summary['models'][label]={'completed':sum(bool(r['completed']) for r in rr),'mean_total_time':sum(float(r['total_time']) for r in rr)/len(rr),
          'mean_components':{k:sum(float(r[k]) for r in rr)/len(rr) for k in ('time_work_base','time_nonwork_base','time_maneuver_extra','time_service')},
          'mean_distance':sum(float(r['total_distance']) for r in rr)/len(rr),'mean_visits':sum(float(r['visits']) for r in rr)/len(rr),
          'mean_resupplies':sum(float(r['resupplies']) for r in rr)/len(rr),'replay_all':all(bool(r['replay_ok']) for r in rr),
          'mean_eval_wall_seconds':sum(float(r['eval_wall_seconds']) for r in rr)/len(rr)}
    summary['hardware']={'device':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU','model_loads':model_info,'torch':torch.__version__}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)); print(json.dumps(summary['models'],indent=2))
if __name__=='__main__': main()
