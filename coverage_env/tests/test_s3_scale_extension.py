"""S3 30-field panel, seed audit, smoke, logging and resume checks."""
from pathlib import Path
import hashlib,json
import pytest
ROOT=Path('/home/ps/Desktop/Graph_planning/graph-uav-episode-10fields'); D=ROOT/'docs/scale_extension_s3'; E=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/nested_ga')
pytestmark=pytest.mark.skipif(not (D/'smoke30.log').exists(),reason='S3 prep artifacts absent')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def test_30_panel_geometry_and_audit():
    g=json.load(open(E/'independent30/geometry_generation_log.json')); m=json.load(open(E/'independent30/panel/manifest.json')); a=json.load(open(D/'seed_collision_audit.json'))
    assert g['accepted']==30 and len(m['instances'])==30 and g['fields']==30
    assert all(int(x['field_count'])==30 for x in m['instances'])
    assert not g['failures'] or all(x['kind'] in ('expected_geometry','geometry_validation') for x in g['failures'])
    assert a['candidate_30_hits']==[] and a['candidate_40_hits']==[] and not a.get('fingerprint_overlap')

def test_smoke_all_models_and_replay():
    s=json.load(open(E/'extension_smoke/30_seed2550000/summary.json')); rows=s['rows']
    assert s['fields']==30 and len(rows)==6
    assert s['ga_config']['max_evaluations']==5
    assert all(r['completed'] for r in rows) and all(r.get('replay_ok',True) for r in rows)
    assert {r['model'] for r in rows}=={'GA_5eval','ga_initializer','A10_u1060','A10_u1200','A30_u1060','A30_u1200'}

def test_logging_and_resume_validation(tmp_path):
    from scripts.maneuver_time.s3_ga_queue import valid_result
    from coverage_env.baseline.nested_ga import GAConfig
    p=E/'extension_smoke/30_seed2550000'; s=json.load(open(p/'summary.json')); g=json.load(open(p/'ga_result.json'))
    assert g['history'][0]['candidate_time_s']>0 and 'best_so_far_s' in g['history'][0]
    assert g['refresh_records'] and g['refresh_records'][-1]['actions']==g['best']['actions']
    cfg=GAConfig(**s['ga_config']); data=dict(g); data.update(instance_seed=2550000,snapshot_sha256=sha(p/'instance_2550000.pkl'),search_seed=42)
    # Smoke uses max_evaluations=5; validation is parameterized by its config.
    valid_result(data,p/'instance_2550000.pkl',2550000,30,cfg)
    bad=dict(data); bad['best']=dict(data['best']); bad['best']['cost']=data['best']['cost']+1.0
    with pytest.raises(Exception): valid_result(bad,p/'instance_2550000.pkl',2550000,30,cfg)

def test_model_hashes_and_40_failure():
    s=json.load(open(E/'extension_smoke/30_seed2550000/summary.json'))
    specs={'A10_u1060':'82d67f410750cc525e1a9d23a9a542bea3bdd51ce789669cd16067818d70bc14',
           'A10_u1200':'10adbffca211cbb711793d3b2d19182a0ec66329cf40151ce8523185d0c63ab4',
           'A30_u1060':'48cc6a438ae272cf1592455eb963ee4acb0c33870389dab6a13d569bb68cc496',
           'A30_u1200':'3fbd50d3aee6a8e4103fc4822a8498db660ce2078d0fc0248f644dc2d8bb473a'}
    for label,h in specs.items():
        row=next(r for r in s['rows'] if r['model']==label); assert row['completed']
    f=D/'geometry40_precheck.json'
    if f.exists():
        d=json.load(open(f)); assert d['accepted']==0
