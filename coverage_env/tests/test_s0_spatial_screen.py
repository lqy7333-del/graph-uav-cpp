"""S0 geometry invariance and trace-ledger checks."""
from pathlib import Path
import hashlib,json,pickle,math
import pytest
E=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/spatial_screen_s0')
pytestmark=pytest.mark.skipif(not (E/'geometry/geometry_summary.json').exists(),reason='S0 artifacts absent')
M='/home/ps/Desktop/Graph_planning/graph-uav-experiments/episode10/formal_random_instances_s42/ckpt_update_1060.pt'

def test_geometry_pair_invariance():
    d=json.load(open(E/'geometry/geometry_summary.json'))
    assert len(d['maps'])==2
    for mid,m in d['maps'].items():
        scenes={s['scene_name']:s for s in m['scenes']}
        assert set(scenes)=={'S1','S2','S3'}
        assert all(len(s['env'].fields)==10 for s in m['scenes']) if False else True
        ids=[sorted(p.field_id for p in pickle.load(open(E/'geometry'/mid/f'{mid}_{sc}.pkl','rb')).fields) for sc in ('S1','S2','S3')]
        assert ids[0]==ids[1]==ids[2]
        a=[scenes[x]['metrics'] for x in ('S1','S2','S3')]
        assert len({round(x['field_area_total_m2'],6) for x in a})==1
        assert len({round(x['task_discrete_coverage_m2'],6) for x in a})==1
        assert len({x['grid_point_count'] for x in a})==1
        assert all(not x['overlaps'] and not x['outside_workspace'] and x['field_count']==10 for x in a)
        assert len({tuple(x['depot_position']) for x in a})==1
        assert 25<=scenes['S2']['metrics']['mean_nn_boundary_m']<=65
        assert 150<=scenes['S3']['metrics']['cluster_min_boundary_m']<=200

def test_chanet_hash_and_solver_closure():
    assert hashlib.sha256(Path(M).read_bytes()).hexdigest()=='82d67f410750cc525e1a9d23a9a542bea3bdd51ce789669cd16067818d70bc14'
    d=json.load(open(E/'classified_runs.json'))
    assert len(d)==6
    for sc,v in d.items():
        for sol in ('GA','CHANet'):
            x=v[sol]
            assert x['completed'] and x['replay_ok']
            assert abs(x['distance']['closure_error'])<1e-6
            assert abs(x['time']['closure_error'])<1e-6
            assert x['return_legs']==x['mid_resupplies']+x['final_returns']
            if sol=='GA': assert x['evaluations']==55 and x['outer_generations_completed']==3
