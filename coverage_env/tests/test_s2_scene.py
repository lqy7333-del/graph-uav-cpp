"""S2 geometry, pairing, budget and replay checks."""
from pathlib import Path
import csv,json,math
import pytest
E=Path('/home/ps/Desktop/Graph_planning/graph-uav-episode-10fields/docs/spatial_screen_s2')
pytestmark=pytest.mark.skipif(not (E/'summary.json').exists(),reason='S2 artifacts absent')

def test_geometry_g1_and_matching():
    g=json.load(open(E/'geometry/geometry_summary.json')); rows=list(csv.DictReader(open(E/'geometry_table.csv')))
    assert len(rows)==6 and len(g['pairs'])==3 and g['seed_collision_hits']==[]
    for r in rows:
        assert int(r['field_count'])==20 and r['initial_all_feasible']=='True'
        if r['map']=='G1':
            m=float(r['mean_nn_boundary_m']); assert 8<=m<=15
            assert float(r['nn_within20_fraction'])>=0.8
            assert 75<=float(r['depot_nearest_boundary_m'])<=125
            assert 4<=int(r['small_count'])<=8 and 6<=int(r['medium_count'])<=10 and 4<=int(r['large_count'])<=8
            assert float(r['field_area_cv'])>=0.30 and float(r['max_task_field_m2'])>16667 and int(r['small_task_fields'])>=2
            assert 12<=int(r['payload_min_frames'])<=17
    for p in g['pairs']:
        assert p['rel_area_diff']<=0.05 and abs(p['payload_G0']-p['payload_G1'])<=1

def test_budget_replay_and_ledgers():
    runs=list(csv.DictReader(open(E/'runs.csv'))); ga=[r for r in runs if r['solver']=='GA']; ch=[r for r in runs if r['solver']=='CHANet']
    assert len(ga)==6 and len(ch)==6 and len(runs)==12
    assert all(int(r['evaluations'])==55 and int(r['outer_rounds'])==3 and r['termination']=='evaluation_limit' for r in ga)
    assert all(r['completed']=='True' for r in runs)
    assert all(abs(float(r['distance_A_closure']))<1e-5 and abs(float(r['distance_B_closure']))<1e-5 and abs(float(r['A_B_diff']))<1e-6 for r in runs)
    v=json.load(open(E/'replay_validation.json')); assert v['traces']==12 and v['errors']==0 and v['regenerated']==0
    for p in ('1','2','3'):
        for m in ('G0','G1'):
            g=next(r for r in ga if r['pair']==p and r['map']==m); c=next(r for r in ch if r['pair']==p and r['map']==m)
            assert g['returns']==c['returns']
