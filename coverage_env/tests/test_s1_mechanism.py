"""S1 formal replay/ledger checks (90 instances; 4 solvers)."""
from pathlib import Path
import csv,hashlib,json,math
import pytest
E=Path('/home/ps/Desktop/Graph_planning/graph-uav-episode-10fields/docs/solver_mechanism_s1')
pytestmark=pytest.mark.skipif(not (E/'trace_results.json').exists(),reason='S1 trace results absent')

def rows():
    return {(r['num_fields'],r['instance_id'],r['solver']):r for r in json.load(open(E/'trace_results.json'))}

def test_visit_counts_and_boundary_classification():
    d=rows(); assert len(d)==360
    seen_same_boundary_diff_point=False
    for r in d.values():
        visits=r['visits_list']; assert len(visits)==r['visits']
        assert r['completed'] and r['total_time_error']==pytest.approx(0,abs=1e-6)
        for v in visits:
            assert v['same_boundary']==(v['entry_boundary_id']==v['exit_boundary_id'])
            assert v['same_coordinate']==(v['entry_exit_euclidean_m']<=1e-9)
            if v['same_boundary'] and not v['same_coordinate']: seen_same_boundary_diff_point=True
            assert v['forced_category'] in ('both','same_only','different_only')
            if v['free_choice']: assert v['same_exit_available'] and v['diff_exit_available']
            if v['forced_category']!='both': assert not v['free_choice']
            assert (v['entry_boundary_id']==v['exit_boundary_id']) or not v['same_boundary']
    assert seen_same_boundary_diff_point

def test_ledgers_close_and_spray_once():
    d=rows(); maxa=maxb=maxab=0.0
    for r in d.values():
        maxa=max(maxa,abs(r['distance_A']['closure_error'])); maxb=max(maxb,abs(r['distance_B']['closure_error'])); maxab=max(maxab,abs(r['A_B_extra_difference']))
        assert abs(r['time_A']['closure_total'])<1e-5 and abs(r['time_B']['closure_total'])<1e-5
        assert abs(r['distance_A']['spray']-r['spray_distance'])<1e-6
    assert maxa<1e-5 and maxb<1e-5 and maxab<1e-5

def test_sortie_boundaries_and_consecutive():
    d=rows()
    for r in d.values():
        visits=r['visits_list']
        for sid in {v['sortie_id'] for v in visits}:
            vs=[v for v in visits if v['sortie_id']==sid]
            assert vs[0]['pre_transfer_type']=='departure'
            assert vs[-1]['return_distance']>0
            for a,b in zip(vs[:-1],vs[1:]):
                assert b['pre_transfer_type'] in ('inter_field','same_field')
                assert b['consecutive_same_field']==(a['field_id']==b['field_id'])

def test_wall_limits_retained_and_model_hashes():
    d=rows(); manifest=list(csv.DictReader(open(E/'data_manifest.csv')))
    assert len(manifest)==90 and sum(int(r['ga_evaluations'])<385 for r in manifest)==15
    wall=[r for r in manifest if r['ga_termination']=='wall_limit']
    assert len(wall)==15
    assert all((int(r['num_fields']),r['instance_id'],'GA_final') in d for r in wall)
    assert hashlib.sha256(Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/episode10/formal_random_instances_s42/ckpt_update_1060.pt').read_bytes()).hexdigest()=='82d67f410750cc525e1a9d23a9a542bea3bdd51ce789669cd16067818d70bc14'

def test_paired_statistics_undefined_not_zero():
    from scripts.maneuver_time.s1_report import paired_stats
    a=[0.4,0.5,None]; b=[0.2,0.3,0.1]; s=paired_stats(a,b,seed=1)
    assert s['n']==2 and s['mean_diff']==pytest.approx(0.2)
    assert paired_stats([None,None],[0.2,0.3])['n']==0

def test_missing_path_field_is_error():
    from scripts.maneuver_time.s1_trace import split_prefix
    with pytest.raises(ValueError):
        split_prefix(None,(0.0,0.0))
