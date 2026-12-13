"""Convergence-stop and checkpoint tests; no model training."""
from pathlib import Path
import pickle
import pytest
from coverage_env.baseline.nested_ga import GAConfig, NestedGA
from coverage_env.baseline.convergence_ga import plateau_reached, run_convergence
BASE=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/framework/m2_payload')

def test_plateau_requires_20_prior_generations_and_exact_one_second():
    B=[1000.0]*20+[999.0]
    assert not plateau_reached(B,19)
    assert plateau_reached(B,20)          # 1000 -> 999 exactly 1 s
    B2=[1000.0]*20+[998.99]
    assert not plateau_reached(B2,20)     # 1.01 s improvement
    B3=[1000.0-i*0.06 for i in range(21)] # 1.2 s cumulative, not 1
    assert not plateau_reached(B3,20)

def _snapshot():
    if not (BASE/'panel/instance_1980000.pkl').exists(): pytest.skip('M2 snapshot absent')
    return pickle.loads((BASE/'panel/instance_1980000.pkl').read_bytes())

def test_resume_matches_continuous_and_crosses_old_six_generation_cap(tmp_path):
    env=_snapshot(); u=env.uavs[0]; u.max_payload=25.; u.remaining_payload=25.
    cfg=GAConfig(outer_population=2,outer_generations=1,inner_population=2,inner_generations=1,
                 max_evaluations=10**12,wall_seconds=10**12,max_steps=500,seed=42)
    ck=tmp_path/'a.pkl'; ck2=tmp_path/'b.pkl'
    g1=NestedGA(env,cfg); r1=run_convergence(g1,'cc',ck,window=20,tolerance=1.,max_generations=3)
    g2=NestedGA(env,cfg); r2=run_convergence(g2,'cc',ck,window=20,tolerance=1.,max_generations=7)
    g3=NestedGA(env,cfg); r3=run_convergence(g3,'cc',ck2,window=20,tolerance=1.,max_generations=7)
    sig=lambda r:[(h['evaluation'],h['completed'],h['cost']) for h in r['history']]
    assert sig(r2)==sig(r3)
    assert r2['best_by_generation']==r3['best_by_generation']
    assert r2['best']['cost']==r3['best']['cost']
    assert r2['outer_generations_completed']>6
