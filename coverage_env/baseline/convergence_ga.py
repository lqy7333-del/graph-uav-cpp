"""Convergence-stopped driver for the existing nested-GA implementations.

Only the stopping/checkpoint layer is new. Evaluation, inner breeding, crossover,
mutation, repair and fitness remain those of the method object.
"""
from __future__ import annotations
from copy import deepcopy
from dataclasses import asdict
from math import hypot
import json, pickle, random, time
from pathlib import Path

from coverage_env.baseline.nested_ga import NestedGA, GAConfig, replay
from coverage_env.planner.framework_execution import replay_regions

CONVERGENCE_WINDOW=20
CONVERGENCE_TOLERANCE=1.0

def plateau_reached(best_by_generation, generation, window=CONVERGENCE_WINDOW, tolerance=CONVERGENCE_TOLERANCE):
    """Return True only for a completed generation >= window with <= tolerance gain."""
    if generation < window: return False
    if len(best_by_generation) <= generation-window: return False
    return float(best_by_generation[generation-window]) - float(best_by_generation[generation]) <= tolerance

def _select(ga, scored):
    scored=sorted(scored,key=lambda item: ga.fitness(item[2]))
    population=[(scored[0][0],scored[0][1])]
    while len(population)<ga.config.outer_population:
        a,b=(ga.rng.choice(scored[:max(2,len(scored)//2)]) for _ in range(2))
        population.append(ga.mutate_outer(a,b))
    return population

def _init_population(ga, method):
    ga.fields=tuple(f.field_id for f in sorted(ga.initial.fields,key=lambda f:str(f.field_id)))
    if method=='cc':
        baseline=ga.evaluate((),(),'action_space_nearest_initialization')
        if not baseline or not baseline['completed']:
            raise RuntimeError('Nearest initialization failed; no complete incumbent')
        root=(tuple(a[0] for a in baseline['actions']),tuple(baseline['gate_keys']))
    elif method=='divide_then_plan':
        ga.partition()
        position=ga.initial.depot.position; remaining=list(ga.tasks); order=[]; centers={}
        for task in remaining:
            pts={p.id:p for p in ga.initial.get_field(task.field_id).grid_points}
            centers[task.task_id]=tuple(sum(getattr(pts[i],xy) for i in task.point_ids)/len(task.point_ids) for xy in ('x','y'))
        while remaining:
            chosen=min(remaining,key=lambda t:(hypot(centers[t.task_id][0]-position[0],centers[t.task_id][1]-position[1]),t.task_id))
            order.append(chosen.task_id); position=centers[chosen.task_id]; remaining.remove(chosen)
        root=(tuple(order),tuple(-1. for _ in order))
        baseline=ga.evaluate(*root,'fixed_partition_nearest_initialization')
    elif method=='plan_then_divide':
        ga.fields=tuple(f.field_id for f in sorted(ga.initial.fields,key=lambda f:str(f.field_id)))
        remaining=list(ga.initial.fields); position=ga.initial.depot.position; order=[]
        while remaining:
            f=min(remaining,key=lambda f:(hypot(f.centroid[0]-position[0],f.centroid[1]-position[1]),str(f.field_id)))
            order.append((f.field_id,1.)); position=f.centroid; remaining.remove(f)
        root=(tuple(order),tuple(-1. for _ in order))
        baseline=ga.evaluate(*root,'visit_nearest_initialization')
    else:
        raise ValueError('Unknown method')
    if not baseline or not baseline['completed']:
        raise RuntimeError('Initialization failed; no complete incumbent')
    population=[root]
    while len(population)<ga.config.outer_population:
        population.append(ga.mutate_outer(root,root))
    return baseline, population

def _checkpoint(ga, method, path, baseline, population, best_by_generation, generation, wall_accumulated, convergence):
    state=dict(schema_version=1,method=method,fields=list(getattr(ga,'fields',())),population=population,
        best_by_generation=best_by_generation,generation=generation,wall_accumulated=wall_accumulated,
        incumbent=deepcopy(ga.incumbent),history=deepcopy(ga.history),evaluations=ga.evaluations,
        transitions=ga.transitions,inner_records=deepcopy(ga.inner_records),outer_records=deepcopy(ga.outer_records),
        baseline=baseline,rng_state=ga.rng.getstate(),convergence=convergence)
    if method=='divide_then_plan':
        state.update(tasks=list(ga.tasks),gate_options=deepcopy(ga.gate_options),
                     partition_records=deepcopy(ga.partition_records),probes=ga.probes)
    tmp=Path(str(path)+'.tmp')
    with tmp.open('wb') as f: pickle.dump(state,f,protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)

def run_convergence(ga, method, checkpoint_path=None, window=CONVERGENCE_WINDOW, tolerance=CONVERGENCE_TOLERANCE, max_generations=None):
    """Run one method until the frozen 20-generation/1-second plateau criterion.

    Checkpoints are written after the initial population and after every completed
    generation. Resume starts at the last complete generation boundary.
    """
    ga.expired=lambda: False   # cancellation of the old wall stop
    ckpt=Path(checkpoint_path) if checkpoint_path else None
    if ckpt and ckpt.exists():
        with ckpt.open('rb') as f: state=pickle.load(f)
        if state.get('method')!=method: raise ValueError('checkpoint method mismatch')
        ga.fields=tuple(state['fields']); ga.history=state['history']; ga.incumbent=state['incumbent']
        ga.evaluations=state['evaluations']; ga.transitions=state['transitions']
        ga.inner_records=state['inner_records']; ga.outer_records=state['outer_records']
        ga.rng.setstate(state['rng_state']); population=state['population']; baseline=state['baseline']
        B=state['best_by_generation']; generation=state['generation']; wall_accum=state['wall_accumulated']
        convergence=state.get('convergence')
        if method=='divide_then_plan':
            from coverage_env.planner.framework_contracts import RegionTask
            ga.tasks=tuple(state['tasks']); ga.gate_options=state['gate_options']; ga.partition_records=state['partition_records']; ga.probes=state['probes']
            ga.by_task={t.task_id:t for t in ga.tasks}
        started=time.monotonic(); ga.started=started; segment_start=started
    else:
        ga.started=time.monotonic(); segment_start=ga.started
        baseline,population=_init_population(ga,method)
        wall_accum=0.0; convergence=None
        # Score the whole initial outer population; this is generation 0 / B0.
        scored=[]
        for candidate,(order,gates) in enumerate(population):
            item=ga.inner(order,gates,generation=0,candidate=candidate)
            if item is None: raise RuntimeError('initial outer quota failed')
            scored.append(item)
        ga.outer_records.append(dict(generation=0,attempted=len(scored),completed_quotas=len(scored),
            population_size=len(population),completed_round=True,produced_children=len(population)-1,
            distinct_chromosomes=len({(tuple(r[0]),tuple(r[1])) for r in scored}),
            best_complete=ga.incumbent['cost'] if ga.incumbent else None))
        population=_select(ga,scored); B=[ga.incumbent['cost']]; generation=0
        now=time.monotonic(); wall_accum += now-segment_start; segment_start=now
        if ckpt: _checkpoint(ga,method,ckpt,baseline,population,B,generation,wall_accum,convergence)
    while True:
        if max_generations is not None and generation >= max_generations:
            convergence = None
            if ckpt: _checkpoint(ga,method,ckpt,baseline,population,B,generation,wall_accum,convergence)
            break
        generation += 1
        scored=[]
        for candidate,(order,gates) in enumerate(population):
            item=ga.inner(order,gates,generation=generation,candidate=candidate)
            if item is None: raise RuntimeError('outer quota failed')
            scored.append(item)
        if len(scored)!=ga.config.outer_population: raise RuntimeError('incomplete outer generation')
        ga.outer_records.append(dict(generation=generation,attempted=len(scored),completed_quotas=len(scored),
            population_size=len(population),completed_round=True,produced_children=len(population)-1,
            distinct_chromosomes=len({(tuple(r[0]),tuple(r[1])) for r in scored}),
            best_complete=ga.incumbent['cost'] if ga.incumbent else None))
        population=_select(ga,scored); B.append(ga.incumbent['cost'])
        now=time.monotonic(); wall_accum += now-segment_start; segment_start=now
        if plateau_reached(B,generation,window,tolerance):
            convergence=dict(criterion='twenty_generation_cumulative_improvement',
                window=window,tolerance=tolerance,generation=generation,window_start=generation-window,
                improvement=B[generation-window]-B[generation],stopped=True)
            if ckpt: _checkpoint(ga,method,ckpt,baseline,population,B,generation,wall_accum,convergence)
            break
        if ckpt: _checkpoint(ga,method,ckpt,baseline,population,B,generation,wall_accum,convergence)
        # No old outer-generation, evaluation or wall cap is applied here.
    elapsed=wall_accum + (time.monotonic()-segment_start)
    replay_started=time.monotonic()
    if method=='cc': verified=replay(ga.initial,ga.incumbent['actions'],ga.incumbent['cost'],ga.config.max_steps)
    else: verified=replay_regions(ga.initial,ga.incumbent['actions'])
    replay_seconds=time.monotonic()-replay_started
    if abs(verified['total_time']-ga.incumbent['cost'])>1e-6: raise ValueError('Incumbent replay mismatch')
    out=dict(method=method,config=asdict(ga.config),baseline=baseline,best=ga.incumbent,
        evaluations=ga.evaluations,transitions=ga.transitions,history=ga.history,
        inner_quotas=ga.inner_records,outer_records=ga.outer_records,
        outer_generations_completed=len(B)-1,outer_generations_attempted=len(ga.outer_records),
        best_by_generation=B,convergence=convergence,search_seconds=elapsed,
        replay_seconds=replay_seconds,
        replay_summary=verified,termination='convergence_plateau' if convergence else 'test_generation_limit')
    if method=='divide_then_plan':
        out.update(tasks=[asdict(t) for t in ga.tasks],gate_options=ga.gate_options,
            partition_records=ga.partition_records,preprocessing_probes=ga.probes)
    else:
        out.update(repair_probes=getattr(ga,'probes',0),encoding_repairs=getattr(ga,'encoding_repairs',[]))
    return out
