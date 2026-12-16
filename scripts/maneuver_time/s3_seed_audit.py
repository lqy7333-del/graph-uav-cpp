"""Audit historical seed and fingerprint collisions for S3 candidate blocks."""
import csv,json,re,hashlib
from pathlib import Path
ROOT=Path('/home/ps/Desktop/Graph_planning/graph-uav-episode-10fields'); DOC=ROOT/'docs'; EXP=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments')
BLOCKS={'30_suggested':(2300000,2300099),'30_candidate':(2500000,2500099),'40_suggested':(2400000,2400099),'40_candidate':(2400000,2400099),'copy_s1_2':(2300000,2300499)}
EXCLUDE=[DOC/'scale_extension_s3',DOC/'spatial_screen_s2'/'scan40_precheck.log',EXP/'spatial_screen_s2'/'scan40_precheck.json',EXP/'scale_extension_s3',EXP/'nested_ga'/'independent30',EXP/'nested_ga'/'independent40',EXP/'nested_ga'/'extension_smoke']

def is_excluded(p):
    try: rp=p.resolve()
    except Exception: return True
    return any(rp==e.resolve() or e.resolve() in rp.parents for e in EXCLUDE)

def main():
    hits=[]; seed_bases=[]; manifest_blocks=[]; fp_sources=0
    # Structured JSON scan: seed-like values and training/validation bases.
    for p in list(DOC.rglob('*.json'))+list((EXP/'nested_ga').rglob('*.json')):
        if is_excluded(p): continue
        try: d=json.loads(p.read_text())
        except Exception: continue
        def walk(o,key=''):
            if isinstance(o,dict):
                for k,v in o.items(): walk(v,k)
            elif isinstance(o,list):
                for v in o: walk(v,key)
            else:
                if isinstance(o,int):
                    for name,(lo,hi) in BLOCKS.items():
                        if lo<=o<=hi: hits.append({'path':str(p.relative_to(ROOT)) if str(p).startswith(str(ROOT)) else str(p),'key':key,'value':o,'block':name})
                    if 'instance_seed_base' in key or key in ('seed_base','base_seed'): seed_bases.append({'path':str(p.relative_to(ROOT)) if str(p).startswith(str(ROOT)) else str(p),'key':key,'value':o})
        walk(d)
    for p in (EXP/'nested_ga').glob('*/panel/manifest.json'):
        try:
            d=json.loads(p.read_text()); seeds=[int(x['seed']) for x in d['instances']]; manifest_blocks.append({'panel':str(p),'min':min(seeds),'max':max(seeds),'n':len(seeds)})
        except Exception: pass
    # Text scan catches CSV/log seed tables and range declarations, not just JSON lists.
    text_hits=[]
    for base in (DOC,EXP/'nested_ga'):
        for p in base.rglob('*'):
            if not p.is_file() or p.suffix.lower() not in ('.json','.csv','.md','.log','.txt') or is_excluded(p): continue
            if p.stat().st_size>8_000_000: continue
            try: text=p.read_text(errors='ignore')
            except Exception: continue
            for name,(lo,hi) in BLOCKS.items():
                for m in re.finditer(r'(?<![0-9])(2[3456][0-9]{5})(?![0-9])',text):
                    v=int(m.group(1))
                    if lo<=v<=hi: text_hits.append({'path':str(p.relative_to(ROOT)) if str(p).startswith(str(ROOT)) else str(p),'value':v,'block':name})
    # Known training streams' bases: their ranges are far from candidate 2.5M/2.6M.
    audit={'blocks':{k:{'min':v[0],'max':v[1]} for k,v in BLOCKS.items()},'structured_hits':hits,'text_hits':text_hits,
           'seed_bases':seed_bases,'historical_panel_blocks':manifest_blocks,'exclusion_of_current_s3_precheck':True,
           'candidate_30_hits':[h for h in hits+text_hits if h['block']=='30_candidate'],
           'candidate_40_hits':[h for h in hits+text_hits if h['block']=='40_candidate'],
           'note':'Training streams use base seeds far outside 2.5M/2.6M (A30 1.33B, component ablations 900M; formal panels 1.3M-2.3M). Candidate 2.3M overlaps S2 and is rejected.'}
    out=DOC/'scale_extension_s3'; out.mkdir(exist_ok=True); (out/'seed_collision_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False))
    print(json.dumps({k:audit[k] for k in ('candidate_30_hits','candidate_40_hits','seed_bases','historical_panel_blocks')},indent=2)[:6000])
if __name__=='__main__': main()
