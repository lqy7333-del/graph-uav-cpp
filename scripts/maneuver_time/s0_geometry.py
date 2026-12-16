"""S0 geometry-only preparation: 2 base maps x dense/sparse/two-cluster layouts."""
import copy, hashlib, json, math, pickle
from pathlib import Path
import numpy as np
from shapely.affinity import translate
from shapely.geometry import Polygon
from shapely.ops import unary_union
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from coverage_env.env.instance_generator import InstanceGenerator, GeometryGenerationError
from coverage_env.env.boundary import Boundary
from coverage_env.rl.trainer.episode import instance_fingerprint

ROOT=Path('/home/ps/Desktop/Graph_planning/graph-uav-episode-10fields')
EXP=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/spatial_screen_s0')
CONFIG=Path('/home/ps/Desktop/Graph_planning/graph-uav-experiments/nested_ga/formal10_resolved_config.json')
SEED_BASE=2050000
MAX_CANDIDATES=20
TARGET_SPARSE_FACTOR=1.35
CLUSTER_TARGET_M=175.0

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def translate_field(field, dx, dy):
    if abs(dx)<1e-12 and abs(dy)<1e-12: return
    field.xy_polygon=translate(field.xy_polygon,dx,dy)
    field.centroid=(float(field.xy_polygon.centroid.x),float(field.xy_polygon.centroid.y))
    field.bounding_box=tuple(float(v) for v in field.xy_polygon.bounds); field.bbox=field.bounding_box
    field.boundaries=[]
    rings=[(field.xy_polygon.exterior,False)]+[(r,True) for r in field.xy_polygon.interiors]
    for rid,(ring,hole) in enumerate(rings):
        pts=list(ring.coords)
        for start,end in zip(pts[:-1],pts[1:]):
            field.boundaries.append(Boundary.from_endpoints(f'B{len(field.boundaries)}',(float(start[0]),float(start[1])),(float(end[0]),float(end[1])),ring_id=rid,is_hole=hole))
    for p in field.grid_points:
        p.x=float(p.x+dx); p.y=float(p.y+dy)
    # Keep WGS84 coordinates coherent with the translated local geometry.
    tr=field.coordinate_transformer
    def ring_ll(coords): return [tr.to_latlon(float(x),float(y)) for x,y in coords]
    ext=ring_ll(list(field.xy_polygon.exterior.coords)); holes=[ring_ll(list(r.coords)) for r in field.xy_polygon.interiors]
    field.polygon_wgs84=Polygon(ext,holes)

def nn_metrics(env):
    fs=env.fields; n=len(fs)
    nnb=[min(fs[i].xy_polygon.distance(fs[j].xy_polygon) for j in range(n) if j!=i) for i in range(n)]
    nnc=[min(math.dist(fs[i].centroid,fs[j].centroid) for j in range(n) if j!=i) for i in range(n)]
    pairs=[fs[i].xy_polygon.distance(fs[j].xy_polygon) for i in range(n) for j in range(i+1,n)]
    cc=[fs[i].centroid for i in range(n)]
    pairc=[math.dist(cc[i],cc[j]) for i in range(n) for j in range(i+1,n)]
    dp=env.depot.get_position()
    depc=[math.dist(dp,c) for c in cc]
    return {'mean_nn_boundary_m':float(np.mean(nnb)),'mean_nn_centroid_m':float(np.mean(nnc)),
            'mean_pairwise_centroid_m':float(np.mean(pairc)),'mean_depot_centroid_m':float(np.mean(depc)),
            'min_depot_boundary_m':float(min(env.depot.distance_to_field(f) for f in fs))}

def workspace_bounds(env, cfg):
    tr=env.fields[0].coordinate_transformer; w=cfg['environment']['workspace']
    pts=[tr.to_xy(lat,lon) for lat in (w['min_lat'],w['max_lat']) for lon in (w['min_lon'],w['max_lon'])]
    xs=[x for x,y in pts]; ys=[y for x,y in pts]
    return min(xs),min(ys),max(xs),max(ys)

def validate(env, bounds, cluster=None):
    fields=env.fields; overlaps=[]; outside=[]
    for i in range(len(fields)):
        if not fields[i].xy_polygon.is_valid or fields[i].xy_polygon.area<=0: overlaps.append([fields[i].field_id,'invalid'])
        for j in range(i+1,len(fields)):
            if fields[i].xy_polygon.intersection(fields[j].xy_polygon).area>1e-6: overlaps.append([fields[i].field_id,fields[j].field_id])
        minx,miny,maxx,maxy=fields[i].xy_polygon.bounds
        if minx<bounds[0]-1e-6 or miny<bounds[1]-1e-6 or maxx>bounds[2]+1e-6 or maxy>bounds[3]+1e-6: outside.append(fields[i].field_id)
    return {'field_count':len(fields),'overlaps':overlaps,'outside_workspace':outside,
            'all_valid_shape':all(f.xy_polygon.is_valid and f.xy_polygon.area>0 for f in fields)}

def geometry_fingerprint(env, labels):
    data=[]
    for f in sorted(env.fields,key=lambda x:str(x.field_id)):
        data.append((str(f.field_id),f.xy_polygon.wkb_hex,sorted((p.id,p.x,p.y,p.point_area) for p in f.grid_points)))
    data.append(tuple(env.depot.get_position())); data.append(tuple(sorted(labels.items())))
    return hashlib.sha256(pickle.dumps(data,protocol=4)).hexdigest()

def make_s2(env):
    cc=[f.centroid for f in env.fields]; cx=sum(x for x,y in cc)/len(cc); cy=sum(y for x,y in cc)/len(cc)
    for f in env.fields:
        x,y=f.centroid; tx=cx+(x-cx)*TARGET_SPARSE_FACTOR; ty=cy+(y-cy)*TARGET_SPARSE_FACTOR
        translate_field(f,tx-x,ty-y)

def make_s3(env):
    fs=list(env.fields); cc=[f.centroid for f in fs]; center=(sum(x for x,y in cc)/len(cc),sum(y for x,y in cc)/len(cc))
    dp=env.depot.get_position(); vx,vy=center[0]-dp[0],center[1]-dp[1]; norm=math.hypot(vx,vy)
    if norm<1e-9: vx,vy=1.0,0.0; norm=1.0
    nx,ny=-vy/norm,vx/norm; # perpendicular to depot-group vector
    order=sorted(fs,key=lambda f:(f.centroid[0]*nx+f.centroid[1]*ny,str(f.field_id)))
    low=set(f.field_id for f in order[:5]); labels={f.field_id:('A' if f.field_id in low else 'B') for f in fs}
    # Split the same 10 fields; move each cluster rigidly along the separation axis.
    def min_dist(t):
        a=[translate(f.xy_polygon,-nx*t,-ny*t) for f in fs if labels[f.field_id]=='A']
        b=[translate(f.xy_polygon,nx*t,ny*t) for f in fs if labels[f.field_id]=='B']
        return min(p.distance(q) for p in a for q in b)
    lo,hi=0.0,2000.0
    for _ in range(80):
        mid=(lo+hi)/2
        if min_dist(mid)<CLUSTER_TARGET_M: lo=mid
        else: hi=mid
    t=(lo+hi)/2
    cmin=min_dist(t)
    for f in fs:
        s=1 if labels[f.field_id]=='B' else -1; translate_field(f,s*nx*t,s*ny*t)
    return labels,t,cmin,order

def make_plot(map_id, scenes, labels, out, bounds):
    fig,axes=plt.subplots(1,3,figsize=(15,5.6)); cmap={'A':'#1f77b4','B':'#d62728'}
    # Shared tight physical extent for the three panels of this base map.
    xs_all=[]; ys_all=[]
    for scene in scenes:
        for f in scene['env'].fields:
            bb=f.xy_polygon.bounds; xs_all += [bb[0],bb[2]]; ys_all += [bb[1],bb[3]]
        dx0,dy0=scene['env'].depot.get_position(); xs_all.append(dx0); ys_all.append(dy0)
    ox0=max(0.0,(max(xs_all)-min(xs_all))*0.12); oy0=max(0.0,(max(ys_all)-min(ys_all))*0.12)
    extent=(min(xs_all)-ox0,max(xs_all)+ox0,min(ys_all)-oy0,max(ys_all)+oy0)
    for ax,scene in zip(axes,scenes):
        env=scene['env']; lab=scene['cluster_labels']; 
        for f in env.fields:
            col=cmap[lab[f.field_id]] if (lab and lab.get(f.field_id)) else '#7fb069'
            xs,ys=f.xy_polygon.exterior.xy; ax.fill(xs,ys,color=col,alpha=.55,edgecolor='black',linewidth=.6)
            num=str(f.field_id).split('-')[-1]
            ax.text(f.centroid[0],f.centroid[1],num,ha='center',va='center',fontsize=7)
        dx,dy=env.depot.get_position(); ax.plot(dx,dy,marker='*',color='black',markersize=13); ax.annotate(' depot',(dx,dy),textcoords='offset points',xytext=(6,-8),fontsize=8)
        ax.set_xlim(extent[0],extent[1]); ax.set_ylim(extent[2],extent[3]); ax.set_aspect('equal',adjustable='box')
        ax.set_title(scene['scene']); ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.grid(alpha=.2)
        # 100 m scale bar in lower-left
        x0=extent[1]-160; y0=extent[2]+(extent[3]-extent[2])*0.08
        ax.plot([x0,x0+100],[y0,y0],color='black',lw=3); ax.text(x0+50,y0+(extent[3]-extent[2])*0.03,'100 m',ha='center',fontsize=7)
        if scene['cluster_labels'] and any(v is not None for v in scene['cluster_labels'].values()):
            ax.legend(handles=[Patch(color=cmap['A'],label='cluster A'),Patch(color=cmap['B'],label='cluster B')],loc='upper right',fontsize=7)
        ax.set_title(f"{map_id} — {scene['scene']}")
    fig.tight_layout(); stem=out/f'{map_id}_layouts'; fig.savefig(stem.with_suffix('.png'),dpi=200,bbox_inches='tight'); fig.savefig(stem.with_suffix('.svg'),bbox_inches='tight'); plt.close(fig)

def main():
    EXP.mkdir(parents=True,exist_ok=True); geom=EXP/'geometry'; geom.mkdir(exist_ok=True)
    cfg=json.loads(CONFIG.read_text()); cfg['environment']['num_fields']={'min':10,'max':10}; cfg['environment']['num_fields_strategy']='uniform'
    gen=InstanceGenerator(cfg); attempts=[]; accepted=[]; seed=SEED_BASE
    while seed<SEED_BASE+MAX_CANDIDATES and len(accepted)<2:
        rec={'seed':seed,'candidate':True,'area_ok':None,'geometry_ok':None,'layouts_ok':None}
        try:
            env=gen.generate(num_fields=10,seed=seed,randomize_each_reset=False,randomize_uav=False)
            area=sum(f.area for f in env.fields); rec['field_area_total_m2']=float(area); rec['area_ok']=bool(90000<=area<=120000)
            if not rec['area_ok']: rec['failure']='field area outside 90000-120000'; attempts.append(rec); seed+=1; continue
            bounds=workspace_bounds(env,cfg); base_valid=validate(env,bounds)
            rec['geometry_ok']=bool(not base_valid['overlaps'] and not base_valid['outside_workspace'] and base_valid['all_valid_shape'])
            if not rec['geometry_ok']: rec['failure']='base geometry invalid'; attempts.append(rec); seed+=1; continue
            # build and validate S2/S3 on deep copies
            e1=copy.deepcopy(env); e2=copy.deepcopy(env); make_s2(e2); l2={f.field_id:None for f in e2.fields}
            e3=copy.deepcopy(env); labels,t,cmin,order=make_s3(e3)
            v2=validate(e2,bounds); v3=validate(e3,bounds)
            m2=nn_metrics(e2)
            rec['s2_layout']={'factor':TARGET_SPARSE_FACTOR,'nn_boundary_m':m2['mean_nn_boundary_m'],'overlaps':v2['overlaps'],'outside_workspace':v2['outside_workspace']}
            rec['s3_layout']={'cluster_min_boundary_m':cmin,'shift_m':t,'labels':labels,'cluster_order':[f.field_id for f in order],'overlaps':v3['overlaps'],'outside_workspace':v3['outside_workspace']}
            # Reachability check on all three initial snapshots
            reach={}; ok_reach=True
            for name,e in (('S1',e1),('S2',e2),('S3',e3)):
                e.reset(); acts=e.get_action_candidates(); mask=e.get_action_mask(acts); feas={a.field_id for a,ok in zip(acts,mask) if bool(ok)}
                reach[name]={'feasible_fields':len(feas),'all_fields_feasible':len(feas)==10}
                ok_reach=ok_reach and len(feas)==10
            rec['layouts_ok']=bool(not v2['overlaps'] and not v2['outside_workspace'] and not v2['outside_workspace'] and not v3['overlaps'] and not v3['outside_workspace'] and ok_reach)
            rec['reachability']=reach
            if not rec['layouts_ok']: rec['failure']='layout/reachability failed'; attempts.append(rec); seed+=1; continue
            rec['accepted']=True; attempts.append(rec); accepted.append((seed,env,cfg,bounds))
        except GeometryGenerationError as exc:
            rec['failure']=f'{type(exc).__name__}: {exc}'; attempts.append(rec)
        except Exception as exc:
            rec['failure']=f'{type(exc).__name__}: {exc}'; attempts.append(rec)
        seed+=1
    if len(accepted)<2: raise SystemExit(f'Only found {len(accepted)} qualifying base maps in {MAX_CANDIDATES} seeds')
    summary={'seed_base':SEED_BASE,'max_candidates':MAX_CANDIDATES,'attempts':attempts,'accepted_seeds':[x[0] for x in accepted],
             'sparse_factor':TARGET_SPARSE_FACTOR,'cluster_target_m':CLUSTER_TARGET_M,'maps':{}}
    for idx,(seed,env,cfg,bounds) in enumerate(accepted,1):
        map_id=f'S0M{idx}'; e1=copy.deepcopy(env); e2=copy.deepcopy(env); make_s2(e2); e3=copy.deepcopy(env); labels,t,cmin,order=make_s3(e3)
        # Validate and measure all scenes.
        scenes=[]; base_geo=None
        for scene,ee,lab in (('S1 dense',e1,{f.field_id:None for f in e1.fields}),('S2 sparse',e2,{f.field_id:None for f in e2.fields}),('S3 two-cluster',e3,labels)):
            ee.reset(); m=nn_metrics(ee); v=validate(ee,bounds); m['field_area_total_m2']=sum(f.area for f in ee.fields); m['task_discrete_coverage_m2']=sum(p.point_area for f in ee.fields for p in f.grid_points)
            m['grid_point_count']=sum(len(f.grid_points) for f in ee.fields)
            m.update(v)
            if scene=='S3 two-cluster': m['cluster_min_boundary_m']=cmin
            else: m['cluster_min_boundary_m']=None
            m['geometry_fingerprint']=geometry_fingerprint(ee,lab)
            # instance_fingerprint is also recorded after resetting
            m['instance_fingerprint']=instance_fingerprint(ee)
            m['depot_position']=list(ee.depot.get_position())
            scene_name=scene.split()[0]; pack={'scene_name':scene_name,'scene':scene,'env':ee,'metrics':m,'cluster_labels':lab,'bounds':bounds}
            scenes.append(pack)
        make_plot(map_id,scenes,labels,geom,bounds)
        snapdir=geom/map_id; snapdir.mkdir(exist_ok=True)
        for s in scenes:
            s['scene_name']=s['scene_name']; path=snapdir/f"{map_id}_{s['scene_name']}.pkl"; path.write_bytes(pickle.dumps(s['env'],protocol=pickle.HIGHEST_PROTOCOL))
            s['snapshot']=str(path); s['snapshot_sha256']=sha(path)
        summary['maps'][map_id]={'base_seed':seed,'scenes':[{k:v for k,v in s.items() if k!='env'} for s in scenes]}
        # base area changes report
    (geom/'geometry_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    print(json.dumps(summary,indent=2)[:12000])
if __name__=='__main__': main()
