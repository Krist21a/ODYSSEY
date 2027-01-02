"""Create a self-contained P1.8 WebGL comparison from the original state and target arrays."""
import argparse,json
from pathlib import Path
import mujoco as mj
import numpy as np
from cinema_signals import HERE,memory,BONES
from p17e.interactive import add_case as previous_case
from viewer17 import blob
from g1_env import G1Env,ASSET

def visual_model(m):
    """Original G1 shells at full topology, with local 16-bit indices for WebGL 1."""
    verts,indices,parts=[],[],[]
    index_offset=vertex_offset=0
    for i in np.flatnonzero(m.geom_group==2):
        mesh=m.geom_dataid[i]
        v=m.mesh_vertadr[mesh]
        n=m.mesh_normaladr[mesh]
        count=m.mesh_vertnum[mesh]
        f=m.mesh_faceadr[mesh]
        faces=m.mesh_face[f:f+m.mesh_facenum[mesh]]
        if (count>=65536 or count!=m.mesh_normalnum[mesh] or
            not np.array_equal(faces,m.mesh_facenormal[f:f+len(faces)])):
            raise ValueError('Unexpected vertex/normal layout in the G1 mesh')
        R=np.empty(9)
        mj.mju_quat2Mat(R,m.geom_quat[i])
        R=R.reshape(3,3).T
        xyz=m.mesh_vert[v:v+count]@R+m.geom_pos[i]
        normal=np.clip(m.mesh_normal[n:n+count]@R,-1.,1.)
        verts.append(np.rint(np.column_stack((xyz*10000.,normal*32767.))))
        indices.append(faces)
        bright=bool(m.mat_rgba[m.geom_matid[i],0]>.4)
        parts.append([int(m.geom_bodyid[i])-1,index_offset,int(faces.size),bright,int(vertex_offset)])
        vertex_offset+=count
        index_offset+=faces.size
    head=np.flatnonzero((m.geom_dataid==m.mesh('head_link').id)&(m.geom_group==2))[0]
    return dict(v=blob(np.vstack(verts),'<i2'),i=blob(np.vstack(indices),'<u2'),parts=parts,
                head=m.geom_pos[head].tolist(),nbody=m.nbody-1,ids={m.body(i).name:i-1 for i in range(1,m.nbody)})

def add_case(root,case,m,d):
    record=previous_case(root,case,m,d)
    phases,angles,target=memory(root,case,m,d)
    upper=case.get('upper',False) or case.get('view')=='upper'
    record.update(phases=phases,upper=upper,close=case.get('close',False) and not upper)
    for j,t in enumerate(record['tracks']):
        t['angles']=blob(angles[j],'<f4')
        t['pose_deg']=case['tracks'][j].get('pose_deg')
    record['tracks'][1]['target']=blob(target,'<f4')
    return record

def build(source,output=None):
    source=Path(source).resolve()
    config=json.loads(source.read_text(encoding='utf-8-sig'))
    m=G1Env().model
    d=mj.MjData(m)
    model=visual_model(m)
    cases=[add_case(source.parent,c,m,d) for c in config['cases']]
    if not cases:raise ValueError('No comparison cases')
    payload=json.dumps(dict(cases=cases,model=model,bones=BONES,license=(ASSET/'LICENSE').read_text(encoding='utf8')),
                       ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('</','<\\/')
    template=(HERE/'interactive.html').read_text(encoding='utf8')
    if template.count('/*DATA*/null')!=1:raise ValueError('Missing HTML data slot')
    dest=Path(output).resolve() if output else source.with_name('replay.html')
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(template.replace('/*DATA*/null',payload),encoding='utf8')
    print(f"{len(cases)} comparisons, {len(model['parts'])} shells, "
          f"{sum(g[2] for g in model['parts'])//3} triangles, {dest.stat().st_size} bytes -> {dest}")
    return dest

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('gallery',type=Path,nargs='?',default=HERE/'run/eval/gallery.json')
    cli.add_argument('--output',type=Path)
    a=cli.parse_args()
    build(a.gallery,a.output)
