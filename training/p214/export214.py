from hand214 import *
L=json.loads((BASE/'layout.json').read_text('utf8'))
m,d,_,_,x,y=world()
z=np.load(HERE/'run/take.npz')
links=[r for r in L['links'] if r[1]!='right_rubber_hand']
hand=[m.geom(i) for i in range(m.ngeom) if m.geom(i).name.startswith('dex_') or m.geom(i).name in ('right_palm','clamshell','panel','cap_-1','cap_1')]
meta=[(g.name,int(g.type[0]),g.size.tolist(),g.rgba.tolist()) for g in hand]
geoms=[m.geom(r['name']).id for r in L['scene']]+[g.id for g in hand]
names=[r[1] for r in links]+[m.geom(g).name for g in geoms]
anchor=np.array([x,y,0])
def pose(pos,mat):
    q=np.empty(4);mj.mju_mat2Quat(q,mat);return np.r_[pos-anchor,q]
poses=[];z=dict(z)
for i in range(380,641):
    assert abs(z['time'][2*i]-i/25)<.0001
    d.qpos[:]=z['qpos'][2*i];d.qvel[:]=z['qvel'][2*i]
    mj.mj_fwdPosition(m,d)
    a=[]
    for link,_,_,_,delta in links:
        b=m.body(link).id
        a.append(pose(d.xpos[b]+d.xmat[b].reshape(3,3)@delta,d.xmat[b]))
    poses.append(a+[pose(d.geom_xpos[g],d.geom_xmat[g]) for g in geoms])
on=int(np.ceil(z['time2'][np.flatnonzero(z['power2'][:,1])[0]]*25))
print(on,len(names),meta[:6])
np.savez_compressed(HERE/'poses.npz',poses=poses,meta=json.dumps(meta),names=names,power=on,origin=L['origin'])
