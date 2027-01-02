from layout import *
from xml.etree import ElementTree as ET
model=T.parent/'ASTERIA/assets/unitree_g1/g1.xml'
xml=ET.parse(model)
body=xml.find(".//body[@name='right_wrist_yaw_link']")
mesh=body.find("geom[@mesh='right_rubber_hand']")
assert mesh is not None and len(body.findall('body'))==0
names=['right_wrist_'+k+'_joint' for k in ('roll','pitch','yaw')]
with np.load(F/'take.npz') as z:
    times=z['time']-1.88; q=z['qpos']
    data={}
    for name,a,b in [('task',14.2,24.6),('door',15.8,16.93),('lever',19.36,20.75)]:
        angle=np.rad2deg(q[(times>=a)&(times<=b),33:36])
        data[name]=dict(interval=[a,b],excursion_deg=np.ptp(angle,axis=0),min_deg=angle.min(0),max_deg=angle.max(0))
with np.load(F/'rig.npz') as z:
    state=z['poses']
    r=state[:,33,:];h=state[:,34,:]
    print('relative quaternion difference',abs(r[:,3:]-h[:,3:]).max())
    assert np.array_equal(r[:,3:],h[:,3:])
    assert np.ptp(np.linalg.norm(h[:,:3]-r[:,:3],axis=1))<1e-8
print(data)
save(F/'hand.json',dict(xml=sha(model),actuator_names=names,rigid_mesh=mesh.attrib,independent_finger_joints=0,windows=data))
