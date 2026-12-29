import sys,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from ody import *
device()
rigs=build_robot()
print('TEST POS',rigs['torso_link'].matrix_world.translation)
collection('Studio')
area('Key',(1,-1,2.2),(0,0,.86),60,1,1.3,(1,.92,.84))
area('Cut',(-.55,.3,1.8),(0,0,.95),90,.35,1,(.51,.77,1))
area('Strip',(.45,.8,1.15),(0,0,.86),22,.14,1,(.61,.76,1))
block('Floor',(0,0,-.05),(5,5,.1),gun,.01)
scene.world.node_tree.nodes['Background'].inputs[0].default_value=(.35,.45,.55,1)
scene.cycles.samples=7
for name,at,target,mm,w,h in [('front',(2.22,-1.26,1.1),(0,0,.69),54,720,976),('portrait',(1.03,-.49,1.20),(0,0,1.175),86,960,684)]:
    scene.camera=camera('Optic',at,target,mm)
    scene.render.resolution_x=w;scene.render.resolution_y=h
    scene.render.filepath=str(ROOT/f'work/{name}.png')
    bpy.ops.render.render(write_still=True)
