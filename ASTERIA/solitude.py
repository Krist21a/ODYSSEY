"""ASTERIA / Twelve silent years. Rebuild from the station's actual geometry & Menagerie mesh."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'source'))
from patina import *
from earth import planet
s.name='ASTERIA   /   Twelve silent years'
s.view_settings.look='AgX - Medium High Contrast'
s.cycles.max_bounces=5
s.cycles.transparent_max_bounces=8
s.cycles.volume_bounces=0
s.cycles.use_adaptive_sampling=True
s.cycles.adaptive_threshold=.021
s.cycles.sample_clamp_indirect=6
s.render.use_persistent_data=True
glow.inputs['Threshold'].default_value=2.87;glow.inputs['Strength'].default_value=.265
w,h=3600,1600
cam=camera('01    /   The last train',(0,0,1.35),(0,10,2.218),24)
side=camera('02    /   No one came back',(3.77,2.34,.813),(.575,8.14,.546),32)
skycam=camera('03    /   Gravity',(-4.79,3.85,.38),(-3.21,12,2.224),19.5)
spawn=V((-3.96,10.283,.0))
with bpy.data.libraries.load(str(ROOT/'blender/Sector.blend'),link=False) as (src,dst):
    dst.collections=[n for n in src.collections if n.startswith('00    /')]
g=dst.collections[0];s.collection.children.link(g)
q=Quaternion(Z,radians(80))
for ob in g.objects:
    ob.rotation_quaternion=q@ob.rotation_quaternion
    ob.location=q@(ob.location+V((60,0,-.034)))+spawn
s['Plan coordinate of G1']='0,58 m / Habitat terrace 04. The model uses the camera as local XY origin.'
s['Survey']='No animation, training, or synthetic locomotion. Standing reference.'
for k in g.objects:
    if k.active_material and 'metal' in k.active_material.name:
        pn=k.active_material.node_tree.nodes['Principled BSDF'];pn.inputs['Roughness'].default_value=.342
view(cam,w,h)
if 'fore' not in args:
    import district
if 'city' not in args:
    import concourse
else:
    b=Batch('Test','Floor')
    b.box((0,7,-.2),(27,14,.4),dark);b.flush()
world((.363,.481,.581),.558)
e=Nodes(s.world);co=e.node('TexCoord').outputs['Normal']
sky=e.noise(co,3.74,8,.37)
col=e.ramp(sky,[(.283,(.037,.079,.111)),(.46,(.101,.164,.225)),(.619,(.282,.394,.497)),(.822,(.706,.799,.866))])
e.plug(e.color((.242,.316,.404),col,e.node('LightPath').outputs[0]),e.n['Background'].inputs[0])
planet(cam,(-144000,-132000,-180000),168600)
# Pale atmosphere and overcast continents.
earthmat=next(m for m in bpy.data.materials if m.name.startswith('Biosphere'))
em=next(n for n in earthmat.node_tree.nodes if n.type=='EMISSION')
old_col=em.inputs[0].links[0].from_socket
en=Nodes(earthmat)
en.plug(en.color(old_col,(.31,.446,.514),.44),em.inputs[0]);em.inputs[1].default_value=1.17
for obj in collection('80    /   Earth').objects:
    if obj.name.startswith('Background stars'):obj.hide_render=True;obj.hide_viewport=True
    if obj.name.startswith('Earth | upper'):obj.hide_render=True;obj.hide_viewport=True
# A warm strip of sunlight cuts across the far arcades.
key=light('December sun',(-5.6,-1.5,7.1),(0,0,0),4.68,(1,.784,.563))
key.data.angle=radians(3.1)
light('Earthshine',(-9,7,1.8),(0,0,0),1.03,(.326,.667,1)).data.angle=radians(21)
light('Sky vault',(-3,13.1,5.7),(-2,7,.4),420,(.56,.753,1),(9,5))
light('Edge of terrace',(-6,13.48,2.29),spawn+Z*.72,137,(1,.821,.569),(2.7,3.4))
light('Near bounce',(-1.78,8,3.9),spawn+Z*.77,82,(.618,.771,1),(3.8,3.4))
light('Seat glint',(2.33,7.93,2.77),(2.3,4,0),108,(.99,.71,.452),(2.65,2.45))
light('Reflected skylight',(.17,2.94,2.812),(3.15,5.381,.691),43,(.82,.878,1),(3.41,2.11))
light('Last light on scarf',(3.79,3.43,1.445),(3.02,5.243,.814),8,(1,.817,.614),(.65,.91))
light('Through the cloud break',(83,365,166),(37,438,25),289500,(1,.685,.366),(31,46))
if 'air' in args or not any(c in args for c in ['city','fore']):
    import strata
s.cycles.samples=56;s.render.use_persistent_data=False
view(cam,w,h)
if not draft:
    print('Saving blend',flush=True)
    save('Solitude',cam,w,h)
s.render.use_persistent_data=True
if 'alt' not in args:shoot(cam,'Solitude',w,h,64)
if 'multi' in args or 'alt' in args:
    shoot(side,'Scarf',3072,1536,52)
    shoot(skycam,'Gravity',3072,1536,56)
