from kit import *
def planet(cam,off,r):
    bpy.context.view_layer.update()
    rot=cam.rotation_euler.to_quaternion()
    center=cam.location+rot@V(off);rad=r
    m=bpy.data.materials.new('Biosphere | Blue Marble / procedural cloud layer')
    m.use_nodes=True;n=m.node_tree.nodes;l=m.node_tree.links;n.clear()
    def node(t,x,y):
        o=n.new(t);o.location=x,y;return o
    def ramp(inp,x,y,arr):
        o=node('ShaderNodeValToRGB',x,y);r=o.color_ramp
        r.elements.remove(r.elements[1])
        for i,(pos,v) in enumerate(arr):
            el=r.elements.new(pos) if i else r.elements[0];el.position=pos;el.color=(*v,1.)
        l.new(inp,o.inputs[0]);return o.outputs[0]
    coord=node('ShaderNodeTexCoord',-1350,0)
    ocean=node('ShaderNodeTexImage',-1050,470)
    ocean.image=bpy.data.images.load(str(ROOT/'assets/earth.png'))
    l.new(coord.outputs['UV'],ocean.inputs[0])
    land=node('ShaderNodeMixRGB',-715,525);land.blend_type='ADD'
    land.inputs[0].default_value=1;land.inputs[2].default_value=(.003,.058,.155,1)
    l.new(ocean.outputs[0],land.inputs[1])
    cloud=node('ShaderNodeTexNoise',-1070,10)
    cloud.inputs['Scale'].default_value=24;cloud.inputs['Detail'].default_value=11
    cloud.inputs['Roughness'].default_value=.633;cloud.inputs['Distortion'].default_value=.91
    l.new(coord.outputs['Generated'],cloud.inputs['Vector'])
    mask=ramp(cloud.outputs['Fac'],-828,80,[(.407,(0,0,0)),(.487,(.055,.055,.055)),(.545,(.58,.58,.58)),(.617,(1,1,1))])
    comp=node('ShaderNodeMixRGB',-486,280);comp.inputs[2].default_value=(.67,.82,1,1)
    l.new(mask,comp.inputs[0]);l.new(land.outputs[0],comp.inputs[1])
    view=node('ShaderNodeLayerWeight',-851,-340);view.inputs['Blend'].default_value=.5
    glow=ramp(view.outputs['Facing'],-567,-215,[(0,(0,0,0)),(.36,(.002,.023,.048)),(.65,(.018,.094,.24)),(.82,(.03,.30,.80)),(.947,(.21,.77,1.6)),(.99,(1.0,1.87,2.13))])
    total=node('ShaderNodeMixRGB',-135,186);total.inputs[0].default_value=1.;total.blend_type='ADD'
    l.new(glow,total.inputs[2]);l.new(comp.outputs[0],total.inputs[1])
    out=node('ShaderNodeOutputMaterial',402,153)
    em=node('ShaderNodeEmission',153,145);em.inputs[1].default_value=.55
    l.new(total.outputs[0],em.inputs[0]);l.new(em.outputs[0],out.inputs[0])
    bpy.ops.mesh.primitive_uv_sphere_add(segments=400,ring_count=240,radius=rad,location=center)
    o=bpy.context.object;o.name='EARTH  /  compositional scale';o.rotation_euler=(1.23,.54,2.35)
    for c in tuple(o.users_collection):c.objects.unlink(o)
    coll_now=collection('80    /   Earth');coll_now.objects.link(o)
    for f in o.data.polygons:f.use_smooth=True
    o.data.materials.append(m);o.visible_shadow=False;o.visible_diffuse=False
    o['credit']='NASA GSFC Scientific Visualization Studio, Reto Stöckli and Robert Simmon. Clouds and limb are procedural.'
    atmos=bpy.data.materials.new('Atmosphere | grazing scattering');atmos.use_nodes=True
    n=atmos.node_tree.nodes;l=atmos.node_tree.links;n.clear()
    view=node('ShaderNodeLayerWeight',-820,0)
    strength=ramp(view.outputs['Facing'],-565,0,[(0,(0,0,0)),(.809,(.30,.96,2.2)),(.830,(.03,.30,.87)),(.873,(.004,.067,.18)),(.956,(.003,.009,.025)),(1,(0,0,0))])
    glow=node('ShaderNodeEmission',-280,0)
    l.new(strength,glow.inputs[0])
    trans=node('ShaderNodeBsdfTransparent',-280,150);score=node('ShaderNodeAddShader',-25,40)
    l.new(trans.outputs[0],score.inputs[0]);l.new(glow.outputs[0],score.inputs[1])
    out=node('ShaderNodeOutputMaterial',210,80);l.new(score.outputs[0],out.inputs[0])
    atm=o.copy();atm.data=o.data.copy();atm.name='Earth | upper limb';coll_now.objects.link(atm)
    atm.scale=(1.010,)*3;atm.data.materials[0]=atmos
    # Near-side fog must taper to transparent over the centre of the disc.
    strength.node.color_ramp.elements.new(.80).color=(0,0,0,1)

    rng=random.Random(805)
    v=[];f=[]
    for j in range(3400):
        z=-68000;x=rng.uniform(-32000,32000);y=rng.uniform(-15000,18000);r=rng.uniform(1.8,7.6) if j%163 else 16.
        i=len(v);v.extend([tuple(cam.location+rot@(3.5*V((x+dx,y+dy,z)))) for dx,dy in [(-r,0),(0,-r),(r,0),(0,r)]])
        f.append((i,i+1,i+2,i+3))
    points=raw('Background stars',v,f,[mat('Stars',(.64,.78,1),em=3.6)],group='80    /   Earth')
    points.visible_shadow=False;points.visible_diffuse=False
