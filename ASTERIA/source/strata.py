from patina import *
def vol(nm,centre,sz,tone,rate,rad=0):
    m=bpy.data.materials.new(nm);e=Nodes(m,True);calc=e.calc
    pos=e.node('NewGeometry').outputs['Position']
    g=e.node('TexCoord').outputs['Generated']
    x,y,z=e.vector(g)
    def add(a,b):return calc('ADD',a,b)
    def sub(a,b):return calc('SUBTRACT',a,b)
    def mul(a,b):return calc('MULTIPLY',a,b)
    def sq(a):return mul(a,a)
    def clip(a):return calc('MAXIMUM',0,a)
    if not rad:
        height=clip(sub(1,sq(sub(mul(z,2),1))))
        noise=e.noise(e.mapping(pos,(.025,.033,.103)),1,5,.36)
        breakup=e.ramp(noise,[(.28,.0),(.413,.067),(.501,.207),(.679,1.0),(.79,1)])
        density=mul(rate,mul(height,breakup))
    else:
        shift=sub(x,mul(.46,z))
        dx=mul(sub(shift,.261),4.13)
        dy=mul(sub(y,mul(.19,z)),2.11)
        d=add(sq(dx),sq(sub(dy,.844)))
        fall=sq(clip(sub(1,mul(d,add(.883,mul(12.44,sq(z)))))))
        ripple=e.noise(e.mapping(pos,(.026,.027,.056)),1,3)
        f=e.node('CombineXYZ');e.plug(shift,f.inputs[0]);e.plug(dy,f.inputs[1])
        shafts=e.noise(f.outputs[0],19,4,.025)
        fall=mul(fall,e.ramp(shafts,[(.312,.047),(.449,.258),(.586,.755),(.777,1.3)]))
        density=mul(rate,mul(mul(add(.283,ripple),fall),mul(sq(z),clip(sub(1,sq(sq(sq(z))))))))
    k=e.node('VolumePrincipled')
    k.inputs['Color'].default_value=(.081,.084,.09,1)
    k.inputs['Emission Color'].default_value=(*tone,1)
    e.plug(mul(density,.004 if rad else .212),k.inputs['Density'])
    e.plug(density,k.inputs['Emission Strength'])
    out=e.node('OutputMaterial');e.plug(k.outputs['Volume'],out.inputs['Volume'])
    m.cycles.emission_sampling='NONE'
    b=Batch('30    /   Weather',nm)
    b.box(centre,sz,m)
    ob=b.flush();ob.visible_shadow=False;ob.visible_diffuse=False
    ob.display_type='WIRE'
vol('Valley fog',(0,286,-29),(710,361,73),(.471,.623,.731),.00561)
vol('Water vapour',(0,502,9),(948,471,83),(.722,.804,.878),.00127)
vol('Shaft through the crown',(16,408,91),(282,158,238),(1,.791,.536),.049,1)
s.cycles.volume_step_rate=1.2;s.cycles.volume_max_steps=182
