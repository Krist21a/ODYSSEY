from foundry import *
import xml.etree.ElementTree as ET

def rig():
    collection('01   /   ODY-01    •    MuJoCo body transforms')
    tr=np.load(ROOT/'p1/motion.npz')
    bones={}
    for i,name in enumerate(tr['names']):
        if i==0:continue
        name=str(name)
        o=empty(name)
        bones[name]=o
        o['source_body_id']=i;o['parent_index']=int(tr['parent'][i])
        o.rotation_mode='QUATERNION'
        vals=tr['body'][:,i,:].copy()
        for k in range(1,len(vals)):
            if np.dot(vals[k,3:],vals[k-1,3:])<0:vals[k,3:]*=-1
        o.animation_data_create()
        a=bpy.data.actions.new('Dynamics / '+name)
        o.animation_data.action=a
        for j in range(7):
            curve=a.fcurves.new(data_path='location' if j<3 else 'rotation_quaternion',index=j if j<3 else j-3)
            curve.keyframe_points.add(len(vals))
            curve.keyframe_points.foreach_set('co',np.c_[np.arange(len(vals))+1,vals[:,j]].ravel().astype(np.float32))
            for kp in curve.keyframe_points:kp.interpolation='LINEAR'
            curve.update()
        if hasattr(a,'slots') and len(a.slots):
            o.animation_data.action_slot=a.slots[0]
    collection('02   /   G1    •    drives and chassis')
    source=ROOT/'assets/unitree_g1'
    tree=ET.parse(source/'g1.xml')
    files={m.get('name',Path(m.get('file')).stem):source/'assets'/m.get('file') for m in tree.findall('.//mesh[@file]')}
    for child in tree.findall('.//body[@name]'):
        par=bones[child.get('name')]
        for g in child.findall('geom[@class="visual"]'):
            tag=g.get('mesh')
            if tag in ('head_link','logo_link'):continue
            mat0=dark if not any(s in tag for s in ['rubber','ankle_roll','waist_roll']) else rubber
            if any(s in tag for s in ['shoulder_pitch','wrist_yaw','hip_pitch','ankle_pitch','shoulder_yaw']):mat0=gun
            vec=np.fromfile(files[tag],offset=84,dtype=np.dtype([('n','3f'),('v','(3,3)f'),('attr','u2')]))['v'].reshape(-1,3)
            vv,ff=np.unique(vec,axis=0,return_inverse=True)
            me=bpy.data.meshes.new(tag);me.from_pydata(vv.tolist(),[],ff.reshape(-1,3).tolist());me.update()
            bm=bmesh.new();bm.from_mesh(me)
            for e in bm.edges:
                if e.is_manifold:e.smooth=e.calc_face_angle(0)<.56
            for f in bm.faces:f.smooth=True
            bm.to_mesh(me);bm.free();me.materials.append(mat0)
            p=tuple(map(float,g.get('pos','0 0 0').split()))
            finish(bpy.data.objects.new('G1 / '+tag,me),p,None,par)
    return bones

def helmet(t):
    collection('03   /   ODY-01    •    narrow field optical head')
    # Independent optical housing; pose fixed to G1 torso. No fictitious neck DOF.
    p=empty('H01 / sensor pod',(.004,0,.388),None,t)
    for i,(z,r,m) in enumerate([(.301,.058,gun),(.310,.055,alu),(.319,.05,rubber),(.327,.053,dark),(.333,.055,orange)]):
        cyl('Neck coupling',(0,0,z),r,.009,m,'Z',.001,t)
    loft('Helmet pressure vessel',[(-.062,-.008,0,.051,.062),(-.03,-.006,0,.079,.081),(.039,-.004,0,.080,.084),(.075,-.008,0,.069,.076),(.089,-.012,0,.052,.061)],dark,.003,p,exp=.65,n=48)
    loft('Crown | porcelain',[(-.041,-.048,0,.036,.073),(.025,-.031,0,.064,.087),(.059,-.012,0,.085,.083),(.081,-.013,0,.073,.073),(.094,-.019,0,.054,.057),(.097,-.018,0,.032,.037)],white,.0035,p,exp=.70,n=48)
    loft('Infrared seal',[(-.051,.023,0,.044,.059),(-.034,.028,0,.055,.081),(.033,.025,0,.063,.086),(.047,.021,0,.062,.078)],rubber,.0025,p,exp=.54,n=48)
    loft('Black sapphire | continuous visor',[(-.041,.038,0,.041,.062),(-.031,.038,0,.049,.078),(.016,.034,0,.061,.084),(.037,.032,0,.060,.081),(.042,.029,0,.058,.075)],visor,.0027,p,exp=.63,n=64)
    loft('Brow overhang',[(.042,.032,0,.058,.084),(.048,.032,0,.062,.085),(.058,.029,0,.054,.082),(.067,.01,0,.054,.079)],white,.0015,p,exp=.58,n=48)
    loft('Chin | ballistic surround',[(-.069,.003,0,.046,.049),(-.058,.01,0,.055,.067),(-.045,.022,0,.054,.076),(-.041,.025,0,.055,.075)],bone,.002,p,exp=.5)
    arch=[(.0954-.009*(abs(k)/6)**2,.009*k,.021) for k in range(-6,7)]
    hose('Telemetry rail',arch,.0039,dark,p)
    hose('Azimuth slit',[(x+.0035,y,z) for x,y,z in arch],.00115,cyan,p)
    block('Stereo module',(.088,0,-.004),(.017,.119,.043),visor,.008,par=p)
    for side in [-1,1]:
        q=side
        for i,(x,r,m) in enumerate([(.089,.020,void),(.092,.0173,gun),(.0945,.0155,alu),(.096,.0148,void),(.097,.0128,lens),(.0978,.0085,visor),(.0981,.0056,lens)]):
            cyl('Stereo / optic barrel',(x,.035*q,-.004),r,.0037 if i<5 else .0025,m,'X',.00042,p,56)
        for x,z,rr in [(.09965,.0003,.00125),(.0996,-.006,.00056)]:
            cyl('Optical glint',(x,.035*q-.003,z),rr,.0007,cyan,'X',0,p,18)
        block('Lens index',(.086,q*.060,.021),(.004,.005,.0023),lamp,.00045,(0,0,q*.45),p)
        for y,r,depth,m in [(.080,.043,.014,dark),(.088,.039,.013,gun),(.095,.036,.005,orange),(.098,.029,.006,titan),(.102,.026,.004,white)]:
            cyl('Aural array',(-.017,q*y,.001),r,depth,m,'Y',.0017,p,48)
        for a in range(6):
            an=a*pi/3
            bolt((-.017+.0316*sin(an),.098*q,.001+.0316*cos(an)),.00165,'Y',p,dark)
        for j in range(4):
            block('Array port',(-.028+.006*j,q*.104,.001),(.0026,.0018,.013),dark,.0006,(0,-.20,0),p)
        for i in range(3):
            block('Crown vent',(-.038+i*.008,q*.049,.0885),(.004,.014,.003),gun,.001,(-q*.37,0,0),p)
        hose('Visor perimeter lead',[(-.03,q*.078,-.028),(-.06,q*.065,-.04),(-.071,q*.049,-.084),(-.06,q*.044,-.11)],.005,gun,p)
        for j in range(3):
            block('Heat sink',(.072,q*(.014+j*.006),-.051),(.006,.003,.011),void,.0006,(0,.65,0),p)
        block('Probe base',(-.079,.05*q,.008),(.025,.021,.048),dark,.004,par=p)
        if q<0:
            rail('Telemetry whip',(-.083,.05*q,.025),(-.101,.05*q,.121),.003,gun,p)
            rail('Whip socket',(-.083,.05*q,.025),(-.090,.05*q,.061),.006,titan,p)
            cyl('Tx tip',(-.101,.05*q,.121),.0032,.005,orange,'Z',.00035,p)
    block('Range gate',(.095,0,-.007),(.004,.013,.021),gun,.0015,par=p)
    for z,r in [(-.002,.0034),(-.012,.0025)]:cyl('Time of flight',(.097,0,z),r,.001,lens,'X',.0003,p,24)
    block('I.D. line',(.08,0,.059),(.011,.016,.002),orange,.0008,(0,.53,0),p)
    block('Voice pickup',(.072,0,-.05),(.008,.019,.008),rubber,.0015,(0,-.58,0),p)
    block('Voice pickup',(.076,0,-.049),(.002,.012,.002),titan,.00035,(0,-.58,0),p)

def torso(t,p):
    collection('04   /   ODY-01    •    pressure jacket and systems')
    loft('Cuirass | interface',[(.072,0,0,.066,.06),(.130,.008,0,.074,.079),(.207,.009,0,.083,.104),(.256,.005,0,.082,.100),(.291,.001,0,.069,.075)],gun,.003,t)
    loft('Upper thorax | monocoque',[(.158,.013,0,.076,.084),(.201,.014,0,.081,.107),(.254,.014,0,.078,.105),(.277,.011,0,.071,.095),(.297,.004,0,.064,.072)],white,.0038,t,exp=.55,n=40)
    # layered breast plate
    face('Pectoral recess',[(-.079,.240),(-.069,.252),(.069,.252),(.079,.240),(.066,.191),(.042,.178),(-.045,.178),(-.066,.192)],.092,.009,dark,.002,t)
    face('Pectoral shield',[(-.076,.239),(-.066,.249),(.065,.249),(.075,.239),(.062,.194),(.04,.181),(-.042,.181),(-.062,.194)],.098,.008,white,.0022,t)
    marking('ODY-01',(.1023,0,.223),.028,dark,t,scale=.9,spacing=1.06)
    marking('A S T E R I A    /    E V A',(.1024,.001,.200),.006,gun,t,scale=.88)
    for side in [-1,1]:
        for y,z in [(.062,.238),(.051,.197)]:bolt((.1023,y*side,z),.00235,'X',t,titan)
        block('Pectoral indicator',(.085,side*.077,.263),(.007,.023,.0065),dark,.001,(0,.25,0),t)
        block('Link heartbeat',(.088,side*.077,.264),(.003,.017,.003),cyan,.0007,(0,.25,0),t)
        for j in range(4):
            block('Clavicle ports',(.082-j*.0025,side*(.041+.006*j),.276),(.003,.0025,.016),dark,.00075,(0,-.44,side*.22),t)
        block('Shoulder lock',(-.005,.097*side,.247),(.091,.019,.054),orange,.006,par=t)
        for k in range(3):
            hose('Soft lines',[(.055,(.069+k*.005)*side,.164),(.049,(.081+k*.005)*side,.124),(.032,(.075+k*.005)*side,.087),(.028,(.059+k*.005)*side,.061)],.0036,orange if k==1 else rubber,t)
    for q in [-1,1]:
        for i in range(4):
            block('Thoracic rib',(.029,q*(.077+i*.005),.065+.023*i),(.073,.012,.014),titan,.003,(0,-.1,.21*q),t)
        for k in range(3):
            block('Shoulder load index',(.038+k*.006,.086*q,.244),(.003,.006,.028),void,.0003,(0,.20,0),t)
        rail('Lateral piston',(.032,.048*q,-.011),(.055,.069*q,.119),.0095,titan,t)
        rail('Lateral sleeve',(.044,.059*q,.054),(.056,.069*q,.119),.012,rubber,t)
        cyl('Hip torque tube',(0,.091*q,-.096),.043,.062,gun,'Y',.004,p)
    for j in range(3):
        cyl('Rotary seal',(0,0,.006+j*.015),.053-j*.001,.012,gun if j!=1 else alu,'Z',.002,p)
    for i in range(3):
        z=.055+i*.033;rx=.067+i*.006
        loft('Articulated abdomen',[(z,.003,0,rx,.059+.006*i),(z+.019,.008,0,rx+.003,.064+.006*i),(z+.028,.004,0,rx+.004,.066+.006*i)],bone if i==2 else titan,.0017,t,exp=.70)
        block('Abdominal spine',(rx+.011,0,z+.015),(.009,.029,.022),dark,.002,par=t)
        block('Abdominal marker',(rx+.016,0,z+.015),(.002,.013,.002),orange if i==2 else alu,.00045,par=t)
    block('Power bus',(-.084,0,.202),(.063,.162,.197),dark,.019,par=t)
    block('Backpack | life support',(-.113,0,.208),(.048,.154,.175),bone,.015,par=t)
    for side in [-1,1]:
        block('Pack lug',(-.133,.061*side,.206),(.019,.022,.143),titan,.004,par=t)
        block('Pack latch',(-.145,.061*side,.25),(.008,.027,.025),orange,.003,par=t)
    for i in range(10):block('Pack exchanger',(-.137,0,.156+i*.008),(.009,.077,.0045),gun,.001,par=t)
    marking('01',(-.138,0,.26),.046,dark,t,orient='-X')
    loft('Pelvic harness',[(-.122,0,0,.058,.058),(-.097,.001,0,.064,.070),(-.055,0,0,.067,.075),(-.024,0,0,.061,.069)],white,.003,p)
    loft('Utility belt',[(-.05,.0,0,.07,.076),(-.02,0,0,.067,.072)],gun,.0018,p,exp=.6)
    block('Lock plate',(.069,0,-.039),(.012,.060,.035),titan,.004,par=p)
    block('Lock release',(.076,0,-.038),(.005,.037,.021),orange,.002,par=p)
    for y in [-.024,.024]:bolt((.075,y,-.039),.0024,'X',p)

def limbs(bones,side):
    q=side
    get=lambda tag:bones[('left_' if q==1 else 'right_')+tag+'_link']
    orient='Y' if q==1 else '-Y'
    def hub(par,x,y,z,r):
        for ratio,off,m in [(1,0,rubber),(.90,.003,gun),(.77,.006,alu),(.69,.0067,dark),(.54,.008,titan),(.37,.009,gun),(.30,.010,orange)]:
            cyl('Drive / output stage',(x,q*(y+off),z),r*ratio,.005,m,'Y',.0008,par,40)
        for i in range(6):
            a=2*pi*i/6
            bolt((x+r*.61*cos(a),q*(y+.009),z+r*.61*sin(a)),.00185,'Y',par,alu)
    top=get('shoulder_roll')
    loft('Deltoid | hard shell',[(-.071,0,.001*q,.044,.043),(-.031,0,.004*q,.052,.052),(.014,-.001,.006*q,.053,.053),(.035,-.008,.004*q,.04,.040),(.044,-.009,.003*q,.027,.030)],white,.003,top,exp=.76,n=36)
    loft('Hi vis band',[(-.058,0,.003*q,.049,.050),(-.044,0,.003*q,.052,.052)],orange,.0014,top,exp=.74,n=36)
    hub(top,0,.055,0,.029)
    marking('01' if q<0 else '02',(.053,0,-.023),.025,dark,top)
    arm=get('shoulder_yaw')
    loft('Upper arm',[(-.070,.008,0,.035,.036),(-.03,.004,0,.040,.040),(.019,.001,0,.042,.041)],bone,.0024,arm)
    for j in range(3):block('Brachial fins',(.043,0,-.017-j*.008),(.004,.034,.003),gun,.0007,par=arm)
    fore=get('elbow')
    hub(fore,0,.037,0,.033)
    loft('Ulna / guard',[(.023,0,0,.033,.035),(.044,.002,0,.040,.042),(.09,.006,0,.037,.038),(.112,.009,0,.034,.034)],white,.002,fore,rot=(0,pi/2,0))
    block('Sleeve index',(.072,q*.04,-.004),(.049,.006,.017),gun,.002,par=fore)
    for j in range(4): block('Fuel indicator',(.056+j*.01,q*.0435,-.004),(.005,.001,.009),cyan if j<2 else titan,.00035,par=fore)
    wrist=get('wrist_roll')
    cyl('Cuff',(.025,0,0),.034,.031,gun,'X',.0015,wrist)
    cyl('Cuff band',(.034,0,0),.0346,.007,orange,'X',.00065,wrist)
    hand=get('wrist_pitch')
    cyl('Wrist ring',(.045,0,0),.032,.026,bone,'X',.002,hand)
    hub(hand,0,.027,0,.022)
    hh=get('wrist_yaw')
    block('Palm guard',(.073,.008*q,-.031),(.054,.044,.012),bone,.005,(0,-.045,0),hh)
    hip=get('hip_roll');hub(hip,.027,.052,-.025,.042)
    face('Hip shield',[(-.026,.003),(.025,.003),(.034,-.027),(.032,-.078),(.015,-.105),(-.024,-.099),(-.032,-.068)],.077,.018,bone,.004,hip)
    for i in range(3):block('Hip vent',(.085,0,-.066-.007*i),(.004,.038,.0038),rubber,.0006,par=hip)
    marking('A1',(.0864,0,-.031),.020,gun,hip)
    thigh=get('hip_yaw')
    loft('Quadricep', [(-.16,-.068,0,.047,.048),(-.119,-.050,0,.056,.053),(-.059,-.023,0,.058,.056),(-.018,-.006,0,.055,.054)],white,.004,thigh,exp=.69,n=32)
    block('Leg rail',(.014,0,-.098),(.019,.061,.127),bone,.008,(0,.417,0),thigh)
    block('Leg rail insert',(.024,0,-.101),(.004,.017,.093),titan,.001,(0,.417,0),thigh)
    block('Leg rail index',(.029,0,-.093),(.002,.012,.016),orange,.0005,(0,.417,0),thigh)
    block('Lateral inlay',(-.039,q*.052,-.083),(.029,.007,.105),dark,.003,(0,.414,0),thigh)
    block('Lateral signal',(-.048,q*.056,-.101),(.012,.002,.047),orange,.0008,(0,.414,0),thigh)
    knee=get('knee');hub(knee,0,.039,0,.038)
    face('Patella',[(-.024,.031),(.024,.031),(.035,.012),(.028,-.034),(.019,-.051),(-.019,-.051),(-.028,-.034),(-.035,.012)],.048,.041,white,.008,knee)
    for y in [-.021,.021]:bolt((.069,y,.006),.003,'X',knee)
    block('Patella cap',(.069,0,-.019),(.004,.035,.006),orange,.001,par=knee)
    loft('Tibia | shell',[(-.253,.004,0,.034,.029),(-.208,.006,0,.041,.037),(-.102,.008,0,.047,.044),(-.053,.011,0,.046,.043)],bone,.003,knee,exp=.65)
    face('Shin guard',[(-.031,-.068),(.031,-.068),(.029,-.13),(.018,-.209),(.010,-.232),(-.010,-.232),(-.018,-.209),(-.029,-.13)],.048,.020,white,.004,knee)
    for j in range(5):block('Shin exchanger',(.058,0,-.092-j*.009),(.0026,.035-j*.001,.003),dark,.0005,par=knee)
    marking('L' if q>0 else 'R',(.0584,0,-.166),.026,gun,knee)
    for k in range(2):
        hose('Return line',[(-.030,.021*q,-.050),(-.048-k*.009,.028*q,-.095),(-.052-k*.009,.029*q,-.173),(-.022,.019*q,-.273)],.0046,gun if not k else rubber,knee)
    ankle=get('ankle_pitch');hub(ankle,-.004,.023,0,.021)
    foot=get('ankle_roll')
    block('Heel lock',(-.046,0,.001),(.037,.074,.034),titan,.007,par=foot)
    block('Toe cap',(.095,0,-.004),(.089,.076,.043),white,.012,(0,.088,0),foot)
    block('Tread',(.04,0,-.023),(.204,.079,.020),rubber,.007,par=foot)
    for j in range(3):block('Toe grooves',(.088+j*.01,0,.017-j*.00088),(.004,.046,.0028),gun,.0006,(0,.088,0),foot)
    block('Foot signal',(.117,q*.038,-.009),(.028,.003,.009),orange,.001,par=foot)

def build_robot():
    b=rig();t=b['torso_link'];helmet(t);torso(t,b['pelvis'])
    collection('05   /   ODY-01    •    plating and actuators')
    for q in [-1,1]:limbs(b,q)
    scene.frame_set(49);bpy.context.view_layer.update()
    assert abs(b['torso_link'].matrix_world.translation.z-.833)<.004,b['torso_link'].matrix_world.translation
    return b
