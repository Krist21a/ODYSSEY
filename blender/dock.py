from bay import *
def crate(name,at,angle=0,scale=1,code='07',accent=oxide,cables=False):
    p=empty(name,at,(0,0,angle));p.scale=(scale,)*3
    block('Cargo / pressure case',(0,0,0),(.418,.607,.385),navy,.035,par=p)
    for z in [-.187,.189]:
        block('Impact seal',(0,0,z),(.454,.627,.051),rubber,.016,par=p)
        block('Retainer',(0,0,z*1.037),(.458,.632,.021),titan,.007,par=p)
    for side in [-1,1]:
        q=empty('Docking face',(0,0,0),(0,0,pi if side<0 else 0),p)
        block('Crush panel',(.206,0,.0),(.032,.552,.322),accent,.013,par=q)
        block('Registration well',(.224,0,.0),(.009,.348,.254),dark,.004,par=q)
        block('Serial plate',(.232,0,.001),(.009,.320,.224),bone,.003,par=q)
        marking('C-'+code,(.237,-.009,.022),.111,dark,q,scale=.87)
        marking('S E A L E D    /    A S T E R I A',(.237,-.008,-.053),.016,dark,q,scale=.90)
        for i in range(32):
            block('Data Matrix strip',(.237,-.056+.00374*i,-.08),(.0006,.00085*(1+(i*7)%4),.022),dark,par=q)
        block('Load marker',(.237,.116,.09),(.002,.06,.014),void,.0004,par=q)
        block('Latch check',(.238,.116,.09),(.002,.041,.005),amber,.0004,par=q)
        for qy in [-1,1]:
            y=qy*.264
            block('Bumper',(.213,y,0),(.055,.065,.423),dark,.014,par=q)
            block('Cleat',(.243,y,0),(.021,.043,.275),gun,.008,par=q)
            block('Case latch',(.244,y,.10),(.037,.053,.069),titan,.006,par=q)
            block('Closure',(.263,y,.10),(.009,.037,.04),yellow,.002,par=q)
            for zz in (-.127,.125):bolt((.226,.195*qy,zz),.006,'X',q)
        block('End plate',(0,.307,0),(.376,.025,.30),accent,.008,par=q)
        block('Handle cup',(0,.325,0),(.246,.015,.109),rubber,.005,par=q)
        rail('Carry handle',(-.115,.35,0),(.115,.35,0),.013,alu,q)
        for k in [-1,1]:block('Cleat',(k*.115,.337,0),(.026,.049,.056),titan,.004,par=q)
        marking('A S T E R I A',(0,.321,.093),.026,white,q,orient='Y')
    for j in range(8):block('Stack ribs',(-.139+j*.039,0,.198),(.012,.393,.026),dark,.004,par=p)
    if not cables:return p
    for side in [-1,1]:
        for xx in [-1,1]:
            a=(xx*.144,side*.237,.214)
            b=(xx*.104,side*.207,.68)
            block('Anchor lug',a,(.054,.056,.063),titan,.008,par=p)
            cyl('Lug pin',a,.013,.074,orange,'X',.002,p)
            rail('Lift strap',a,b,.009,gun,p)
            rail('Outer sleeve',(a[0]*.958,a[1]*.977,.28),(a[0]*.927,a[1]*.963,.34),.012,orange,p)
            block('Hoist lug',b,(.071,.063,.071),gun,.009,par=p)
        block('Grapple',(0,side*.207,.711),(.300,.078,.082),bone,.014,par=p)
        for h in [-1,1]:
            rail('Coupling',(h*.101,side*.207,.71),(h*.101,-side*.022,.813),.022,titan,p)
    block('Equalizer',(0,0,.781),(.32,.226,.127),gun,.027,par=p)
    block('Linear motor',(0,0,.819),(.27,.18,.136),oxide,.021,par=p)
    for i in [-1,1]:
        cyl('Return pulley',(0,.121*i,.804),.073,.044,titan,'Y',.008,p)
        cyl('Return cap',(0,.149*i,.804),.043,.017,gun,'Y',.004,p)
        rail('Winch cable',(.06*i,0,.835),(.06*i,0,2.15),.01,gun,p)
    block('Carriage',(0,0,2.09),(.49,.48,.269),titan,.033,par=p)
    block('Shuttle',(0,0,2.228),(.623,.596,.141),oxide,.021,par=p)
    for i in range(-3,4):
        block('Carriage vent',(.249,.041*i,2.075),(.011,.026,.146),dark,.003,par=p)
    return p
def load_zone():
    collection('09   /   Transfer rail    •    witness load C-07')
    crate('C-07 / standby fixture',(.521,.971,1.015),-.21,1,'07',oxide,True)
    for q in [-1,1]:
        block('Hoist beam',(.52+q*.205,0,3.41),(.123,8.91,.251),satin,.012)
        block('Hoist flange',(.52+q*.205,0,3.288),(.207,8.91,.035),titan,.006)
        block('Guide line',(.52+q*.274,0,3.446),(.017,8.91,.031),orange,.003)
        for y in range(-4,5):block('Stiffener',(.52+q*.205,y,3.644),(.097,.103,.296),dark,.01)
    for x,y,n in [(-2.22,-1.384,2),(-2.178,-2.30,1),(-1.81,3.46,2),(-.74,3.58,1),(1.174,3.6,2)]:
        for h in range(n):
            crate('Stores', (x,y,.292+.578*h),-.095,1.35,str(random.randint(11,90)),oxide if h==1 else hull)
    for sign in (-1,1):
        block('Metering tower',(-1.45,sign*2.751,1.45),(.429,.43,2.9),navy,.044)
        block('Metering fascia',(-1.207,sign*2.751,1.6),(.058,.373,2.31),hull,.019)
        block('Stripe',(-1.169,sign*2.751,2.31),(.034,.376,.197),oxide,.004)
        marking('03',(-1.148,sign*2.751,2.31),.142,mark)
        block('Line',(-1.17,sign*2.751,1.63),(.037,.041,.85),lamp,.005)
        for i in range(7):
            block('Pump rib',(-1.168,sign*2.751,.60+.051*i),(.049,.30,.024),gun,.004)
        for k in range(3):rail('Power',(-1.477+.068*k,sign*2.5,.025),(-1.477+.068*k,sign*2.5,2.85),.027,titan if k else orange)
def photography():
    collection('10   /   Photography   •   lighting')
    area('Starboard / book light',(1.02,-1.28,2.43),(.0,.0,.876),28,.74,1.32,(1,.82,.59))
    area('Aft / sky strip',(-1.65,.86,2.61),(0,0,.77),204,1.36,.68,(.41,.76,1.0))
    area('Grazing / amber',(-.86,-1.49,1.32),(0,0,.84),17,.22,1.44,(1,.32,.080))
    area('Outboard / long soft reflection',(.44,1.845,1.55),(0,0,1),23,.41,1.89,(.39,.67,1))
    area('Eyeline / travel', (2.1,.16,1.36),(0,0,1.00),8,.9,.11,(.80,.91,1))
    area('Bay / work lights',(-.452,-1.89,3.5),(-2.34,-2.4,1.3),83,.52,2,(.51,.72,1))
    area('Bay / work lights',(.6,2.77,3.4),(0,3,.15),95,2,.44,(.55,.79,1))
    area('Bay / access',(-1.66,1.07,2.76),(-3.6,1.45,1.98),68,2,.86,(.48,.71,1))
    area('Deck grazing',(-2,0,.49),(0,0,0),10,2.6,.29,(.33,.7,1))
    area('Cargo status',(.036,1.4,2.23),(.44,.9,.47),19,.4,.5,(1,.50,.20))
    collection('11   /   Photography   •   cameras')
    cams={}
    cams['Bay']=camera('01  /  CARGO-03',(2.61,-1.32,.65),(.0,.29,.695),34,5.6)
    cams['Portrait']=camera('02  /  OPTICS',(1.17,-.72,1.26),(.04,.034,1.18),73,7.1)
    cams['Hero']=camera('03  /  ODY-01',(1.68,-1.39,.97),(.0,.128,.968),49,4.8)
    cams['Hangar']=camera('04  /  ASTERIA',(3.42,-1.64,1.16),(-.64,.026,1.10),26,7)
    cams['Check']=camera('05  /  REACH',(1.48,-2.65,1.21),(.25,.27,.705),36,5)
    cams['Dawn']=camera('06  /  TERMINATOR',(1.66,-.80,.984),(-.04,-.11,1.047),49,3.6)
    scene.use_nodes=True
    nt=scene.node_tree;nt.nodes.clear()
    source=nt.nodes.new('CompositorNodeRLayers');source.location=(-540,20)
    glow=nt.nodes.new('CompositorNodeGlare');glow.glare_type='FOG_GLOW';glow.quality='HIGH';glow.location=(-220,20)
    glow.inputs['Threshold'].default_value=1.55;glow.inputs['Strength'].default_value=.24;glow.inputs['Size'].default_value=.48
    final=nt.nodes.new('CompositorNodeComposite');final.location=(95,20)
    nt.links.new(source.outputs[0],glow.inputs[0]);nt.links.new(glow.outputs[0],final.inputs[0])
    return cams
def build_bay():
    floor();aft();panels();load_zone();planet()
    return photography()
