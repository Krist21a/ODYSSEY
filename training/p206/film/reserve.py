"""Full, uncut 20 m additional low-speed trial. Run from training with -B p206/film/reserve.py [--check]."""
from make import *
import flat
MOVIE=O/'Reserve.mp4'
SEED=2168200
SRC=R/'reserve'/f'{SEED}_1.npz'
def view(room,a,k):
    t=k*.02
    r=a['r'];c=a['case'];q=a['qpos'][k]
    feet=(8<=t<22 or 33<=t<50.8)
    stage='起步' if t<2. else '巡航' if t<51.8 else '减速停靠' if t<r['rest'] else '停稳'
    im,d=canvas('20 m 无柜长道  ·  低速探索',f'原速  1.0×     /     {t:05.2f} s','P2.0.6    /    RESERVE')
    text(d,36,128,'全程侧视    /    '+stage,27,GREEN,True)
    text(d,948,128,'指令    %.2f m/s'%c['request'],23,SUB,anc='rm')
    text(d,972,128,'足部特写' if feet else '正视    /    质心投影',27,BLUE,True)
    text(d,1884,128,'局部航向反馈',23,SUB,anc='rm')
    x,y=a['cx'][k],a['cy'][k]
    aim=np.array([x+.06,y,.68])
    im.paste(room.get(a,k,angle(aim,-103.,3.23,7.,31.),cabinet=False),(36,164))
    cam=angle(np.array([x+.055,y,.20]),-111.,1.16,10.,30.) if feet else angle(aim,-5.,3.23,7.,31.)
    im.paste(room.get(a,k,cam,cabinet=False,marker=not feet),(972,164))
    text(d,36,794,'前向位置    %.3f m'%q[0],24,FG)
    text(d,1884,794,'横向位置    %+.1f cm'%(q[1]*100),24,FG,anc='rm')
    d.line((36,846,1884,846),fill=LINE,width=5)
    u=36+round(1848*np.clip(q[0]/c['dist'],0,1))
    d.line((36,846,u,846),fill=GREEN,width=5)
    for j in range(21):
        v=36+round(1848*j/20.)
        h=10 if j%5==0 else 5
        d.line((v,846-h,v,846+h),fill=SUB,width=2)
    d.ellipse((u-7,839,u+7,853),fill=GREEN)
    text(d,36,926,'巡航统计',24,SUB)
    text(d,312,926,'速度   %.3f m/s'%r['cruise'],26,GREEN,True)
    text(d,806,926,'触地脚距   %.1f cm'%r['step_cm'],26,FG)
    text(d,1344,926,'步频   %.1f 步/分'%r['cadence'],26,FG)
    bottom(d,'附加低速试验，步子更短。采用新种子，与原长道测试不做逐例比较。','种子 %d    /    9.81 m/s²'%SEED)
    return im
def run():
    with np.load(SRC) as z:room=Room({'case':json.loads(str(z['scenario']))},912,586)
    try:
        # Reuse the flat replay validator, routing the filename lookup for this process only.
        prior=flat.location
        try:
            flat.location=lambda seed:'reserve'
            a=flat.load(SEED,'1')
        finally:flat.location=prior
        a['cy']=smooth(a['qpos'][:,1],13)
        cfg=read(R/'reserve_choice.json')
        assert cfg['local']==1 and a['case']['request']==cfg['request']==.38
        assert a['case']['dist']==20 and a['case']['period']==cfg['period']
        assert a['r']['success'] and not a['r']['fall'] and a['r']['stable']
        a['src']['policy']='P206 + Local'
        ticks=range(0,len(a['time']),2)
        shot=dict(columns=[0,0],start_tick=0,frames=len(ticks),stride=2,last_tick=ticks[-1])
        movie=Film(MOVIE,dict(inputs=[a['src']],shots=[shot],config=cfg,
             code={p.relative_to(T).as_posix():sha(p) for p in [O/'make.py',O/'flat.py',O.parent/'control206.py',O.parent/'endurance.py',T/'p20/arm/audit.py',R/'reserve_choice.json']},
             note='First fresh seed, full trial. Both views are synchronized 50 Hz ticks 2*f sampled at 25 fps. Last frame at 56.04s spans the end at 56.06s. Left view continuous, right cuts to foot closeups 8-22s and 33-50.8s. No cabinet, no speed changes. Separate exploratory speed and seed set.'),BOOK)
        for k in ticks:
            im=view(room,a,k)
            if k in (48,700,2650,ticks[-1]):im.save(O/f'Reserve_{k}.jpg',quality=95,subsampling=0)
            movie.append(im)
        movie.close()
    finally:room.close()
def check():
    assert verify(MOVIE,BOOK/'Reserve')==read(BOOK/'Reserve.qc.json')
    m=read(BOOK/'Reserve.json')
    for k,v in m['code'].items():assert sha(T/k)==v
    with np.load(SRC) as z:
        np.testing.assert_allclose(z['time'][::2],np.arange(m['frames'])/25,rtol=0.,atol=1.e-8)
        assert 0<=m['duration']-z['time'][-1]<.041
    print('Reserve.mp4 verified',m['frames'],m['duration'])
if __name__=='__main__':
    if '--check' in sys.argv:check()
    else:run()
