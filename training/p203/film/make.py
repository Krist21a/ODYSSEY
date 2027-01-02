"""P2.0.3 real-time comparison. Run from training with -B. Never changes source trajectories."""
from pathlib import Path
from functools import lru_cache
import argparse, json, sys, subprocess, time, sqlite3, zlib, hashlib
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg as ff

OUT=Path(__file__).resolve().parent
T=OUT.parents[1]
sys.path[:0]=[str(T/'p201'),str(T)]
from film201 import View, angle, human_data as _human, text, BOX, norm, sha, read, npz, smooth, sat
from p202.lab.force import replay,origin
from p202.lab.metrics import measure
from measures201 import metrics

ARCHIVE=T/'p201/run/release'
FF=ff.get_ffmpeg_exe()
FILM=OUT/'BodyAndReach.mp4'
KEYS=['08_04','16_33','18_02']
NAMES=['P2.0.1','P2.0.2','P2.0.3','真人动捕']
TITLE=['提前抬臂','动态收步','全身协调','CMU']
BG='#08131e'
INK='#eaf4fc'
FAINT='#a0b5c8'
LINE='#32475a'
TEAL='#69f6ce'
BLUE='#75caff'
GOLD='#ffc37e'
COL=['#bdd0e1','#8ec7ff',TEAL,GOLD]
W,H=1920,1080
FPS=25
LENGTHS=[100,58,62,75,454]
SIZES=[(452,368)]*3+[(608,365),(608,650)]
LABEL=['行走与步幅','减速与落脚','摆臂转为前伸','收步与承重','全身运动与接触']
STILLS=[32,52,123,148,191,206,248,260,273,418,447,470,522,546,565,598,609,620,665,733]


@lru_cache(maxsize=3)
def human(key):
    h=_human(key)
    # 08_04 has a rising floor. A single rigid rotation for the entire clip preserves
    # every limb length and orientation relative to every other limb. No per-frame IK.
    p=h['pts']
    rad=0.
    if key=='08_04':
        ankles=p[:,[3,7]]
        low=ankles[np.arange(len(p)),ankles[:,:,2].argmin(1)]
        rad=np.arctan(np.polyfit(low[:,0],low[:,2],1)[0])
        c,s=np.cos(rad),np.sin(rad)
        p=p@np.array([[c,0.,-s],[0.,1.,0.],[s,0.,c]])
    p[:,:,2]+=.038-np.min(p[:,[4,8],2])
    h.update(pts=p,track=smooth(p[:,0,0],27),cy=p[:,0,1].mean(),pitch_deg=float(np.degrees(rad)))
    return h


def data(path,preview=False):
    paths=[ARCHIVE/'movie.npz',T/'p202/stance/movie.npz']
    for p in paths:assert sha(p)==read(p.with_suffix('.json'))['sha256']
    paths.append(paths[-1] if preview else path)
    A=[];sc=None
    for j,p in enumerate(paths):
        a=npz(p)
        case=json.loads(str(a['scenario']))
        if not A:
            sc=case
        assert sc==case and sc['seed']==2016010
        np.testing.assert_array_equal(a['time'],np.arange(909)*.02)
        np.testing.assert_array_equal(a['time2'],np.arange(9081)*.002)
        if A:
            np.testing.assert_array_equal(a['qpos'][0],A[0]['qpos'][0])
            np.testing.assert_array_equal(a['qvel'][0],A[0]['qvel'][0])
        s=json.loads(str(a['result']))
        s.update(metrics(a,s))
        stop=s['approach_done'];window=(a['time']>stop-1)&(a['time']<stop+1.2)
        sway=100*np.ptp(a['com'][window,1])
        late=sum(t>stop-1 and abs(dist)<.09 for t,dist,_ in s['steps_log'])
        assert np.isclose(s.get('sway_cm',sway),sway) and s.get('late',late)==late
        s.update(sway_cm=float(sway),late=int(late))
        assert s['success'] and s['stable'] and not s['fall'] and len(s['steps_log'])>=3
        assert s['steps']==908 and a['power2'][-1,1]
        assert abs(np.flatnonzero(a['power2'][:,1])[0]*.002-s['power_on'])<.003
        a.update(role=j,track=smooth(a['qpos'][:,0],11),stats=s,hash=sha(p),path=p.relative_to(T).as_posix())
        # Replay the 29 control targets at 500 Hz, verify qpos at every control tick,
        # and sum the upward contact force of all four sole geoms per foot.
        # The posture angle is observed in the world sagittal plane from G1's trunk axes.
        m,d,_,_=origin(sc)
        torso=m.body('torso_link').id
        zaxis=[];centers=[]
        for q in a['qpos']:
            d.qpos[:]=q;mj.mj_fwdPosition(m,d)
            zaxis.append(d.xmat[torso].reshape(3,3)[:,2].copy())
            centers.append(d.xpos[torso].copy())
        axis=np.array(zaxis)
        a.update(pitch=np.degrees(np.arctan2(axis[:,0],axis[:,2])),axis=axis,centers=np.array(centers))
        cache=OUT/('load_'+a['hash'][:16]+'.npz')
        script=sha(T/'p202/lab/force.py')+sha(T/'p202/lab/metrics.py')
        if not cache.exists() or str(npz(cache)['script'])!=script:
            dynamics=replay(a)
            dynamics.update(source=a['hash'])
            summary,events=measure(a,dynamics)
            fz=dynamics['ground'][1:,:,:,2].sum(axis=2)
            np.savez_compressed(cache,force_N=fz,weight=dynamics['weight'],recording=a['hash'],script=script,
               metrics=json.dumps(summary,default=lambda x:x.item()),events=json.dumps(events,default=lambda x:x.item()))
        w=npz(cache)
        a['plate']=metrics2=json.loads(str(w['metrics']))
        a['landing']=json.loads(str(w['events']))
        a['sep']=np.abs(np.diff(a['feet'].mean(2)[:,:,0],axis=1)[:,0])*100
        a['comx']=100*(a['com'][:,0]-a['feet'][:,:,:,0].mean((1,2)))
        s.update(cruise_gap_cm=metrics2['cruise_cm'],recoil_cm=metrics2.get('backtrack_cm'),
            contact_stagger_cm=float(a['sep'][round(s['door_contact']*50)]),
            pitch_door=float(a['pitch'][round(s['door_contact']*50)]),
            pitch_lever=float(a['pitch'][round(s['lever_contact']*50)]),
            pitch_end=float(a['pitch'][-1]),
            pitch_max_contact=float(np.max(a['pitch'][round(s['operation_start']*50):round(s['end_sec']*50)])))
        assert str(w['recording'])==a['hash']
        n=np.maximum(0.,w['force_N'].reshape(-1,10,2).mean(1))
        assert abs(n[-50:].sum(1).mean()/float(w['weight'])-1)<.01
        a['left']=np.r_[np.nan,np.divide(n[:,0],n.sum(1),out=np.full(len(n),np.nan),where=n.sum(1)>.1)]
        a['force_file']=cache.name
        a['weight']=float(w['weight'])
        a['sha_force']=sha(cache)
        a['static_N']=float(n[-50:].sum(1).mean())
        A.append(a)
    if not preview:assert len(set(a['hash'] for a in A))==3
    for k in KEYS:
        h=human(k)
        assert float(npz(T/h['path'])['fps'])==120.
    return A,sc


CACHE=OUT/'panels.sqlite'
SIGNATURE=sha(Path(__file__))+sha(T/'p201/film201.py')+sha(T/'p116/cabinet.py')+sha(T/'p19/film_data.py')+mj.__version__
WARM=False


class Stage(View):
    """Render the archived G1 and cabinet; the grid and lights are visual aids only."""
    def __init__(self,case,w,h):
        super().__init__(case,w,h)
        self.db=None
        if WARM or CACHE.exists():
            self.db=sqlite3.connect(CACHE)
            self.db.execute('CREATE TABLE IF NOT EXISTS panels (k TEXT PRIMARY KEY, content BLOB, digest TEXT)')
        self.m.vis.headlight.ambient[:]=(.44,.48,.53)
        self.m.vis.headlight.diffuse[:]=(.42,.42,.42)
        self.m.vis.headlight.specular[:]=(.18,.18,.19)
        self.m.vis.map.shadowclip=1.7
    def get(self,a,i,cam,person=False,cabinet=True,marker=False):
        # Only the two baseline runs and the human are precomputed. Encoded P203 is always rendered fresh.
        if not self.db or a.get('role',-1)==2:
            if WARM:return Image.new('RGB',(self.w,self.h))
            return super().get(a,i,cam,person,cabinet,marker)
        source=a['sha'] if person else a['hash']
        desc=[SIGNATURE,source,self.w,self.h,person,cabinet,marker,int(i),*cam[0].tolist(),*cam[1].tolist(),cam[2]]
        key=hashlib.sha256(json.dumps(desc).encode()).hexdigest()
        row=self.db.execute('SELECT content, digest FROM panels WHERE k=?',(key,)).fetchone()
        if row:
            buf=zlib.decompress(row[0])
            assert hashlib.sha256(buf).hexdigest()==row[1]
            return Image.frombytes('RGB',(self.w,self.h),buf)
        pic=super().get(a,i,cam,person,cabinet,marker)
        if WARM:
            buf=pic.tobytes()
            self.db.execute('INSERT INTO panels VALUES (?,?,?)',(key,zlib.compress(buf,1),hashlib.sha256(buf).hexdigest()))
            if not i%20:self.db.commit()
        return pic
    def close(self):
        super().close()
        if self.db:
            self.db.commit()
            self.db.close()
    def studio(self,anchor):
        x,y=anchor[:2]
        sc=self.scene
        # Directional fill from above the foreground, and a cooler rim on the head and arms.
        for i,(v,c) in enumerate([((.48,-.72,1.4),(.48,.46,.43)),((-.4,1.,.68),(.19,.29,.41))]):
            light=sc.lights[sc.nlight];sc.nlight+=1
            light.type=mj.mjtLightType.mjLIGHT_DIRECTIONAL
            light.headlight=0;light.castshadow=int(i==0)
            light.pos[:]=np.array([x,y,0])+np.array(v)*3.
            light.dir[:]=-norm(np.array(v))
            light.attenuation[:]=(1,0,0);light.cutoff=180;light.exponent=0
            light.ambient[:]=0;light.diffuse[:]=c;light.specular[:]=np.array(c)*.7
        self.add(BOX,[13.,13.,.005],[x,y,-.006],(.206,.271,.33,1))
        for i in range(-14,15):
            k=int(2*x)+i
            col=(.255,.335,.405,1.) if k%2 else (.275,.37,.445,1.)
            self.add(BOX,[.002,6.,.0003],[k*.5,0.,-.0004],col)
            col=(.255,.335,.405,1.) if i%2 else (.275,.37,.445,1.)
            self.add(BOX,[7.,.002,.0003],[x,i*.5,-.0004],col)
        self.add(BOX,[12.,.02,4.],[x,4.,3.997],(.295,.39,.475,1))
        self.add(BOX,[.02,9.,4.],[x-4.,0,3.997],(.44,.52,.60,1))
        for z in [.095,.16]:
            self.add(BOX,[9.,.003,.007],[x,3.97,z],(.36,.46,.55,1))
            self.add(BOX,[.003,8.,.007],[x-3.97,0.,z],(.5,.6,.7,1))


def begin(idx,t):
    im=Image.new('RGB',(W,H),BG)
    d=ImageDraw.Draw(im)
    text(d,30,44,'ASTERIA',31,INK,True)
    text(d,202,44,'/    FIRST LIGHT     +     P2.0.3',23,FAINT)
    text(d,960,43,f'0{idx+1}     {LABEL[idx]}',33,TEAL,True,anc='mm')
    text(d,1889,44,'原速  1.0×     /     '+('真人参照' if idx<3 else '按停稳对齐' if idx==3 else f'{t:05.2f} s  /  18.16 s'),23,INK,anc='rm')
    d.line((30,84,1890,84),fill=LINE,width=2)
    return im,d


def caption(d,j,x,w,status,ref=None,lit=False):
    text(d,x,120,NAMES[j],28,COL[j],True)
    text(d,x+[120,120,120,132][j],122,TITLE[j] if j<3 else 'CMU '+ref,22,INK)
    text(d,x+w,122,status,24,GOLD if lit else FAINT,b=lit,num=not lit and status.endswith('s'),anc='rm')


def footnote(d,s,right):
    d.line((30,999,1890,999),fill=LINE)
    text(d,30,1036,s,23,FAINT)
    text(d,1890,1036,right,22,INK,anc='rm')


def fmt(s):
    return f'{s:.2f} s'


def sample_indexes(A,idx,f):
    if idx==4:return [f*2]*3+[None]
    samples=[]
    for a in A:
        r=a['stats']
        first=[68,round(r['rest']*50)-88,round(r['rest']*50)-36,round(r['rest']*50)-101][idx]
        if idx==3:
            # Preserve relative stop alignment while including all three placements.
            shift=max(0,max(round(b['stats']['rest']*50)-101-int(b['stats']['steps_log'][-3][0]*50)+3 for b in A))
            first-=shift
        samples.append(first+f*2)
    return samples+[round(f*120/FPS) if idx<3 else None]


def four(stage,A,idx,f,samples):
    im,d=begin(idx,f/FPS)
    k=KEYS[idx]
    h=human(k)
    for j,a in enumerate(A+[h]):
        x=30+j*469
        tick=samples[j];person=j==3
        caption(d,j,x,452,fmt(tick/(120 if person else 50)),k)
        a_x=a['track'][tick];a_y=h['cy'] if person else .018
        for row in range(2):
            front=not row
            aim=np.array([a_x+(0. if front else .068),a_y,.9 if person else .68])
            cam=angle(aim,0 if front else -93.,3.99 if person else 3.07,6.,29.7)
            pic=stage.get(a,tick,cam,person,cabinet=(not front and idx!=0),marker=front)
            im.paste(pic,(x,159+row*378))
        if not j:
            for row,word in enumerate(['正面','右侧']):
                text(d,x+14,188+row*378,word,19,INK)
        if not person:
            s=a['stats']
            msg=[f"巡航落脚间距    {s['cruise_gap_cm']:.1f} cm",f"落地后质心回撤    {s['recoil_cm']:.1f} cm",f"抬腕比停稳{'早' if s['lead']>0 else '晚'}    {abs(s['lead']):.2f} s"][idx]
        else:msg=['自然步行','减速停下','走近握手'][idx]+'     /     120 Hz'
        text(d,x,952,msg,26,COL[j],True)
    footnote(d,'绿点标出 G1 质心和真人骨盆。各列独立跟拍，身高和速度不同。',['真人动捕以骨架显示','按停稳对齐，回撤取末次有效落地后 1 秒','握手仅供抬臂时序参考'][idx])
    return im


def balance(stage,A,idx,f,samples):
    im,d=begin(idx,f/FPS)
    for j,a in enumerate(A):
        x=30+j*626;tick=samples[j];s=a['stats'];t=tick*.02
        caption(d,j,x,608,fmt(t))
        ax=a['track'][tick]
        front=stage.get(a,tick,angle(np.array([ax,.02,.505]),0.,2.635,8.,26.),cabinet=False,marker=True)
        im.paste(front,(x,159))
        side=stage.get(a,tick,angle(np.array([ax+.048,.02,.215]),-100.,1.30,8.,26.),cabinet=False)
        im.paste(side,(x,534))
        left=a['left'][tick]
        if np.isfinite(left):
            right=1.-left
            text(d,x+16,191,f'右   {100*right:.0f}%',23,GOLD,True)
            text(d,x+592,191,f'左   {100*left:.0f}%',23,BLUE,True,anc='rm')
            p=round(right*607)
            d.rectangle((x,510,x+607,523),fill=BLUE)
            if p:d.rectangle((x,510,x+p-1,523),fill=GOLD)
            d.line((x+304,505,x+304,523),fill=INK,width=2)
        text(d,x+16,566,'双足前后差',20,INK)
        text(d,x+592,566,f"{a['sep'][tick]:.1f} cm",24,COL[j],True,anc='rm')
        for i,(when,gap,side) in enumerate(s['steps_log'][-3:]):
            cx=x+200*i+100
            active=t+1e-7>=when
            col=COL[j] if active else '#74869b'
            text(d,cx,947,f"{'左' if side==0 else '右'}   {100*abs(gap):.1f} cm",25,col,True,anc='mm')
            d.line((cx-86,977,cx+86,977),fill=col,width=3)
    footnote(d,'正面隐藏机柜。绿点为质心和地面投影，横条为双脚竖直承重占比。','下方依次点亮最后三次落脚时的前后脚距')
    return im


def work(stage,A,idx,f,samples):
    t=f/FPS;tick=2*f
    im,d=begin(idx,t)
    def ease(v):
        y=sat(v)
        return y*y*(3.-2*y)
    c=ease((t-6.92)/1.34)*(1-ease((t-13.75)/1.7))
    center=np.mean([a['track'][tick] for a in A[:2]])
    aim=np.array([center+.10+.086*c,-.016-.077*c,.686+.282*c])
    cam=angle(aim,-95-19*c-12*ease((t-14.35)/1.4),3.12-1.05*c,6.8+1.7*c,30.4)
    for j,a in enumerate(A):
        x=30+j*626;s=a['stats'];active=bool(a['power2'][10*tick,1])
        caption(d,j,x,608,'已复电' if active else '未通电',lit=active)
        shift=np.array([a['track'][tick]-center,0.,0.])*(1.-ease((t-6.48)/.88))
        pic=stage.get(a,tick,(cam[0]+shift,cam[1]+shift,cam[2]))
        im.paste(pic,(x,159))
        events=[('rest','停稳'),('door_contact','触门'),('lever_contact','触杆'),('power_on','复电')]
        for slot,(name,word) in enumerate(events):
            lit=t>=s[name]
            color=(GOLD if name=='power_on' else COL[j]) if lit else '#718ba3'
            cx=x+slot*152+76
            text(d,cx,844,word,22,color,True,anc='mm')
            text(d,cx,878,fmt(s[name]),24,color,num=True,anc='mm')
        d.rectangle((x,913,x+607,916),fill=LINE)
        d.rectangle((x,913,x+607*t/18.16,916),fill=COL[j])
        for name,word in events:
            cx=x+607*s[name]/18.16
            d.line((cx,906,cx,923),fill=GOLD if name=='power_on' else INK,width=2)
        text(d,x+10,958,f"前倾   {a['pitch'][tick]:+.1f}°",23,INK)
        text(d,x+308,958,f"脚距   {a['sep'][tick]:.1f} cm",23,INK,anc='mm')
        text(d,x+599,958,f"杆角   {max(0.,np.degrees(a['device2'][tick*10,1])):.1f}°",23,INK,anc='rm')
    footnote(d,'同步起步，先独立跟拍再同机位。前倾为躯干相对竖直方向的前倾角，脚距为两脚前后差。','MuJoCo    /    种子 2016010')
    return im

def write(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf8')


def manifest(A,sc,rows):
    inputs=['p201/film201.py','p201/measures201.py','p202/lab/force.py','p20/arm/audit.py',
            'p116/cabinet.py','p19/film_data.py','p203/film/make.py','p202/lab/metrics.py']
    sims=[]
    for j,a in enumerate(A):
        s=a['stats']
        fields=['success','steps','family','approach_done','onset','rest','lead','door_contact','door_open',
                'lever_contact','power_on','end_sec','step_cm','sway_cm','late','steps_log','cruise_gap_cm','recoil_cm','contact_stagger_cm','pitch_door','pitch_lever','pitch_end','pitch_max_contact']
        sims.append(dict(label=NAMES[j],path=a['path'],sha256=a['hash'],state_hash=s['hash'],
             force_file=a['force_file'],force_sha256=a['sha_force'],weight_N=a['weight'],
             mean_last_second_N=a['static_N'],results={k:s[k] for k in fields}))
    capture={}
    for key in KEYS:
        h=human(key)
        capture[key]=dict(path=h['path'],sha256=h['sha'],fps=120,
                          floor_pitch_degrees=h['pitch_deg'],description=['walk','decelerate','approach and handshake'][KEYS.index(key)])
    chapters=[]
    for i,n in enumerate(LENGTHS):
        chapters.append(dict(id=i,name=LABEL[i],start=sum(LENGTHS[:i])/FPS,frames=n,
            human=KEYS[i] if i<3 else None,alignment=['same robot time','robot rest','robot rest','robot rest','same robot time'][i]))
    return dict(width=W,height=H,fps=FPS,frames=len(rows),seconds=len(rows)/FPS,
        scene=sc,simulation=sims,human=capture,chapters=chapters,
        project_sha256={key:sha(T/key) for key in inputs},mujoco=mj.__version__,
        credit='Carnegie Mellon University Graphics Lab Motion Capture Database, NSF EIA-0196217. BVH conversion by Bruce Hahne (cgspeed, 2010).',
        notes=['All indices are zero-based. The 50 Hz control state k corresponds to the 500 Hz device state 10*k.',
        'The full task uses independent forward tracking before 6.48 s, and one identical camera after 7.36 s. All share the same world scale and time.',
        'Each view uses the original qpos. Front and foot detail views hide the cabinet. Human and robot views are independently framed.',
        'G1 point = physical subtree CoM. Human point = pelvis. Human clips are different performances, not a recording of this cabinet task.',
        'Human joints transformed as an ensemble by rigid alignment. 08_04 includes one fixed pitch correction using the lower ankle floor fit.',
        'Ground loads are computed from 10 preceding 2 ms substeps. No force plate is assumed for the human.',
        'The final task spans [0,18.16) seconds at 25 fps. Each 40 ms interval displays its first 50 Hz sample.',
        'Torso axis is the local +Z of torso_link projected to XZ. Cruise foot separation uses 2 ms load transitions. Recoil over 1 s follows the last net 6 cm forward swing or larger before door contact.',
        'Sway is peak-to-peak CoM Y over (approach_done - 1, approach_done + 1.2). Late short steps are the logged landings after approach_done - 1 with absolute forward foot separation below 9 cm.'],
        columns=['section','frame_in_section','P201_tick','P202_tick','P203_tick','CMU_sample'],frames_to_sources=rows)


def verify(movie,A):
    info=read(OUT/'sources.json')
    for key,val in info['project_sha256'].items():assert sha(T/key)==val,key
    for j,a in enumerate(A):
        row=info['simulation'][j]
        assert a['hash']==row['sha256']
        assert a['sha_force']==row['force_sha256']
    for k in KEYS:
        assert human(k)['sha']==info['human'][k]['sha256']
    rows=info['frames_to_sources']
    assert len(rows)==info['frames']==sum(LENGTHS)
    for idx,n in enumerate(LENGTHS):
        chunk=rows[sum(LENGTHS[:idx]):sum(LENGTHS[:idx+1])]
        for i,row in enumerate(chunk):
            assert row==[idx,i,*sample_indexes(A,idx,i)]
            assert all(0<=tick<909 for tick in row[2:5])
            if idx<3:
                assert abs(row[5]/120-i/FPS)<=1/240+1e-8 and 0<=row[5]<len(human(KEYS[idx])['pts'])
            else:assert row[5] is None
            if idx==4:assert row[2:5]==[2*i]*3
        assert np.all(np.diff(np.array([r[2:5] for r in chunk]),axis=0)==2)
        if idx==3:
            assert len(set(round(a['stats']['rest']*50)-chunk[0][2+j] for j,a in enumerate(A)))==1
            for j,a in enumerate(A):
                hits=a['stats']['steps_log'][-3:]
                assert chunk[0][2+j]*.02<=hits[0][0] and chunk[-1][2+j]*.02>=hits[-1][0]
                assert np.isfinite(a['left'][chunk[0][2+j]:chunk[-1][2+j]+1:2]).all()
    banner=subprocess.run([FF,'-hide_banner','-i',str(movie)],capture_output=True).stderr.decode('utf8','ignore')
    for val in ('29.96','1920x1080','25 fps','h264','yuv420p','bt709'):assert val in banner,banner
    raw=subprocess.check_output([FF,'-v','error','-xerror','-i',str(movie),'-an','-vf',
        'scale=160:90:flags=area:in_color_matrix=bt709:out_range=full','-f','rawvideo','-pix_fmt','rgb24','pipe:1'])
    pixels=np.frombuffer(raw,np.uint8).reshape(-1,90,160,3)
    refs=npz(OUT/'reference.npz')['rgb']
    assert pixels.shape==refs.shape==(sum(LENGTHS),90,160,3)
    error=np.abs(pixels.astype(np.int16)-refs).mean(axis=(1,2,3))
    assert error.max()<4.
    return dict(frames=len(pixels),fps=FPS,seconds=len(pixels)/FPS,width=W,height=H,
        codec='h264 yuv420p bt709',sha256=sha(movie),bytes=movie.stat().st_size,
        manifest_sha256=sha(OUT/'sources.json'),frame_sources_verified=True,force_sample_ms=2,
        thumbnail_mae=float(error.mean()),worst_frame_mae=float(error.max()),worst_frame=int(error.argmax()),
        keyframes={str(i):sha(OUT/f'frame_{i:03d}.jpg') for i in STILLS})


def encode(A,sc):
    out=OUT/'working.mp4'
    cmd=[FF,'-nostdin','-v','error','-y','-f','rawvideo','-s','1920x1080','-pix_fmt','rgb24','-r','25',
        '-i','pipe:0','-an','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709',
        '-color_primaries','bt709','-color_trc','bt709','-c:v','libx264','-threads','4','-crf','14','-g','50',
        '-preset','fast','-movflags','+faststart',str(out)]
    enc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    refs=[];rows=[];start=time.monotonic()
    try:
        for i,(im,row) in enumerate(render(A,sc)):
            rows.append(row)
            refs.append(np.asarray(im.resize((160,90),Image.Resampling.BOX)))
            if i in STILLS:im.save(OUT/f'frame_{i:03d}.jpg',quality=97,subsampling=0)
            enc.stdin.write(im.tobytes())
            if not i%50:print('frames',i,'seconds',round(time.monotonic()-start,2),flush=True)
    finally:
        enc.stdin.close()
        assert enc.wait()==0
    assert len(rows)==sum(LENGTHS)
    np.savez_compressed(OUT/'reference.npz',rgb=np.array(refs))
    write('sources.json',manifest(A,sc,rows))
    report=verify(out,A)
    out.replace(FILM)
    write('qc.json',report)
    print(FILM,report['frames'],report['seconds'],report['sha256'])

def render(A,sc,preview=False):
    stage=None
    try:
        for idx,(size,n) in enumerate(zip(SIZES,LENGTHS)):
            if not idx or size!=SIZES[idx-1]:
                if stage:stage.close()
                stage=Stage(sc,*size)
            fn=[four,four,four,balance,work][idx]
            for f in range(n):
                if preview and f not in ((25,),(30,),(34,),(25,50),(12,135,169,225,318,451))[idx]:continue
                samples=sample_indexes(A,idx,f)
                im=fn(stage,A,idx,f,samples)
                yield im,[idx,f,*samples]
    finally:
        if stage:stage.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--precache',action='store_true',help='pre-render the baselines and CMU; no film is saved')
    parser.add_argument('--sample',action='store_true',help='layout tests only, duplicate P202 as a labelled stand-in')
    parser.add_argument('--check',action='store_true',help='independent frame-by-frame decode')
    parser.add_argument('--trace',type=Path,default=OUT.parent/'run/movie.npz')
    opts=parser.parse_args()
    WARM=opts.precache
    A,sc=data(opts.trace.resolve(),opts.sample or WARM)
    if WARM:
        start=time.monotonic()
        for i,_ in enumerate(render(A,sc)):
            if not i%100:print('cache',i,round(time.monotonic()-start,2))
    elif opts.sample:
        for im,(idx,f,*_) in render(A,sc,True):
            text(ImageDraw.Draw(im),960,92,'LAYOUT ONLY  /  COLUMN 3 IS P202',20,'#ff8694',True,anc='mm')
            im.resize((1280,720),Image.Resampling.LANCZOS).save(OUT/f'test_{idx}_{f}.jpg',quality=95)
    elif opts.check:assert verify(FILM,A)==read(OUT/'qc.json');print('All checks passed')
    else:encode(A,sc)
