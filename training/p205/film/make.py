"""Three controllers, three original CMU motions, a same-seed stop and cabinet contact."""
import sys, argparse
from pathlib import Path
O=Path(__file__).resolve().parent
T=O.parents[1]
sys.path[:0]=[str(T/'p204/film'),str(T)]
from studio import *
from p203.film.make import human
from p202.lab.force import replay
R=O.parent/'run'
AUDIT=O/'audit'
MOVIE=O/'Approach.mp4'
TAGS=['P203','P204','P205']
NAMES=['P2.0.3','P2.0.4','P2.0.5','真人动捕']
INK=['#c1d2df',BLUE,GREEN,AMBER]
CLIPS=['08_04','16_33','18_02']
TITLES=['行走 · 摆臂与换重','减速 · 最后三步','抬臂 · 从行走到伸手','落脚 · 停车回摆','对位 · 开柜与复电']
SIZES=[(450,364)]*3+[(600,340),(600,592)]
SEEDS=range(2155100,2155116)
def file(seed,tag):
    return R/'traces'/f'{seed}_{tag}.npz'
def select():
    cfg=read(R/'protocol.json')
    middle=np.median([item['dist'] for item in cfg['test'][:16]])
    rows=[]
    for seed in SEEDS:
        scores=[]
        for name in TAGS:
            with np.load(file(seed,name)) as z:
                r=json.loads(str(z['result']))
                c=json.loads(str(z['scenario']))
                scores.append(bool(r['success']))
        rows.append(dict(seed=seed,distance=c['dist'],completed=scores))
    candidates=[r for r in rows if all(r['completed'])]
    assert candidates,'no jointly completed cabinet recordings'
    chosen=min(candidates,key=lambda r:(abs(r['distance']-middle),r['seed']))
    return dict(seed=chosen['seed'],distance_median=middle,rule='Among trials completed by all three controllers, minimize departure from median route distance across the 16 paired holdouts. Tie-break on lower seed.',pairs=rows)
def load(seed,preview):
    A=[]
    for tag in TAGS:
        if preview:
            p=T/'p204/run/traces'/f"2144106_{'P204' if tag=='P205' else tag}.npz"
        else:p=file(seed,tag)
        a=trace(p)
        r=a['r']
        if not preview and tag=='P205':
            with np.load(R/'frozen.npz') as frozen:
                np.testing.assert_array_equal(a['policy205'],frozen['params'])
            a['src']['frozen_sha256']=sha(R/'frozen.npz')
        if A:
            for key in ['mu','dist','side','g','locked','resistance','seed']:assert a['case'][key]==A[0]['case'][key]
            for key in ['qpos','qvel']:np.testing.assert_array_equal(a[key][0],A[0][key][0])
        assert r['success'] and not r['fall']
        assert len(r['steps_log'])>=3
        f=replay(a)
        grf=f['ground'][1:,:,:,2].reshape(-1,10,2,4).mean(1).sum(2)
        a['grf']=np.vstack(([0.,0.],grf))
        a['share']=a['grf'][:,0]/np.maximum(1.e-8,a['grf'].sum(1))
        mask=(a['time']>r['approach_done']-.10)&(a['time']<r['approach_done']+1.10)
        inds=np.flatnonzero(mask)
        x=a['com'][inds,0]
        a['return']=np.zeros(len(a['time']))
        a['return'][inds]=100*(np.maximum.accumulate(x)-x)
        a['return'][inds[-1]+1:]=a['return'][inds[-1]]
        assert np.isclose(a['return'][-1],r['reversal'])
        a['power_time']=np.flatnonzero(a['power2'][:,1])[0]*.002
        a['peak']=np.maximum.accumulate(a['contacts2'][:,1])
        a['impulse']=np.cumsum(a['contacts2'][:,1])*.002
        force=a['contacts2'][:,1]
        assert np.isclose(a['peak'][-1],r['lever_peak_N']) and np.isclose(.002*force[force>=.065].sum(),r['impulse_l'])
        a['src']['all_sample_impulse']=float(a['impulse'][-1])
        a['src'].update(replay_exact=True,grf_sha=hashlib.sha256(grf.tobytes()).hexdigest(),
            summary={k:r[k] for k in ['cruise','step_cm','cadence','rest','onset','lead','steps_log','reversal','approach_done','power_on','lever_peak_N','impulse_l','success']})
        A.append(a)
        print(tag,'replay verified',a['case']['seed'],r['cruise'],flush=True)
    if not preview:assert len(set(z['src']['state'] for z in A))==3
    hs=[]
    for clip in CLIPS:
        h=human(clip)
        z=npz(T/h['path'])
        assert float(z['fps'])==120.
        h['src']=dict(path=h['path'],sha256=h['sha'],ticks=len(h['pts']),fps=120,pitch_deg=h['pitch_deg'],
            mean_x_speed=120.*float(h['pts'][-1,0,0]-h['pts'][0,0,0])/(len(h['pts'])-1))
        hs.append(h)
    return A,hs
def plan(A,hs):
    rest=[round(a['r']['rest']*50) for a in A]
    first=min(round(a['r']['steps_log'][-3][0]*50)-k for a,k in zip(A,rest))
    off=min(-108,first-8)
    starts=[[58]*3,[k-91 for k in rest],[k-38 for k in rest],[k+off for k in rest],[200]*3]
    lengths=[round(len(h['pts'])*25/120) for h in hs]+[int(np.ceil((77-off)/2)),(max(len(a['time']) for a in A)-200)//2+20]
    s=[]
    for i,(z,n) in enumerate(zip(starts,lengths)):
        rec=dict(title=TITLES[i],start_tick=min(z),robot_start=z,columns=[0,1,2],frames=n,end_cards=i==4)
        if i<3:rec.update(human_input=i+3,human_samples=[round(f*120/25) for f in range(n)])
        s.append(rec)
    return s
def check_alignment(shots,inputs):
    for i,s in enumerate(shots):
        for j,k in enumerate(s['robot_start']):
            assert k>=0
            if not s['end_cards']:assert k+2*(s['frames']-1)<inputs[j]['ticks']
            if i==3:
                steps=inputs[j]['summary']['steps_log'][-3:]
                assert k*.02<=steps[0][0] and (k+2*(s['frames']-1))*.02>=steps[-1][0]
        if i<3:
            samples=s['human_samples']
            assert samples[-1]<inputs[s['human_input']]['ticks']
            assert max(abs(x/120.-k/25.) for k,x in enumerate(samples))<=1/240+1.e-8
def panel_title(d,x,w,j,tag,word):
    text(d,x,128,NAMES[j],27,INK[j],True)
    if tag:text(d,x+129,128,tag,21,FG)
    text(d,x+w,128,word,22,SUB,anc='rm')
def four(room,A,h,idx,s,f):
    im,d=canvas(TITLES[idx],'原速   1.0×     /     25 fps','FIRST LIGHT    /    MOTION')
    for j,a in enumerate(A+[h]):
        person=j==3
        x=36+j*466
        k=s['human_samples'][f] if person else s['robot_start'][j]+2*f
        t=k/(120 if person else 50)
        panel_title(d,x,450,j,'CMU '+CLIPS[idx] if person else '',f'{t:05.2f} s')
        for row in (0,1):
            y=164+row*375
            front=row==0
            center=h['track'][k] if person else a['cx'][k]
            cy=h['cy'] if person else 0.
            zoom=idx==2
            aim=np.array([center+(.0 if front else .09),cy,(1.30 if person else .99) if zoom else (.906 if person else .682)])
            dist=(2.65 if person else 2.04) if zoom else (4.13 if person else 3.16)
            cam=angle(aim,0 if front else (-101 if zoom else -93),dist,5.6,30.)
            image=room.get(a,k,cam,person,cabinet=idx>0 and not front,marker=front and not zoom)
            im.paste(image,(x,y))
            if not j:text(d,x+16,y+27,('正面','侧面')[row],20,FG,True)
        if person:
            msg=['步行','减速停下','走近握手'][idx]+'    /    120 Hz'
            if idx==0:msg="骨盆前进   %.2f m/s"%h['src']['mean_x_speed']
        else:
            r=a['r']
            msg=[f"{r['cruise']:.3f} m/s    ·    脚距 {r['step_cm']:.1f} cm",
                 f"停稳   {r['rest']:.2f} s    ·    回撤 {10*r['reversal']:.1f} mm",
                 f"抬腕比停稳{'早' if r['lead']>=0 else '晚'}   {abs(r['lead']):.2f} s"][idx]
        text(d,x+225,953,msg,23,INK[j],True,anc='mm')
    bottom(d,['各列独立跟拍，真人与 G1 身高和速度不同。巡航脚距取落地时前后脚距的中位数。',
              '三台 G1 按停稳时刻对齐。真人演示自然减速，单独计时。',
              '真人握手只供上肢时序参考。机器人按停稳时刻对齐，正面隐藏机柜。'][idx],
           '绿点为机器人质心或真人骨盆' if idx<2 else '不同任务    /    动作未变速')
    return im
def stop(room,A,s,f):
    im,d=canvas(TITLES[3],'按停稳对齐    /    原速  1.0×','FIRST LIGHT    /    SUPPORT')
    for j,a in enumerate(A):
        x=36+j*624
        r=a['r']
        k=s['robot_start'][j]+f*2
        t=k*.02
        panel_title(d,x,600,j,'',f"停稳前后   {t-r['rest']:+.2f} s")
        aim=np.array([a['cx'][k],.0,.655])
        im.paste(room.get(a,k,angle(aim,0.,2.92,7.,31.),cabinet=False,marker=True),(x,164))
        ratio=float(np.clip(a['share'][k],0.,1.))
        if a['grf'][k].sum()>1:
            p=round(599*(1-ratio))
            d.rectangle((x,502,x+599,511),fill=BLUE)
            if p:d.rectangle((x,502,x+p-1,511),fill=AMBER)
            text(d,x+14,195,'右脚   %.0f%%'%(100*(1-ratio)),21,AMBER,True)
            text(d,x+586,195,'左脚   %.0f%%'%(100*ratio),21,BLUE,True,anc='rm')
        aim=np.array([a['cx'][k]+.046,.0,.188])
        im.paste(room.get(a,k,angle(aim,-108.,1.025,11.,31.),cabinet=False),(x,522))
        text(d,x+15,554,'质心回撤',21,FG)
        val='%.1f mm'%(a['return'][k]*10) if t>r['approach_done']-.1 else '—'
        text(d,x+583,554,val,24,INK[j],True,anc='rm')
        for b,(when,dx,side) in enumerate(r['steps_log'][-3:]):
            cx=x+100+b*200
            color=INK[j] if t+1.e-8>=when else DIM
            text(d,cx,915,f"{['左','右'][side]}   {dx*100:+.1f} cm",23,color,True,anc='mm')
            text(d,cx,963,f"{when:.2f} s",21,color,num=True,anc='mm')
    bottom(d,'末三次触地按时间点亮。正值为落地脚在前，负值为落地脚在后。回撤从制动结束前 0.1 秒起计算。','横条为左右脚竖直承重占比')
    return im
def work(room,A,s,f):
    k=s['start_tick']+f*2
    t=k*.02
    im,d=canvas(TITLES[4],f'统一回合时刻   /   {t:05.2f} s','FIRST LIGHT    /    TASK')
    for j,a in enumerate(A):
        x=36+j*624
        r=a['r'];c=a['case']
        end=len(a['time'])-1
        q=min(k,end)
        p=q*10
        power=a['power2'][p,1]
        panel_title(d,x,600,j,'','已复电' if power else ('已开门' if a['power2'][p,0] else '未通电'))
        if k<=end:
            near=ease((t-6.7)/1.62)*(1-ease((t-12.9)/1.7))
            focus=np.array([a['cx'][k]+.13,.0,.69])
            close=np.array([c['dist']+.218,c['side']-.13,.991])
            aim=focus+(close-focus)*near
            cam=angle(aim,-107-24*near,3.12-1.59*near,7.0,31-3*near)
            im.paste(room.get(a,k,cam),(x,164))
        else:
            d.rectangle((x,164,x+599,755),fill='#142434')
            text(d,x+300,434,'复电 · 撤手站稳',34,GREEN,True,anc='mm')
            text(d,x+300,501,'回合结束    %.2f s'%a['time'][-1],23,SUB,anc='mm')
        for i,(event,caption) in enumerate([('rest','停稳'),('door_contact','触门'),('lever_contact','触杆'),('power_on','复电')]):
            e=a['power_time'] if event=='power_on' else r[event]
            color=(AMBER if i==3 else INK[j]) if t>=e else DIM
            xx=x+75+i*150
            text(d,xx,803,caption,23,color,True,anc='mm')
            text(d,xx,847,f'{e:.2f} s',22,color,num=True,anc='mm')
        d.line((x,887,x+599,887),fill=LINE,width=1)
        text(d,x,939,'峰值   %.2f N'%a['peak'][p],24,AMBER,True)
        text(d,x+600,939,'冲量   %.3f N·s'%a['impulse'][p],24,FG,anc='rm')
    bottom(d,'三列由同一初态出发，重看第 4 秒起的连续动作。峰值与冲量只统计掌缘碰触拨杆的法向力。',
           f"种子 {A[0]['case']['seed']}   /   9.81 m/s²")
    return im
def main(sample):
    cfg=dict(seed=2144106) if sample else select()
    A,hs=load(cfg['seed'],sample)
    shots=plan(A,hs)
    inputs=[a['src'] for a in A+hs]
    check_alignment(shots,inputs)
    meta=dict(inputs=inputs,selection=cfg,shots=shots,
        credit='Carnegie Mellon University Graphics Lab Motion Capture Database, NSF EIA-0196217. BVH conversion by Bruce Hahne (cgspeed, 2010).',
        note='Robot tick = robot_start[column] + frame in shot * 2. Human indices explicit. Studio camera tracks horizontally. Each robot display comes from its archived 50 Hz pose. The animation is neither retimed nor motion blended.',
        force_script=sha(T/'p202/lab/force.py'))
    if not sample:movie=Film(MOVIE,meta,AUDIT)
    room=None
    try:
        for i,s in enumerate(shots):
            if i==0 or SIZES[i]!=SIZES[i-1]:
                if room:room.close()
                room=Room(A[0],*SIZES[i])
            picks=([s['frames']//2] if i<3 else ([20,s['frames']-23] if i==3 else [63,116,196,258]))
            for f in (picks if sample else range(s['frames'])):
                im=four(room,A,hs[i],i,s,f) if i<3 else stop(room,A,s,f) if i==3 else work(room,A,s,f)
                if sample:
                    text(ImageDraw.Draw(im),960,90,'LAYOUT ONLY / P205 STAND-IN',20,PINK,True,anc='mm')
                    im.resize((1152,648),Image.Resampling.LANCZOS).save(O/f'test_{i}_{f}.jpg',quality=94)
                else:
                    if f in picks:im.save(O/f'Approach_{i}_{f}.jpg',quality=96,subsampling=0)
                    movie.append(im)
    finally:
        if room:room.close()
    if not sample:movie.close()
if __name__=='__main__':
    if '--check' in sys.argv:
        info=read(AUDIT/'Approach.json')
        check_alignment(info['shots'],info['inputs'])
        assert info['force_script']==sha(T/'p202/lab/force.py')
        assert info['inputs'][2]['frozen_sha256']==sha(R/'frozen.npz')
        assert verify(MOVIE,AUDIT/'Approach')==read(AUDIT/'Approach.qc.json')
        print('Approach.mp4 verified')
    else:main('--sample' in sys.argv)
