"""Support correction diagnosis, same case, same actions up to the post-braking intervention."""
from pathlib import Path
import sys
O=Path(__file__).resolve().parent
T=O.parents[1]
sys.path[:0]=[str(T/'p204/film'),str(T)]
from studio import *
from p202.lab.force import replay
R=O.parent/'run'
BOOK=O/'audit'
MOVIE=O/'Support.mp4'
SEED=2155107
LABELS=['P2.0.5   /   初版','P2.0.5   /   横向支撑反馈']
def load():
    A=[]
    sources=[R/'traces'/f'{SEED}_P205.npz',R/'support'/f'{SEED}_support.npz']
    for p in sources:
        a=trace(p)
        r=a['r']
        sub=replay(a)
        grf=sub['ground'][1:,:,:,2].reshape(-1,10,2,4).mean(1).sum(2)
        a['grf']=np.vstack(([0.,0.],grf))
        a['roll_cm']=100*(a['com'][:,1]-a['feet'][:,:,:,1].mean((1,2)))
        a['src'].update(exact_replay=True,grf_sha=hashlib.sha256(grf.tobytes()).hexdigest(),
            max_com_side_cm=float(np.abs(a['roll_cm']).max()),end_t=float(a['time'][-1]),
            events={k:r[k] for k in ('fall','success','stable','cleared','rest','approach_done','door_contact','lever_contact','power_on')})
        A.append(a)
        print(p.name,'exact replay',r['fall'],r['success'],flush=True)
    x,y=A
    assert x['case']==y['case'] and x['r']['fall'] and y['r']['success']
    first=np.flatnonzero(np.any(x['ctrl']!=y['ctrl'][:len(x['ctrl'])],axis=1))[0]
    assert first>=round((x['r']['approach_done']+.6)*50.)
    for key in ['qpos','qvel','ctrl','com']:np.testing.assert_array_equal(x[key][:first],y[key][:first])
    return A,int(first)

def panel(a,i,room,k,im,d,change):
    x=36+i*936
    c=[BLUE,GREEN][i]
    n=len(a['time'])-1
    idx=min(k,n)
    t=idx*.02
    done=k>n
    upset=bool(a['r']['fall'] and k>=n)
    live=bool(a['power2'][idx*10,1])
    message='跌倒终止' if upset else ('复电 · 撤手站稳' if done else '已复电') if live else ('已开门' if a['power2'][idx*10,0] else '未通电')
    text(d,x,129,LABELS[i],27,c,True)
    text(d,x+912,129,message,24,PINK if upset else GREEN if live else SUB,True,anc='rm')
    if done:
        d.rectangle((x,164,x+911,749),fill='#152636')
        text(d,x+456,381,'失稳 · 未复电' if upset else '复电 · 撤手站稳',42,PINK if upset else GREEN,True,anc='mm')
        text(d,x+456,466,'回合结束   %.2f s'%t,24,SUB,anc='mm')
        text(d,x+456,529,'下方保留终止时的测量值',22,FG,anc='mm')
    else:
        # Open both front cameras identically before the original run loses balance.
        wide=ease((t-10.10)/1.07)*(1.-ease((t-11.9)/.85))
        front=angle(np.array([a['cx'][k],.235*wide,.675]),0.,3.20+.88*wide,6.,31.)
        side=angle(np.array([a['cx'][k]+.13,.0,.69]),-113.,3.19,6.,31.)
        im.paste(room.get(a,k,front,cabinet=False,marker=True),(x,164))
        im.paste(room.get(a,k,side),(x+460,164))
        text(d,x+15,193,'正面',20,FG,True)
        text(d,x+474,193,'侧面',20,FG,True)
    f=a['grf'][idx]
    ratio=float(np.clip(f[1]/max(.01,f.sum()),0.,1.))
    text(d,x,792,'右脚   %.0f N'%f[1],24,AMBER,True)
    text(d,x+912,792,'左脚   %.0f N'%f[0],24,BLUE,True,anc='rm')
    text(d,x+456,792,'前倾   %+.1f°'%a['pitch'][idx],24,FG,anc='mm')
    d.rectangle((x,827,x+911,843),fill=BLUE if f.sum()>.10 else LINE)
    if f.sum()>.10 and ratio>0:d.rectangle((x,827,x+int(911*ratio),843),fill=AMBER)
    d.line((x+456,823,x+456,847),fill=FG,width=2)
    text(d,x,893,'质心横移    %+.1f cm'%a['roll_cm'][idx],24,FG)
    text(d,x+912,893,'骨盆高度   %.2f m'%a['qpos'][idx,2],24,FG,anc='rm')
    for m,(field,name) in enumerate([('rest','停稳'),('door_contact','触门'),('lever_contact','触杆'),('power_on','复电')]):
        e=a['r'][field]
        state=e is not None and t+1.e-7>=e
        word='%.2f s'%e if state else '—'
        text(d,x+116+m*227,961,name+'   '+word,21,c if state else DIM,True,anc='mm')
def render():
    p=R/'traces'/f'{SEED}_P205.npz'
    room=Room(trace(p),452,586)
    try:
        A,first=load()
        torso=room.m.body('torso_link').id
        for a in A:
            angles=[]
            for q in a['qpos']:
                room.d.qpos[:]=q
                mj.mj_fwdPosition(room.m,room.d)
                z=room.d.xmat[torso].reshape(3,3)[:,2]
                angles.append(np.degrees(np.arctan2(z[0],z[2])))
            a['pitch']=np.array(angles)
        begin=215
        assert (len(A[0]['time'])-1-begin)%2==0
        shots=[dict(start_tick=begin,columns=[0,1],end_cards=True,frames=(len(A[1]['time'])-begin+1)//2+25)]
        meta=dict(shots=shots,inputs=[a['src'] for a in A],first_distinct_ctrl_tick=first,first_distinct_ctrl_s=first*.02,
            note='Diagnostic seed used during development of lateral support. The first unequal ctrl sample corresponds to the end of the first differing 20 ms interval. Each frame f reads tick 215+2*f until the source ends. Terminal cards retain final force and posture readings.',
            source_code={p.relative_to(T).as_posix():sha(p) for p in [T/'p202/lab/force.py',O.parent/'balance205.py',R/'support/protocol.json']})
        out=Film(MOVIE,meta,BOOK)
        for f in range(shots[0]['frames']):
            k=begin+2*f
            t=k*.02
            text_end='相同指令' if k<first else '反馈已介入'
            im,d=canvas('支撑调整 · 前倾与撤手',f'{text_end}    /    {t:.2f} s','P2.0.5    /    BALANCE')
            for j,a in enumerate(A):panel(a,j,room,k,im,d,first)
            bottom(d,'绿点为质心和地面投影。横移相对双足中点，向左为正。正面隐藏机柜。色条显示双脚承重占比。',
                f'诊断种子 {SEED}   /   原速 1.0×')
            if k in [355,469,557,581,589,637,757]:im.save(O/f'Support_{k}.jpg',quality=96,subsampling=0)
            out.append(im)
        out.close()
    finally:room.close()
if __name__=='__main__':
    if '--check' in sys.argv:
        assert verify(MOVIE,BOOK/'Support')==read(BOOK/'Support.qc.json')
        for k,v in read(BOOK/'Support.json')['source_code'].items():assert sha(T/k)==v,k
        print('Support.mp4 verified')
    else:render()
