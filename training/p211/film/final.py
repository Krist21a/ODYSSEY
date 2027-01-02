"""Final integrated cabinet trial and matched stroke unloading ablation, all at real speed."""
from pathlib import Path
import sys,csv
O=Path(__file__).resolve().parent
T=O.parents[1]
sys.path[:0]=[str(T/'p204/film'),str(T)]
from studio import *
from p211.film import make as b
ROOT=O.parent/'cross/endstroke'
MOVIE=O/'Final.mp4'
BOOK=O/'audit'
SEED=2521700
def load(label,base=False):
    root=ROOT/'base' if base else ROOT
    path=root/f'{SEED}_{label}.npz'
    a=trace(path)
    with (root/'results.csv').open(encoding='utf-8-sig') as stream:
        row=next(r for r in csv.DictReader(stream) if r['seed']==str(SEED) and r['condition']==label)
    assert a['src']['sha256']==row['sha']
    assert a['case']['condition']==label and a['case']['seed']==SEED and 'ctrl2' in a
    b.audit(a)
    r=a['r']
    t0=round(r['probe_start']*50)
    with np.load(ROOT/f'{SEED}.npz') as tmpl:
        np.testing.assert_array_equal(a['ctrl'][:t0+1],tmpl['ctrl'][:t0+1])
    np.testing.assert_array_equal(a['history_ref'],np.load(ROOT/f'{SEED}.npy'))
    f=a['contacts2'][:,1]
    cm=a['compliance']
    y=np.zeros(len(f));y[np.rint(cm[:,0]*500).astype(int)]=1000*cm[:,1]
    on=np.flatnonzero(a['power2'][:,1])
    a.update(peak=np.maximum.accumulate(f),impulse=.002*np.cumsum(f),hit=float(np.flatnonzero(f>=.065)[0]*.002),
        decision=r['decision_t'],action=r['action'],power_t=float(on[0]*.002) if len(on) else None,
        trip=r['protect'][0][0] if r['protect'] else None,yield_max=np.maximum.accumulate(y))
    assert np.isclose(a['peak'][-1],float(row['peak'])) and np.isclose(a['impulse'][-1],float(row['impulse']))
    a['src'].update(policy=str(a['policy']),reflex=True,version='Guard' if base else 'Guard + taper',
        success=r['success'],stable=r['stable'],clear=r['clear'],fall=r['fall'],power=r['power'],safe=r['safe'],
        decision=a['decision'],action=a['action'],power_t=a['power_t'],peak=r['peak'],impulse=r['impulse'],
        duration=r['duration'],trip=a['trip'],taper=[e for e in r['events'] if e['kind']=='taper'])
    print(label,a['src']['version'],r['peak'],r['impulse'],'verified',flush=True)
    return a

def triple(A,room,k):
    im,d=canvas('全身作业 · 接近、试探与撤手',f'原速  1.0×    /    {k*.02:.2f} s','ASTERIA    /    FIRST LIGHT')
    for j,a in enumerate(A):
        x=36+624*j
        n=len(a['time'])-1
        key=min(k,n)
        idx=key*10
        msg,c=b.status(a,key)
        text(d,x,128,['常规','高静摩擦','机械锁死'][j],26,FG,True)
        text(d,x+600,128,msg,22,c,True,anc='rm')
        pic=b.image_at(room,a,k).crop((155,0,755,526))
        im.paste(pic,(x,163))
        text(d,x,730,'峰值   %.2f N'%a['peak'][idx],24,AMBER,True)
        text(d,x+600,730,'冲量   %.3f N·s'%a['impulse'][idx],23,FG,anc='rm')
        t0=5500
        if idx>=t0:
            graph(d,x,778,598,98,[a['contacts2'][t0:7001,1]],8,[AMBER],min(1500,idx-t0))
        else:
            for yy in [778,827,876]:d.line((x,yy,x+598,yy),fill=LINE)
        for l in range(4):text(d,x+15+l*189,900,f'{11+l} s',18,SUB,num=True,anc='mm')
        text(d,x,955,'杆角   %.3f rad'%max(0.,a['device2'][idx,1]),23,FG)
        text(d,x+598,955,'已复电' if a['power2'][idx,1] else '未通电',23,GREEN if a['power2'][idx,1] else SUB,True,anc='rm')
    bottom(d,'同一初态与步态。橙线为 11–14 秒内掌缘与拨板的法向力，纵轴 0–8 N。控制器使用模拟接触力。',
           '种子 2521700   /   9.81 m/s²')
    return im

def run():
    first=trace(ROOT/f'{SEED}_normal.npz')
    room=Room(first,*b.SIZE)
    try:
        A=[load(k) for k in ('normal','friction','locked')]+[load('tight',True),load('tight')]
        for a in A[1:]:
            for key in ('qpos','qvel'):np.testing.assert_array_equal(A[0][key][0],a[key][0])
        assert all(a['r']['success'] for a in A[:2]) and A[2]['r']['safe']
        assert A[3]['case']==A[4]['case'] and A[3]['r']['peak']>23.14 and A[4]['r']['peak']<4.38
        assert A[3]['r']['success'] and A[4]['r']['success']
        assert A[4]['src']['taper'] and not A[3]['src']['taper']
        t=A[4]['src']['taper'][0]['t']
        np.testing.assert_array_equal(A[3]['ctrl2'][:round(t*500)+1],A[4]['ctrl2'][:round(t*500)+1])
        shots=[dict(start_tick=0,frames=440,end_cards=True,columns=[0,1,2],title='三工况连续作业'),
               dict(start_tick=530,frames=180,end_cards=True,columns=[3,4],scale_N=25,title='偏紧柜 · 末段提前卸力')]
        files=[O/'make.py',ROOT/'results.csv',ROOT/'base/results.csv',ROOT/'frozen.json',ROOT/f'{SEED}.npz',
               ROOT/f'{SEED}.npy',ROOT.parent/'endstroke.py',ROOT.parent/'taper.py']
        out=Film(MOVIE,dict(inputs=[a['src'] for a in A],shots=shots,
            source_files={p.relative_to(T).as_posix():sha(p) for p in files},
            note='P205 support + P211 Guard with stroke taper. The final comparison differs only in the taper. Control tick = start_tick + 2*f until end card. Each recorded ctrl2 sequence was reintegrated at 500 Hz. The graph covers 11-14 s in the first shot and 11-14.5 s in the second.'),BOOK)
        for i,s in enumerate(shots):
            for f in range(s['frames']):
                k=s['start_tick']+2*f
                if not i:im=triple(A[:3],room,k)
                else:
                    im=b.scene(A[3:], [room,room],s,f)
                    d=ImageDraw.Draw(im)
                    for j,x in enumerate([36,974]):
                        d.rectangle((x,100,x+398,155),fill=BG)
                        text(d,x,128,['未加末段卸力','提前卸力'][j],27,[BLUE,GREEN][j],True)
                if k in [218,390,586,634,664,782]:im.save(O/f'Final_{i}_{k}.jpg',quality=95,subsampling=0)
                out.append(im)
        out.close()
    finally:room.close()
if __name__=='__main__':
    if '--check' in sys.argv:
        assert verify(MOVIE,BOOK/'Final')==read(BOOK/'Final.qc.json')
        for p,v in read(BOOK/'Final.json')['source_files'].items():assert sha(T/p)==v,p
        print('Final.mp4 verified')
    else:run()
