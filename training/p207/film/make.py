"""P207. 1x flat-ground comparisons and four preselected anonymous trials, all 25 fps."""
from pathlib import Path
import csv,sys,random,argparse
O=Path(__file__).resolve().parent
T=O.parents[1]
sys.path[:0]=[str(T/'p204/film'),str(T)]
from studio import *
from p203.film.make import human
from p207.audit.evaluate import PROTO
TRACE=O.parent/'traces'
AUDIT=O.parent/'audit'/'replayed'
BOOK=O/'manifest'
BLIND=O/'blind'
MAIN=O/'Walk.mp4'
ORDER_SEED=207951
KEY_SEEDS=list(range(2176100,2176104))
TAGS=['P206','BC','PPO']
LABEL=['P2.0.6   /   基线','P2.0.7   /   BC 蒸馏','P2.0.7   /   PPO＋蒸馏']
COLORS=[BLUE,AMBER,GREEN]

def load(seed,tag):
    key=f'{seed}_{tag}'
    path=TRACE/(key+'.npz')
    auxfile=AUDIT/(key+'.npz')
    rec=read(AUDIT/(key+'.json'))
    assert rec['proto']==PROTO
    row=rec['row']
    assert row['exact'] and row['tag']==tag and row['seed']==seed
    assert sha(auxfile)==row['aux_sha'] and sha(path)==row['sha256']
    a=npz(path)
    b=npz(auxfile)
    case=json.loads(str(a['scenario']))
    n=len(a['time'])
    assert n==row['ticks'] and case['flat'] and n>1
    np.testing.assert_allclose(a['time'],np.arange(n)*.02,rtol=0,atol=1e-8)
    src=dict(path=row['path'],sha256=row['sha256'],case=case,tag=tag,ticks=n,metrics=row,
             audit=auxfile.relative_to(T).as_posix(),aux_sha=row['aux_sha'])
    if tag!='P206':
        actors=read(O.parent/'audit'/'release'/'actors.json')
        matching=[v for v in actors['trials'] if v['path']==row['path']]
        assert len(matching)==1
        source=matching[0]
        assert source['sha256']==row['sha256'] and sha(T/source['policy'])==source['weights']
        assert not a['assist'].any() and np.all(a['source']=='neural29')
        assert max(source['max_error'].values())<1.e-9
        src.update(actor=source)
    a.update(case=case,src=src,r=row,com=b['com'],grf=b['grf'],steps=b['steps'],
             cx=smooth(a['qpos'][:,0],12),cy=smooth(a['qpos'][:,1],12),power2=np.zeros((10*n,2),bool))
    return a

def cohort(seed,tags):
    A=[load(seed,tag) for tag in tags]
    for a in A[1:]:
        assert a['r']['reset_sha256']==A[0]['r']['reset_sha256']
        assert a['r']['condition']==A[0]['r']['condition']
        for key in ['qpos','qvel','ctrl']:np.testing.assert_array_equal(a[key][0],A[0][key][0])
    return A

def blind_order():
    rng=random.Random(ORDER_SEED)
    seeds=KEY_SEEDS.copy();rng.shuffle(seeds)
    order=[0,0,1,1];rng.shuffle(order)
    return [dict(file=f'Take_{j+1:02d}.mp4',seed=s,columns=[u,1-u]) for j,(s,u) in enumerate(zip(seeds,order))]

def reviewer_pack():
    BLIND.mkdir(exist_ok=True)
    BOOK.mkdir(exist_ok=True)
    pairs=blind_order()
    save(BOOK/'key.json',dict(pairs=pairs,tags=TAGS[::2],rng=ORDER_SEED,
        selection='First four 4 m matched seeds at 0.405 m/s, no selection on outcome. Balanced placement.'))
    with (BLIND/'ratings.csv').open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.writer(out)
        w.writerow(['匿名编号','影片','起步','步幅与节奏','重心转移','上肢协调','减速停稳','整体自然度','依据和片内时间'])
        for row in pairs:w.writerow(['',row['file'],'','','','','','',''])
    (BLIND/'观看说明.txt').write_text(
        '按文件编号以原速播放。上排正面，下排侧面，左右各为一条真实仿真回合。两个视角同步，左右位置在各片间会变化。'
        '画面提前转为空白代表该回合已结束。仅按看得到的阶段评分。若任一侧没有执行该阶段，请填“无法判断”。\n\n'
        '复制 ratings.csv，写入自选匿名编号，并给每个项目填写“左”“右”“相当”或“无法判断”。'
        '可补充判断依据和片内时间。完成前请不要查看主片、其他文件夹或讨论版本信息。','utf-8-sig')
    return pairs

def body(room,a,k,front,marker=False):
    aim=np.array([a['cx'][k]+(.0 if front else .045),a['cy'][k],.68])
    return room.get(a,k,angle(aim,0. if front else -96.,3.17,6.,30.),cabinet=False,marker=marker)
def lengths(A):return [(len(a['time'])+1)//2 for a in A]

def blind(row):
    A=cohort(row['seed'],TAGS[::2]);idx=row['columns']
    n=max(lengths(A))
    room=Room(A[0],950,534)
    try:
        shot=dict(start_tick=0,columns=idx,frames=n,end_cards=True,valid_frames=[lengths(A)[i] for i in idx])
        movie=Film(BLIND/row['file'],dict(shots=[shot],inputs=[a['src'] for a in A],
            note='Both rows use tick 2*f. An ended view goes blank for the remaining frames. No cropping by performance.'),BOOK)
        for f in range(n):
            im=Image.new('RGB',(W,H),BG)
            k=2*f
            for col,j in enumerate(idx):
                a=A[j]
                if k>=len(a['time']):continue
                for view in (0,1):
                    im.paste(body(room,a,k,not view),(5+col*960,3+view*540))
            movie.append(im)
        movie.close()
    finally:room.close()

def metric(x,fmt):return '—' if x is None else fmt%x
def outcome(a):
    r=a['r']
    if r['fall_any']:return '触发跌倒判据',PINK
    if r['goal_at_end_and_stable']:return '终点在位并稳站',GREEN
    if r['end_1s_stable']:return '站稳，但终点偏离',AMBER
    return '未通过末秒稳站',AMBER
def frame(room,A,shot,f):
    c=A[0]['case'];k=shot['start_tick']+2*f
    im,d=canvas(shot['title'],f"原速   1.0×    /    种子 {c['seed']}",'P2.0.7   /   WALK')
    for j,a in enumerate(A):
        r=a['r'];x=36+624*j
        n=len(a['time'])
        t=min(k,n-1)*.02
        text(d,x,128,LABEL[j],26,COLORS[j],True)
        text(d,x+600,128,f'{t:05.2f} s',23,SUB,num=True,anc='rm')
        if k<n:
            im.paste(body(room,a,k,True,True),(x,163))
            im.paste(body(room,a,k,False),(x,515))
            if not j:
                for y,s in [(190,'正视'),(542,'侧视')]:text(d,x+14,y,s,19,FG,True)
            text(d,x,893,'前向位置    %.3f m'%a['qpos'][k,0],22,FG)
            text(d,x+600,893,'横移    %+.1f cm'%(100*a['qpos'][k,1]),22,FG,anc='rm')
        else:
            word,cc=outcome(a)
            d.rectangle((x,163,x+599,856),fill='#102232')
            text(d,x+300,413,word,32,cc,True,anc='mm')
            text(d,x+300,495,'原回合结束    %.2f s'%t,23,FG,anc='mm')
            text(d,x+300,555,'末帧距目标    %.1f cm'%r['final_error_cm'],23,SUB,anc='mm')
            text(d,x+300,607,'末帧偏航    %+.1f°'%r['final_yaw_deg'],23,SUB,anc='mm')
            text(d,x,893,'前向位置    %.3f m'%a['qpos'][-1,0],22,FG)
            text(d,x+600,893,'横移    %+.1f cm'%(100*a['qpos'][-1,1]),22,FG,anc='rm')
        stats=['巡航 '+metric(r['cruise_mps'],'%.3f m/s'),'脚距 '+metric(r['step_cm'],'%.1f cm'),metric(r['cadence_spm'],'%.0f 步/分')]
        text(d,x+300,953,'   ·   '.join(stats),22,COLORS[j],True,anc='mm')
    bottom(d,'BC 由旧教师离线蒸馏，两种新策略运行时均无旧版辅助。各列按实测原速播放，速度不强制匹配。',
        f"目标 {c['dist']:g} m     /     指令 {c['request']:.3f} m/s")
    return im

def reference_frame(room,A,h,shot,f):
    im,d=canvas('步态参考  ·  不同实测速度','原速    1.0×     /    25 fps','P2.0.7   /   MOTION')
    for j,a in enumerate([A[0],A[2],h]):
        x=36+j*624
        person=j==2
        col=[BLUE,GREEN,AMBER][j]
        k=shot['samples'][f] if person else shot['start_tick']+2*f
        name=[LABEL[0],LABEL[2],'真人动捕   /   CMU 08_04'][j]
        text(d,x,128,name,26,col,True)
        text(d,x+600,128,f"{k/(120 if person else 50):05.2f} s",23,SUB,num=True,anc='rm')
        for v,y in enumerate((163,515)):
            if person:
                aim=np.array([h['track'][k]+.045*v,h['cy'],.905])
                frame=room.get(a,k,angle(aim,-96.*v,4.08,6.,30.),person=True,cabinet=False,marker=not v)
            else:frame=body(room,a,k,not v,not v)
            im.paste(frame,(x,y))
        speed=h['src']['speed'] if person else a['r']['cruise_mps']
        text(d,x+300,906,('全段骨盆前进   ' if person else '巡航骨盆前进   ')+metric(speed,'%.3f m/s'),25,col,True,anc='mm')
        line='120 Hz 骨架   /   独立参考' if person else '50 Hz 控制   /   500 Hz 物理'
        text(d,x+300,956,line,22,SUB,anc='mm')
    bottom(d,'人体与 G1 的身高和速度不同。各列保留原始时间，画面按身高分别取景。绿点为机器人质心或人体骨盆。','CMU Graphics Lab')
    return im

def main_clip(seeds):
    groups=[cohort(s,TAGS) for s in seeds]
    shots=[]
    for i,A in enumerate(groups):
        n=max(lengths(A))
        k0=0
        title='独立行走与停车  ·  原速' if i==0 else '补充工况  ·  原速'
        shots.append(dict(start_tick=k0,columns=[3*i+j for j in range(3)],title=title,frames=n+25,
                          motion_frames=n,end_cards=True,valid_frames=lengths(A)))
    h=human('08_04')
    assert float(npz(T/h['path'])['fps'])==120.
    h['src']=dict(path=h['path'],sha256=h['sha'],tag='CMU',ticks=len(h['pts']),fps=120,pitch_deg=float(h['pitch_deg']),
        speed=float((h['pts'][-1,0,0]-h['pts'][0,0,0])*120/(len(h['pts'])-1)))
    # Show the full human clip beside the first unassisted rollout with a window long enough to cover it.
    n=round(len(h['pts'])*25/120)
    gi=next(j for j,A in enumerate(groups) if min(len(a['time']) for a in A[::2])>=55+2*n)
    ref=dict(start_tick=55,columns=[3*gi,3*gi+2],human=len(groups)*3,frames=n,samples=[round(120*f/25) for f in range(n)])
    assert ref['samples'][-1]<h['src']['ticks']
    room=Room(groups[0][0],600,342)
    try:
        out=Film(MAIN,dict(inputs=[a['src'] for A in groups for a in A]+[h['src']],shots=shots+[ref],
            credit='Carnegie Mellon University Graphics Lab Motion Capture Database, NSF EIA-0196217, cgspeed BVH by Bruce Hahne. Source 08_04, native 120 Hz, constant ground leveling.',
            note='Both views use original control tick 2*f per shot. Outcome after termination includes all original samples. All recordings are unassisted actuator-only simulations. Common docking and terminal stability criteria applied.'),BOOK)
        for i,(A,s) in enumerate(zip(groups,shots)):
            for f in range(s['frames']):
                im=frame(room,A,s,f)
                if f in [24,69,s['motion_frames']-40,s['motion_frames']+1]:
                    im.save(O/f'Walk_{i}_{f}.jpg',quality=95,subsampling=0)
                out.append(im)
        for f in range(n):
            im=reference_frame(room,groups[gi],h,ref,f)
            if f==n//2:im.save(O/'Walk_CMU.jpg',quality=95,subsampling=0)
            out.append(im)
        out.close()
    finally:room.close()

def check(path):
    stem=BOOK/path.stem
    meta=read(stem.with_suffix('.json'))
    assert read(stem.with_suffix('.qc.json'))==verify(path,stem)
    for src in meta['inputs']:
        if src['tag']=='CMU':continue
        assert sha(T/src['audit'])==src['aux_sha']
        if src['tag']!='P206':
            assert sha(T/src['actor']['policy'])==src['actor']['weights']
    for shot in meta['shots']:
        if 'human' in shot:
            assert shot['samples'][-1]<meta['inputs'][shot['human']]['ticks']
            assert all(abs(k/120-f/25)<=1/240+1.e-10 for f,k in enumerate(shot['samples']))
            continue
        assert shot['valid_frames']==[(meta['inputs'][i]['ticks']+1)//2 for i in shot['columns']]
        assert len({meta['inputs'][i]['metrics']['reset_sha256'] for i in shot['columns']})==1
        assert shot['frames']==max(shot['valid_frames'])+(25 if path==MAIN else 0)
    print(path.name,'verified')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',type=int,nargs='+')
    parser.add_argument('--blind',action='store_true')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--tags',nargs=3)
    args=parser.parse_args()
    if args.tags:TAGS=args.tags
    if args.check:
        if not args.blind:check(MAIN)
        else:
            key=read(BOOK/'key.json')
            assert key['pairs']==blind_order() and key['tags']==TAGS[::2]
            for trial in key['pairs']:
                path=BLIND/trial['file']
                m=read(BOOK/(path.stem+'.json'))
                assert m['shots'][0]['columns']==trial['columns']
                assert [src['tag'] for src in m['inputs']]==key['tags']
                assert all(src['case']['seed']==trial['seed'] for src in m['inputs'])
                check(path)
    else:
        if args.seeds:main_clip(args.seeds)
        if args.blind:
            for trial in reviewer_pack():blind(trial)
