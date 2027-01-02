"""P208 matched-speed 8 m and boundary diagnosis. No time warping or pose replacement."""
from reels import *
import json
def pick():
    # Minimize the spread of 4 measured speeds among 8 m starts with 3 or more cruise events per series.
    # No restriction on pass/fail or displacement error.
    q=[]
    for seed in range(2188010,2188020):
        rows=[read(STATS/f'{seed}_{s}.json')['row'] for s in TAGS]
        if all(r['cruise_hits']>=3 and r['cruise_mps'] is not None for r in rows):
            q.append((float(np.ptp([r['cruise_mps'] for r in rows])),seed))
    return min(q)[1]
def failure(seedlist):
    # First failure by numeric seed. Prefer falls, then terminal instability, then terminal offsets.
    rows=[read(STATS/f'{seed}_New.json')['row'] for seed in seedlist]
    for test in [lambda r:r['fall_any'],lambda r:not r['goal_once_and_stable'],lambda r:not r['goal_at_end_and_stable']]:
        ids=[r['seed'] for r in rows if test(r)]
        if ids:return ids[0]
    return None
def terminal(t,a):
    v=round(t*50)
    lo=max(0,v-10)
    if v<=lo:return 0.
    return (a['qpos'][v,0]-a['qpos'][lo,0])*50/(v-lo)
def body(room,a,z,direction):
    room.target=a['case']['dist']
    aim=np.array([a['cx'][z]+.04,a['cy'][z],.68])
    return room.get(a,z,angle(aim,-97. if direction=='side' else 0.,3.19,6.,30.),cabinet=False,marker=direction=='front')
def draw(room,A,shot,f,caption):
    k=shot['start_tick']+2*f
    im=Image.new('RGB',(1920,1080),BG)
    d=ImageDraw.Draw(im)
    text(d,36,46,'ASTERIA',31,TEXT,True)
    text(d,211,47,'/    G1     +     P2.0.8',24,MUTED)
    text(d,960,46,caption,32,TEXT,True,anc='mm')
    text(d,1884,48,'原速    1×      /      25 fps',23,TEXT,anc='rm')
    d.line((36,91,1884,91),fill=GRID,width=2)
    for j,a in enumerate(A):
        x=36+j*936;tag=a['tag'];r=a['r'];c=a['case']
        n=len(a['time']);z=min(k,n-1);q=a['qpos'][z]
        text(d,x,128,NAMES[tag]+'    /    '+MODE[tag],25,COL[tag],True)
        text(d,x+912,128,f"#{c['seed']}       {c['dist']:g} m     /     指令 {c['request']:.3f} m/s",22,TEXT,anc='rm')
        if k<n:
            im.paste(body(room,a,k,'side'),(x,164))
            im.paste(body(room,a,k,'front'),(x+462,164))
        else:
            d.rectangle((x,164,x+911,803),fill='#101E2C')
            endcard(d,x+230,a)
        d.rectangle((x,810,x+911,814),fill=GRID)
        d.rectangle((x,810,x+round(911*np.clip(q[0]/c['dist'],0,1)),814),fill=COL[tag])
        text(d,x,857,f'原始时间    {z*.02:.2f} s',22,TEXT)
        text(d,x+912,857,f"骨盆前移    {q[0]-a['qpos'][0,0]:.3f} m     /     近 0.2 s 前速    {terminal(z*.02,a):+.2f} m/s",22,TEXT,anc='rm')
        weights=a['grf'][z];p=weights[0]/weights.sum() if weights.sum()>1. else None
        d.rectangle((x,896,x+911,907),fill=GRID)
        if p is not None:
            u=round(p*911)
            d.rectangle((x,896,x+911,907),fill=R)
            if u:d.rectangle((x,896,x+u,907),fill=L)
        text(d,x,951,'左脚   %.0f N'%weights[0],23,L,True)
        text(d,x+912,951,'右脚   %.0f N'%weights[1],23,R,True,anc='rm')
        text(d,x+456,951,f"骨盆倾斜    {np.degrees(2*np.arcsin(min(1.,np.linalg.norm(q[4:6])))):.1f}°",22,MUTED,anc='mm')
    note='同一初态与目标。上条为前向进度，下条为双脚承重比例。绿点为质心及其投影。' if A[0]['r']['seed']==A[1]['r']['seed'] else '两侧工况不同，按各自原始时间播放。回合终止即显示结果，未延长跌倒动作。'
    d.line((36,1004,1884,1004),fill=GRID,width=2);text(d,36,1038,note,22,MUTED)
    text(d,1884,1038,'MuJoCo    /    G1    /    500 Hz',22,MUTED,anc='rm')
    return im
def make2(title,seq,caption,start=0):
    A=[dataset(*q) for q in seq]
    if seq[0][0]==seq[1][0]:assert A[0]['r']['reset_sha256']==A[1]['r']['reset_sha256']
    e=[(len(a['time'])-start+1)//2 for a in A]
    assert min(e)>0
    shot=dict(start_tick=start,frames=max(e)+28,columns=[0,1],end_cards=True,valid_frames=e,title=caption)
    movie=Film(O/(title+'.mp4'),dict(inputs=[a['src'] for a in A],shots=[shot],
        dependencies={'p208/screen/reels.py':sha(O/'reels.py')},
        note='Uncut 50 Hz to 25 fps. Both pairs of views are synchronized to tick start_tick + 2*f. Load fraction calculated from previous 20 ms of floor normal forces, blank if total <=1 N. End cards require final frame in gate.'),BOOK)
    room=Gallery(A[0],450,640)
    try:
        for f in range(shot['frames']):
            im=draw(room,A,shot,f,caption)
            if f in [min(e)-15,max(e)+10]:im.save(O/f'{title}_{f}.jpg',quality=94)
            movie.append(im)
        movie.close()
    finally:room.close()
def verify2(title):
    p=BOOK/title
    v=read(p.with_suffix('.json'))
    assert verify(O/(title+'.mp4'),p)==read(p.with_suffix('.qc.json'))
    for dep,sha0 in v['dependencies'].items():assert sha(T/dep)==sha0
    shot=v['shots'][0]
    for j,r in enumerate(v['inputs']):
        assert sha(T/r['audit'])==r['metrics']['aux_sha']
        assert (r['ticks']-shot['start_tick']+1)//2==shot['valid_frames'][j]
    print(title,'verified',v['duration'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',nargs='+')
    p.add_argument('--matched',action='store_true')
    p.add_argument('--limits',type=int,nargs=2)
    p.add_argument('--start',type=int,default=0)
    args=p.parse_args()
    for title in args.check or []:verify2(title)
    if args.matched:
        seed=pick()
        make2('Matched',[(seed,'Mild'),(seed,'New')],'八米走停    /    节奏与换重')
    if args.limits:make2('Limits',[(seed,'New') for seed in args.limits],'失稳与停车偏差',args.start)
