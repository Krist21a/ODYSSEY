"""Compare P203/P204 at the same elapsed time. Run from training with python -B p204/film/make.py."""
from studio import *
import argparse, csv, random
from p202.lab.force import replay
O=Path(__file__).resolve().parent
R=O.parent/'run'
BOOK=O/'audit'
BLIND=O/'blind'
MAIN=O/'Footfall.mp4'
TRIALS=3
SHUFFLE=891352
VERSIONS=('P2.0.3','P2.0.4')
CHAPTERS=('正面 · 重心转移','侧面 · 减速与抬臂','特写 · 落脚与承重')
SIZE=(910,642)
X=(36,974)

def order():
    # Determine trial selection solely by measured speed proximity, no score, success or motion screening.
    candidates=[]
    for seed in range(2144100,2144116):
        values=[]
        for v in ('P203','P204'):
            path=R/'traces'/f'{seed}_{v}.npz'
            with np.load(path) as q:values.append(json.loads(str(q['result']))['cruise'])
        delta=abs(values[0]-values[1])
        candidates.append(dict(seed=seed,cruise=values,delta=delta,offset=max(abs(v-.43) for v in values)))
    selected=sorted([row for row in candidates if row['delta']<=.015],key=lambda r:(r['offset'],r['delta'],r['seed']))[:TRIALS]
    assert selected
    rng=random.Random(SHUFFLE)
    shuffled=[r['seed'] for r in selected]
    rng.shuffle(shuffled)
    # Counterbalance the left panel, randomize which identity appears more often in an odd-sized set.
    rng_start=rng.randrange(2)
    swaps=[(i+rng_start)%2 for i in range(len(shuffled))]
    rng.shuffle(swaps)
    for k,(seed,swap) in enumerate(zip(shuffled,swaps)):
        rec=next(r for r in selected if r['seed']==seed)
        rec.update(trial=k+1,columns=[swap,1-swap])
    save(BOOK/'key.json',dict(rng=SHUFFLE,versions=VERSIONS,selection='Nearest worst absolute deviation from 0.43 among |cruise delta| <= 0.015. No sorting on success or outcome.',pairs=candidates,selected=selected))
    return selected

def load_pair(row,annotate,preview=False):
    pairs=[]
    for name in ['P203','P204']:
        p=T/'p203/run/movie.npz' if preview else R/'traces'/f"{row['seed']}_{name}.npz"
        a=trace(p)
        r=a['r']
        t=a['time']
        win=(t>1.)&(t<r['approach_done']-.75)
        x=a['qpos'][win,0]
        speed=(x[-1]-x[0])/np.ptp(t[win])
        assert abs(speed-r['cruise'])<1.e-4
        a['src'].update(measured_speed=r['cruise'],duration=t[-1],approach_done=r['approach_done'],success=r['success'])
        if annotate:
            rec=replay(a)
            f=rec['ground'][1:,:,:,2].reshape(-1,10,2,4).mean(1).sum(2)
            a['force']=np.vstack(([0.,0.],f))
            a['gap']=np.abs(np.diff(a['feet'].mean(2)[:,:,0],axis=1)[:,0])*100.
            a['src'].update(replay_exact=True,grf_sha256=hashlib.sha256(f.tobytes()).hexdigest())
        pairs.append(a)
    old,new=pairs
    for field in ['seed','dist','side','g','mu','resistance','locked']:assert old['case'][field]==new['case'][field]
    for field in ['qpos','qvel']:np.testing.assert_array_equal(old[field][0],new[field][0])
    if not preview:
        assert old['src']['state']!=new['src']['state'] and old['case']['seed']==row['seed']
        assert abs(old['r']['cruise']-new['r']['cruise'])<=.015
    return pairs

def shots(A,columns,annotate):
    end=max(a['r']['approach_done'] for a in A)+1.3
    cuts=[(0,end),(0,end+.72),(max(1.,end-5.2),end)]
    return [dict(view=CHAPTERS[i],start_tick=2*int(lo*25),frames=round(hi*25)-int(lo*25),columns=columns)
            for i,(lo,hi) in enumerate(cuts[:3 if annotate else 2])]

def camera(a,k,mode):
    x=a['cx'][k]
    if mode==0:return angle(np.array([x,0.,.68]),0,3.,6.,30.)
    if mode==1:return angle(np.array([x+.13,.0,.69]),-103,3.,6.,30.)
    return angle(np.array([x+.054,.0,.185]),-107,1.02,11.,31.)

def decor(panels,A,cols,k,mode,trial,blind=False):
    side=f'MuJoCo    /    1.0×     ·     {k*.02:05.2f} s'
    section=('正面','侧面')[mode] if blind else CHAPTERS[mode]
    im,d=canvas(section,side,'观察组   %02d'%trial if blind else 'FIRST LIGHT    /    GAIT')
    for col,who in enumerate(cols):
        x=X[col]
        a=A[who]
        pic=panels[who]
        im.paste(pic,(x,164))
        if blind:
            text(d,x+455,128,'AB'[col],31,FG,True,anc='mm')
            continue
        text(d,x,129,VERSIONS[who],29,(BLUE,GREEN)[who],True)
        text(d,x+910,129,'巡航实测    %.3f m/s'%a['r']['cruise'],24,FG,anc='rm')
        loads=a['force'][k]
        text(d,x,847,'双足前后差   %.1f cm'%a['gap'][k],24,FG,True)
        for foot,c in enumerate((BLUE,AMBER)):
            label=('左脚','右脚')[foot]
            value='—' if not k else '%.0f N'%max(0.,loads[foot])
            text(d,x+710+foot*197,847,f'{label}   {value}',24,c,True,anc='rm')
        graph(d,x,889,908,82,a['force'][:a['end']+1].T,a['scale'],[BLUE,AMBER],k)
    if blind:
        text(d,960,892,'请分别观察步幅、躯干横摆和停车时的衔接',28,FG,anc='mm')
        bottom(d,'两侧同步起步，保持原速。正面隐藏机柜。','全身动作评分    /    A、B 或相当')
    else:
        detail='正面隐藏机柜。' if mode==0 else '两侧同一仿真时刻。'
        bottom(d,detail+f"曲线为双脚竖直地面反力，按前 20 ms 平均。纵轴 0–{A[0]['scale']} N。",f"种子 {A[0]['case']['seed']}     /     {A[0]['case']['g']} m/s²")
    return im

def run(row,main=False,preview=False):
    A=load_pair(row,main,preview)
    plan=shots(A,[0,1],main)
    if main:
        end=max(shot['start_tick']+2*(shot['frames']-1) for shot in plan)
        scale=int(np.ceil(max(a['force'][:end+1].max() for a in A)/100)*100)
        for a in A:a.update(end=end,scale=scale)
    def meta(ch):
        return dict(inputs=[a['src'] for a in A],shots=ch,alignment='50 Hz controller sample = start_tick + 2 * zero-based frame in shot. Front and detail hide the cabinet. Camera translates only, without retiming or pose interpolation.',force_script=sha(T/'p202/lab/force.py'),trial=row['trial'])
    if not preview:
        if main:movie=Film(MAIN,meta(plan),BOOK)
        anon=Film(BLIND/('Trial_%02d.mp4'%row['trial']),meta(shots(A,row['columns'],False)),BOOK)
    room=Room(A[0],*SIZE)
    try:
        for mode,shot in enumerate(plan):
            indices=[0,shot['frames']//2,shot['frames']-1] if preview else range(shot['frames'])
            for frame in indices:
                k=shot['start_tick']+2*frame
                pictures=[room.get(a,k,camera(a,k,mode),cabinet=(mode==1)) for a in A]
                if main:
                    im=decor(pictures,A,[0,1],k,mode,row['trial'])
                    if preview:
                        text(ImageDraw.Draw(im),960,90,'LAYOUT ONLY / DUPLICATE P203',20,PINK,True,anc='mm')
                        im.resize((1152,648),Image.Resampling.LANCZOS).save(O/f'test_{mode}_{frame}.jpg',quality=93)
                    else:
                        if frame==shot['frames']//2:im.save(O/f'view_{mode+1}.jpg',quality=96,subsampling=0)
                        movie.append(im)
                if mode<2 and not preview:
                    anon.append(decor(pictures,A,row['columns'],k,mode,row['trial'],True))
    finally:room.close()
    if not preview:
        if main:movie.close()
        anon.close()

def form(rows):
    BLIND.mkdir(exist_ok=True)
    with (BLIND/'ratings_template.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        writer.writerow(['匿名评审编号','片段','步幅自然度','重心转移','停车与抬臂衔接','整体自然度','备注'])
        for r in sorted(rows,key=lambda v:v['trial']):writer.writerow(['','Trial_%02d'%r['trial'],'','','','',''])
    (BLIND/'观看说明.txt').write_text(
        '请在看带版本名的影片前，按片段编号依次以原速观看。每个片段先展示正面，再重复相同路段的侧面。'
        '同一片段的左右位置固定，不同片段的左右顺序可能变化。正面隐藏机柜。\n\n'
        '请复制 ratings_template.csv，为每一项独立填写 A、B、相当或无法判断。可在备注里记录最明显的时间点。'
        '只按动作观感评分，不要猜测版本，也不要填写姓名。评分前请勿查看其他目录的资料。\n','utf-8-sig')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample',action='store_true')
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    BOOK.mkdir(exist_ok=True)
    if args.sample:run(dict(trial=1,columns=[0,1]),True,True)
    elif args.check:
        key=read(BOOK/'key.json')
        for p in [MAIN]+[BLIND/('Trial_%02d.mp4'%r['trial']) for r in key['selected']]:
            stem=BOOK/p.stem
            assert verify(p,stem)==read(stem.with_suffix('.qc.json'))
            assert read(stem.with_suffix('.json'))['force_script']==sha(T/'p202/lab/force.py')
            print(p.name,'verified')
    else:
        selected=order()
        form(selected)
        for i,row in enumerate(selected):run(row,not i)
