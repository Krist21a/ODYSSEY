"""Only the blind folder goes to reviewers. Randomized panel identity is kept outside it."""
from make import *
SEED=2065801
def plan_blind():
    rng=random.Random(SEED)
    seeds=list(IDS[:4]);rng.shuffle(seeds)
    side=[0,0,1,1];rng.shuffle(side)
    return [dict(file='Pair_%02d.mp4'%(j+1),seed=sd,columns=[k,1-k]) for j,(sd,k) in enumerate(zip(seeds,side))]
def review_material():
    BLIND.mkdir(exist_ok=True)
    BOOK.mkdir(exist_ok=True)
    p=plan_blind()
    save(BOOK/'blind_key.json',dict(seed=SEED,versions=['P205_support','P206'],pairs=p,
        selection='First four paired seed IDs, without outcome screening. Two left assignments per policy.'))
    with (BLIND/'ratings_template.csv').open('w',encoding='utf-8-sig',newline='') as dst:
        w=csv.writer(dst)
        w.writerow(['匿名编号','文件','步幅自然度','重心转移','收步是否干净','行走转抬臂','整体自然度','备注或时间点'])
        for trial in p:w.writerow(['',trial['file'],'','','','','',''])
    (BLIND/'观看说明.txt').write_text(
      '请先观看本文件夹的视频，按文件编号依次播放，保持原速。请勿提前查看带版本名的主片。上排为正面，下排为侧面，左右两列各代表一次仿真。'
      '同一个文件内上下视角同时播放，左右身份固定，不同文件的左右身份可能变化。为便于观察，已隐藏机柜。\n\n'
      '复制 ratings_template.csv，填写自己设定的匿名编号。请按每项观察到的自然度独立填写“左”“右”“相当”或“无法判断”。'
      '不需要推测版本名称。自愿在备注中记录判断依据和片内时间。','utf-8-sig')
    return p
def render(row):
    A=pair(row['seed'])
    cols=row['columns']
    # Equal time limit in the two columns, independent of measured stop or arm onset.
    n=min(206,min(len(a['qpos']) for a in A)//2)
    shot=dict(start_tick=0,frames=n,columns=cols)
    path=BLIND/row['file']
    room=Room(A[0],950,534)
    try:
        movie=Film(path,dict(inputs=[a['src'] for a in A],shots=[shot],renderer=sha(O/'make.py'),
            note='Matching camera angles and scale. Both panels use the same original tick = 2*frame. Cabinet hidden. No overlays.'),
            BOOK)
        for f in range(n):
            im=Image.new('RGB',(W,H),BG)
            k=2*f
            for col,j in enumerate(cols):
                a=A[j]
                for view in (0,1):
                    aim=np.array([a['cx'][k]+view*.047,0.,.68])
                    cam=angle(aim,-94.*view,3.05,6.,30.)
                    im.paste(room.get(a,k,cam,cabinet=False),(5+col*960,3+view*540))
            movie.append(im)
        movie.close()
    finally:room.close()
def verify_all():
    p=plan_blind()
    assert read(BOOK/'blind_key.json')['pairs']==p
    assert sorted(i['columns'][0] for i in p)==[0,0,1,1]
    for row in p:
        path=BLIND/row['file']
        stem=BOOK/path.stem
        z=read(stem.with_suffix('.json'))
        assert z['renderer']==sha(O/'make.py') and z['shots'][0]['columns']==row['columns']
        assert all(r['case']['seed']==row['seed'] for r in z['inputs'])
        assert verify(path,stem)==read(stem.with_suffix('.qc.json'))
        print(path.name,'verified')
if __name__=='__main__':
    if '--check' in sys.argv:verify_all()
    else:
        for row in review_material():render(row)
