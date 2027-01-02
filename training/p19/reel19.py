"""Choose quantitative examples and replay from the frozen policy in fresh simulators."""
from evaluate19 import *
LABEL={'p18':'P1.8   /   全身模仿','p19':'P1.9   /   步态重建'}
REASON={'pass':'精停达标','fall':'跌倒','pause':'中停未稳','position':'位置超限','heading':'朝向超限','moving':'末段未稳','no_steps':'落脚不足'}
def record(job):
    s,name,hashcode=job;seed=s['seed']
    path=EVAL/f'traces/{seed}_{name}.npz'
    r=perform(name,s,path)
    assert fingerprint(r)==hashcode
    with np.load(path) as z:
        assert all(z[k].dtype.kind!='O' for k in z.files)
        assert np.isfinite(z['load']).all() and z['load'].shape==(r.n+1,2)
        assert np.isfinite(z['com']).all() and np.ptp(z['com'][:,2])>.0001
        assert 245.<np.mean(z['load'][20:].sum(1))<420.
    return dict(seed=seed,name=name,sha256=digest(path),hash=hashcode,samples=r.n+1)
def build():
    entries=load(EVAL/'episodes.json')
    spec={s['seed']:s for g,c,s in load(EVAL/'specs.json')}
    rows={(r['seed'],r['family']):r for r in entries}
    def choose(group,k,field='advance_cm',direction=None):
        a=[r for r in entries if r['suite']==group and r['category']==k and r['family']=='p19' and r[field]!=None]
        if direction:a=[r for r in a if spec[r['seed']]['w']*direction>0]
        b=[r for r in a if r['alive'] and rows[r['seed'],'p18']['alive']]
        center=np.median([x[field] for x in b])
        good=[r for r in b if r['precise'] and rows[r['seed'],'p18']['precise']]
        return min(good or [r for r in b if r['precise']] or b,key=lambda r:abs(r[field]-center))['seed']
    def take(seed,title,note,desc,view='oblique',**kwargs):
        def row(name):
            a=rows[seed,name]
            return {'label':LABEL[name],'path':f'traces/{seed}_{name}.npz','cadence':a['cadence'],'speed_mps':a['mean_forward_mps'],
                'result':REASON.get(a['reason'],'未达标'),'error_cm':a['error_cm'],'pass':bool(a['precise']),
                'pose_deg':a['pose_deg'],'step_cm':a['advance_cm']}
        return dict(title=title,note=note,seed=seed,event=desc,tracks=[row('p18'),row('p19')],view=view,
                    hold_s=.64,cue_names=CUES,movie=True,**kwargs)
    slow=choose('level','speed174');normal=choose('level','speed260')
    fast=choose('level','speed310');judge=choose('level','speed218','com_transfer_cm')
    change=choose('walk','tempo');stop=choose('action','pause','switch_jerk')
    curve=choose('walk','curve',direction=1);gaze=choose('action','open','switch_jerk')
    turn=choose('action','corner','switch_jerk')
    chain=choose('chain','sequence','switch_jerk');rapid=choose('action','rapid','switch_jerk')
    show=[]
    show.append(take(normal,'同一速度指令，谁的步子更长','真人以自身速度行走。两台 G1 速度指令均为 0.26 m/s，步长按左右脚交替落地的位置计算。','SIDE BY SIDE','side',
                 human='08_04',start_s=1.24,end_s=5.24,snapshot_s=2.46))
    show.append(take(judge,'正面观察重心如何换脚','绿点是 G1 全身质心，竖线投影到地面。看左右脚的承重条与躯干横移如何配合。','WEIGHT SHIFT','front',
                 human='08_04',start_s=1.14,end_s=5.10,slow=True,snapshot_s=2.34))
    show.append(take(fast,'从脚跟着地到脚尖离地','半速观察 G1 的刚性脚掌，负高度来自软接触压入。真人骨架记录了脚踝与脚趾，没有直接测量脚跟。','HEEL AND TOE','feet',
                 close=True,human='08_04',start_s=1.84,end_s=4.44,slow=True,snapshot_s=2.26))
    show.append(take(slow,'起步时先把身体移向支撑脚','左侧是另一段真人起步记录。真人没有接收机器人的起步指令，可比较重心移动与迈步的先后。','INITIATION','oblique',
                 human='82_08',human_start_s=7.9,end_s=4.16,snapshot_s=1.94))
    show.append(take(curve,'进入弯道时如何缩步','真人完成一次自然左转，G1 跟随同一组恒定转速指令。两者转弯角度不同。','TURN ENTRY','oblique',
                 human='16_27',start_s=.42,end_s=2.42,slow=True,snapshot_s=1.62))
    show.append(take(change,'小步起走、加速、过弯再停下','两版控制器同时收到速度变化。看步幅如何随指令改变，留意制动阶段是否还需要补步。','PACE CHANGES','side',snapshot_s=2.86))
    show.append(take(chain,'一镜到底，走、转、停与重新出发','期间只初始化一次。双臂动作跨过变速、转弯和中途停车，观察重心在动作交界处是否连续。','COMBINED MOVEMENT','oblique',
                     snapshot_s=round(spec[chain]['cues'][1][1]*DT-.24,2)))
    show.append(take(rapid,'半速近看连续换手','上一动作尚未完成时，新动作已经开始。留意肩肘是否回弹，以及手臂和腰部的相对转动。','INTERRUPTIONS','upper',
                 start_s=1.16,end_s=4.54,slow=True,snapshot_s=2.64))
    show.append(take(stop,'手臂动作中停车，再次迈步','看中停时双脚是否稳住，手臂能否继续完成动作。随后机器人朝另一个方向起步。','PAUSE AND RESTART','front',
                 snapshot_s=round(spec[stop]['cues'][0][1]*DT-.22,2)))
    fail=[r for r in entries if r['family']=='p19' and not r['precise'] and rows[r['seed'],'p18']['precise']]
    if fail:
        f=min(fail,key=lambda x:(x['alive'],x['suite']!='action',x['suite']!='chain',x['seed']))
        why=REASON[f['reason']]
        show.append(take(f['seed'],'失败样例，长步也有代价','这组 P1.8 通过了精停测试，P1.9 出现'+why+'。画面保留到各自真实终止帧。','FAILURE ANALYSIS',
                 snapshot_s=max(1.,f['duration']-.38)))
    gallery=show.copy()
    new=choose('newchain','multi','switch_jerk')
    gallery.append(take(new,'新的连续指令，转弯后继续换手','独立复核序列。两版 G1 在相同的四段速度指令中执行未参与训练的动作编排。','NEW SEQUENCE',snapshot_s=2.26))
    shock=choose('challenge','move_and_reach','advance_cm')
    gallery.append(take(shock,'抬手期间受到外力','这里的冲量由模拟器施加。控制器依靠状态变化判断是否失衡，不知道冲量计划。','DISTURBANCE',snapshot_s=spec[shock]['pulses'][0][0]*DT+.25))
    gallery.append(take(gaze,'展开双臂以后再换手','比较展开双臂、倾身查看及单臂示意之间的过渡。','GESTURES','front',snapshot_s=3.8))
    gallery.append(take(turn,'连续两次转向中换手','相同指令下对比转弯、前探和收手。','TURN AND REACH',snapshot_s=2.18))
    gallery.append(take(normal,'侧面观察减速停车','人体动作和 G1 的停车指令时刻独立。看最后一步的长度和停稳后的姿态。','STOPPING','side',human='16_33',human_at_s=spec[normal]['b']*DT-1.75,snapshot_s=spec[normal]['b']*DT))
    wins=[r for r in entries if r['family']=='p19' and r['precise'] and not rows[r['seed'],'p18']['precise']]
    if wins:
        w=min(wins,key=lambda x:(x['suite']!='action',x['seed']))
        gallery.append(take(w['seed'],'上一版未能精停的例子','同初态和指令下，P1.9 完成精停，P1.8 的结果为'+REASON[rows[w['seed'],'p18']['reason']]+'。','NEW SUCCESS',snapshot_s=w['duration']*.72))
    (EVAL/'traces').mkdir(exist_ok=True)
    jobs=[(spec[s],name,rows[s,name]['hash']) for s in sorted(set(x['seed'] for x in gallery)) for name in ('p18','p19')]
    with ProcessPoolExecutor(6) as pool:proof=list(pool.map(record,jobs))
    save(EVAL/'reproduction.json',proof)
    save(EVAL/'movie.json',dict(cases=show));save(EVAL/'gallery.json',dict(cases=gallery))
    for x in gallery:print(x['seed'],x['title'],[v['result'] for v in x['tracks']])
if __name__=='__main__':build()
