"""Build a representative paired reel. Re-simulate every chosen take and check its hash."""
from evaluate18 import *
import copy
NAMES={'p17e':'P1.7E   /   自适应步态','actor18':'P1.8   /   全身模仿','cut':'P1.8   /   动作硬切','initial':'P1.8   /   优化前'}
RESULT={'pass':'精停达标','fall':'跌倒','pause':'中途未稳','moving':'末段未稳','position':'位置超限','heading':'角度超限','no_steps':'步数不足'}
def log_take(job):
    seed,model,spec,expected=job
    f=EVAL/f'traces/{seed}_{model}.npz'
    r=perform(model,spec,f)
    actual=hashlib.sha256(r.q.tobytes()+r.u.tobytes()+r.ctrl.tobytes()).hexdigest()
    assert actual==expected,(seed,model)
    with np.load(f) as data:z=dict(data)
    # Persist the entire cue schedule even if a fall truncates physical data.
    z['cue']=schedule(spec)
    active=r.cues!=0
    z['mimic_target'][active,12:]=z['upper_reference'][active]
    z['policy']=model
    np.savez_compressed(f,**z)
    return dict(seed=seed,method=model,trajectory=actual,sha256=digest(f),samples=len(r.q))
def main():
    rows=load(EVAL/'episodes.json');plan=load(EVAL/'scenarios.json')
    specs={s['seed']:s for _,s in plan['action']+plan['walk']}
    lookup={(x['seed'],x['method']):x for x in rows}
    def sample(group,compare='p17e',fail=False,task='action'):
        a=[r for r in rows if r['group']==group and r['suite']==task and r['method']=='actor18']
        if fail:
            candidates=[x for x in a if not x['precise'] and lookup[(x['seed'],compare)]['precise']]
            if not candidates:candidates=[x for x in a if not x['precise']]
            if candidates:return min(candidates,key=lambda x:(x['alive'],x['seed']))['seed']
        score='pose_deg' if task=='action' else 'cmd_jerk'
        mid=float(np.median([x[score] for x in a if x['alive']]))
        b=[x for x in a if x['precise'] and lookup[(x['seed'],compare)]['precise']]
        if not b:b=[x for x in a if x['precise'] and lookup[(x['seed'],compare)]['alive']]
        if not b:b=[x for x in a if x['alive']]
        return min(b,key=lambda x:abs(x[score]-mid))['seed']
    def take(seed,title,note,event,view='oblique',left='p17e',**kw):
        def track(m):
            a=lookup[(seed,m)]
            return {'label':NAMES[m],'path':f'traces/{seed}_{m}.npz','cadence':a['cadence'],
                  'result':RESULT.get(a['reason'],'未达精停'),'error_cm':a['error_cm'],'pass':bool(a['precise']),'pose_deg':a['pose_deg']}
        return dict(seed=seed,title=title,note=note,event=event,view=view,cue_names=CUES,
            tracks=[track(left),track('actor18')],movie=True,hold_s=.68,**kw)
    o=sample('open');rr=sample('reach');c=sample('corner');pa=sample('pause')
    rapid=sample('rapid');straight=sample('straight',task='walk');push=sample('force')
    sets=[]
    def show(time):return round(.02*time,2)
    def cue(seed,i,off=-6):return show(specs[seed]['cues'][i][1]+off)
    sets.append(take(o,'收拢双手，再展开双臂','两边走相同路线。P1.7E 只接收行走指令，P1.8 同时跟随上肢动作。中间的线框显示参考姿势。','OPEN ARMS','front',snapshot_s=cue(o,1)))
    sets.append(take(rr,'从单臂示意到另一只手前探','对照肩、肘和腰转动的先后顺序。蓝线与橙线分别记录左右肩的俯仰角。','REACH ACROSS',snapshot_s=cue(rr,0)))
    sets.append(take(straight,'只走路，不给手势指令','从侧面看同速行走。比较向前迈步时对侧的摆臂、支撑膝和手肘，再看最后收步。','WALK ONLY','side',snapshot_s=2.52))
    sets.append(take(c,'连续转向时换手','两次转弯之间不重置机器人。观察肩膀与骨盆的相对转动，以及换手时双脚如何交替支撑。','CHANGE DIRECTION',snapshot_s=cue(c,2)))
    sets.append(take(pa,'走、停、抬手、再次出发','中途必须双脚落地并停稳，再继续行走。画面下方的位置误差指骨盆与路线目标之间的水平距离。','STOP AND RESUME',snapshot_s=cue(pa,1)))
    # Hard-cut ablation under exactly the same motion cues. Prefer clips with both trajectories complete.
    cut=sample('rapid','cut')
    b=specs[cut]['cues'][0][1]
    sets.append(take(cut,'半速近看，动作切换时的肩肘','这一段左边改为 P1.8 硬切。两边都收到动作指令，右边保留过渡控制。留意换手瞬间是否突然回弹。','SLOW TRANSITION','upper',left='cut',
                   slow=True,start_s=show(b-25),end_s=show(b+119),snapshot_s=show(b+14)))
    sets.append(take(push,'外力打断动作后继续行走','两边的受推时刻、方向和冲量相同。观察手臂动作与重心恢复能否同时完成。','CONTACT RECOVERY',snapshot_s=show(specs[push]['pulses'][0][0]+10)))
    failures=[x for x in rows if x['suite']=='action' and x['method']=='actor18' and not x['precise'] and lookup[(x['seed'],'p17e')]['precise']]
    failures.sort(key=lambda x:(x['alive'],x['seed']))
    if failures:
        x=failures[0];seed=x['seed']
        why={'pause':'中停时没有完全站稳','fall':'在本次动作组合中跌倒','moving':'结束时仍未站稳','position':'最终位置误差超过 5 cm','heading':'最终朝向误差超过 0.15 rad'}.get(x['reason'],'没有完整完成停车')
        sets.append(take(seed,'失败样例，精停仍有代价','同一段路线，P1.7E 通过精停测试。P1.8 '+why+'。回放保留原始结果。','WHERE IT FAILS',snapshot_s=show(max(60,x['n']-18))))
    gallery=list(sets)
    gallery.append(take(rapid,'快速换手，全程回放','连续动作有时会在上一段结束前收到新指令。比较脚步是否保持、双臂是否突然弹回。','RAPID CHANGES','front',snapshot_s=cue(rapid,2)))
    gallery.append(take(o,'同一套动捕，优化前后','左边已有动捕和过渡控制，尚未做全身参数优化。两边都按同一张时间表执行。','BEFORE TRAINING','oblique',left='initial',snapshot_s=cue(o,1)))
    gallery.append(take(rr,'上半身特写','全程同速，观察右侧的腰部、肩膀和手肘在动作交界处如何衔接。','TORSO DETAIL','upper',snapshot_s=cue(rr,1)))
    folder=EVAL/'traces';folder.mkdir(exist_ok=True)
    jobs={}
    for scene in gallery:
        seed=scene['seed']
        for t in scene['tracks']:
            m=Path(t['path']).stem.split('_')[-1]
            jobs[(seed,m)]=(seed,m,specs[seed],lookup[seed,m]['states'])
    with ProcessPoolExecutor(6) as pool:results=list(pool.map(log_take,jobs.values()))
    save(EVAL/'reproduction.json',results)
    save(EVAL/'movie.json',dict(cases=sets));save(EVAL/'gallery.json',dict(cases=gallery))
    for t in gallery:print(t['seed'],t['title'],[x['result'] for x in t['tracks']])
if __name__=='__main__':main()
