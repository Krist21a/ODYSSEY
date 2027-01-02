"""Create shots from predeclared, hash-verified rollouts and their no-push twins."""
from core111 import *
from release111 import episode
from eval111 import seal
def record(job):
    s,k,h,control=job;name=str(s['seed'])+'_'+k+('_control' if control else '')+'.npz'
    path=DEST/'traces'/name
    r=episode(k,no_push(s) if control else s,path)
    assert fingerprint(r)==h,(s['seed'],k,h,fingerprint(r))
    with np.load(path,allow_pickle=False) as z:
        assert str(z['policy'])==k and np.isfinite(z['load']).all() and np.array_equal(z['qpos'],r.q)
    return dict(seed=s['seed'],family=k,path=name,twin=control,hash=h,sha256=digest(path),steps=r.n)
def make():
    seal()
    original=load(DEST/'episodes.json')
    entries={(r['seed'],r['family']):r for r in original}
    data={s['seed']:s for g,c,s in load(DEST/'specs.json')}
    speed=load(R/'speed.json')['overview']
    timing=[0.,speed['teacher']['decision']['p50'],speed['student']['decision']['p50']]
    cases=[]
    def show(seed,title,note,view='oblique',**kw):
        assert seed in data
        cases.append(dict(seed=seed,title=title,note=note,view=view,**kw))
    show(6852702,'自然步态保留到什么程度','真人按独立时间与速度行走。右侧三台 G1 的速度指令均为 0.265 m/s，三版无外力时轨迹相同。',
        'side',human='08_04',start_s=1.08,end_s=5.08,snapshot_s=2.78)
    show(6812251,'真人踉跄行走与三版 G1 受推','真人记录与机器人独立计时，外力仅施加给右侧三台 G1。观察双臂展开、倾身和换脚的顺序。',
        human='104_13',start_s=0.,end_s=4.56,snapshot_s=1.24)
    show(6812253,'右手前探，左脚接住侧推','转向中受到 8.44 N·s 侧向冲量。P1.11 保持右手前探，回稳后继续示意并完成精停。',
        snapshot_s=2.84)
    show(6812253,'近看肩、肘和腰如何协同','同一回合半速播放。观察双肩外展和前臂运动，留意右手怎样重新接续前探目标。肩角取左右关节外展角的平均值。',
        'upper',start_s=1.94,end_s=4.88,snapshot_s=2.64,slow=True,counter='arm',shoulder=True)
    show(6812253,'调脚证据来自同策略无推对照','P1.11 受推开始后 0.26 秒左脚落地，其落点比无推时沿外力方向移出 7.20 cm。撤力后 1.04 秒确认恢复。',
        'feet',start_s=2.,end_s=3.96,snapshot_s=2.68,slow=True,counter='step',yaw_offset=39.)
    show(5812209,'同样的强侧推，决策花了多久','数据为单进程基准中选动作当帧的完整控制调用耗时中位数。影片按仿真时间播放，离线试算时物理时钟会等待。',
        timings=timing,snapshot_s=2.54)
    show(6812215,'三版都能接住，比较收臂与换手','左手前探时向后受推，随后改变方向并换右臂示意。观察 P1.11 肩部响应的幅度以及动作衔接。','front',
        snapshot_s=2.78,shoulder=True)
    z=data[6844708];t=z['pulses'][0][0]*DT
    show(6844708,'减速遇到外力，停步后继续手势','重点看刹车期间脚底接触与手臂的变化。P1.11 这一回合达到精停判据。','oblique',
        start_s=t-1.4,snapshot_s=t+.34,slow=True,counter='step')
    show(6863002,'走、转、停、再起步，七段手势','三版无推轨迹一致。指令发生多次切换，途中停下后重新起步，三个回合都只初始化一次。',snapshot_s=5.8)
    show(6812227,'失败复盘，落脚后再次失衡','8.20 N·s 斜向推力下，P1.11 改了右脚落点，仍然跌倒。P1.9 和 P1.10 均完成精停。',snapshot_s=3.16)
    show(2884501,'旧场景回归，倾身收手仍有风险','此前的 2884501。P1.10 走完但停车偏离目标。P1.11 与 P1.9 都跌倒。','oblique',start_s=2.15,snapshot_s=4.64)
    save(P/'film/shots.json',dict(cases=cases))
    labels=list(dict.fromkeys(c['seed'] for c in cases))
    jobs=[(data[seed],k,entries[seed,k]['hash'],False) for seed in labels for k in NAMES]
    jobs.extend((data[seed],'p111',entries[seed,'p111']['twin_hash'],True) for seed in labels if data[seed]['pulses'])
    (DEST/'traces').mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(5) as pool:proof=list(pool.map(record,jobs))
    save(DEST/'reproduction.json',proof)
    print('Verified',len(proof),'traces',len(labels),'scenarios')
    for i in labels:print(i,[entries[i,k]['reason'] for k in NAMES])
if __name__=='__main__':make()
