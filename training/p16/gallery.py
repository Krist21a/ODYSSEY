"""Curate representative paired trials. Numerical captions are taken from the CSV rows."""
from league import *
LABELS={'ppo15':'P1.5 · 站立 PPO','nostep':'P1.6 · 关闭迈步','adaptive':'P1.6 · 主动迈步',
        'capture':'手工双步控制','step':'学习单步策略','prior':'训练前步态','stride':'训练后 · 基础步态',
        'manual':'手工步态','turn':'训练后 · 含转向修正','fixed':'固定站姿'}
PLAN=[
 (956006,'正后方 14 N·s   /   两步稳住重心','推力持续 0.10 秒。留意左脚后撤和右脚跟进，左脚最低点最大净离地 4.8 厘米。',['ppo15','nostep','adaptive']),
 (958010,'直行与停车   /   目标 0.22 m/s','第 0.50 秒起步，4.90 秒发出停车指令。看训练前后的步态与最终停靠点。',['prior','manual','turn']),
 (958020,'原地左转   /   目标 88.2°','三列的角速度指令均为 +0.35 rad/s。俯视可以看清转身时的漂移。',['stride','manual','turn']),
 (958050,'向右走弧线   /   转向中保持前进','同时跟踪 0.18 m/s 和 −0.35 rad/s。观察基础步态向弯道外侧的偏移。',['stride','manual','turn']),
 (954002,'失败复盘   /   斜后方受推','新双步策略迈出了脚，仍在 2.84 秒跌倒。同一次推力下，手工控制和另一套学习策略成功恢复。',['capture','step','adaptive']),
 (958040,'向左走弧线   /   左右对称性','前进 0.18 m/s，左转 +0.35 rad/s。以起步时的朝向为参考，比较三条路线。',['stride','manual','turn']),
 (958030,'原地右转   /   目标 −88.2°','对照左转，检查是否存在方向偏差。',['stride','manual','turn']),
 (958000,'慢走   /   目标 0.16 m/s','慢走 4.40 秒，随后停车。旧 PPO 只接收站立观测，无法执行速度指令。',['ppo15','manual','turn']),
 (900000,'重访旧样例   /   5.04 N·s','上一轮 PPO 在 2.46 秒跌倒。这次轻推仅靠姿态反馈也能恢复，双步控制器没有触发迈步。',['ppo15','nostep','adaptive']),
 (954005,'大角度偏航   /   存活的代价','双步策略站稳后朝向改变约 84°，本轮恢复判据并未要求回到原朝向。',['ppo15','step','adaptive']),
 (956004,'正后方 11 N·s   /   单步与跟步','对照学习单步、手工双步和经过训练的双步策略。',['step','capture','adaptive']),
 (900012,'历史强推   /   方向敏感性','一个旧样例中双步策略仍失效，另一个落脚方案可以站住。',['ppo15','step','adaptive'])]
def caption(r):
    if not r['survived']:return '跌倒  %.2f s'%r['seconds']
    if r['mode']=='push':
        return ('恢复  %.2f s'%r['recovery_s']) if r['success'] else '未恢复'
    return ('达标' if r['success'] else '未达标')+'   %.2f m   %+.1f°'%(r['distance'],math.degrees(r['turn']))

def build():
    rows=json.loads((OUT/'episodes.json').read_text())
    index={(r['seed'],r['policy']):r for r in rows}
    cases=[]
    for seed,title,note,pol in PLAN:
        tracks=[]
        for key in pol:
            r=index[seed,key]
            tracks.append(dict(label=LABELS[key],path=r['path'],result=caption(r),row=r))
        cases.append(dict(seed=seed,title=title,note=note,tracks=tracks))
    (OUT/'gallery.json').write_text(json.dumps(dict(cases=cases),ensure_ascii=False,indent=2),encoding='utf8')
    return cases

if __name__=='__main__':print(len(build()),'cases')
