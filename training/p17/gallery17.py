"""Illustrative paired cases, including failures. Aggregate scores are reported separately."""
from scores import *
LABELS={'old':'P1.6 步态','prior':'未训练的反馈','joint':'第一轮行走反馈','mixed':'P1.7 抗扰步态','low':'低重力专项',
        'rough':'通行初版','lift':'抬脚修正版','curb':'快速跨步','tread':'宽步控制','ledge':'上阶专项'}
REASONS={'fall':'跌倒','pose':'偏离目标','contact':'接触违规','missed_window':'未恢复跟踪','short':'未跨过','not_stopped':'未停稳','pass':'通过'}
CASES=[
 ('one',782036,'单脚支撑时受推','直行中受到 10.9 N·s 冲量。右侧策略在推力结束后 0.98 秒确认恢复跟踪，停车位置误差 8.5 厘米。',['old','joint','mixed']),
 ('chain',783033,'连续两次受推，继续左转','第一次斜推后 0.76 秒确认恢复，第二次后 0.40 秒确认恢复。两次之间没有重置机器人。',['old','joint','mixed']),
 ('riser',788303,'登上 3.2 厘米台阶','左侧停在台阶前。右侧双脚越过边缘并停稳，但多走了约 78 厘米。此项只考察通行。',['old','curb','ledge']),
 ('lane',788404,'碎片与窄通道','通道净宽 64.6 厘米。检查是否碰墙、踝部是否磕到碎片，以及双脚能否完全离开通道。',['mixed','lift','tread']),
 ('lowpush',785041,'低重力下的左转与受推','重力为 4 m/s²。直接迁移的策略失稳，右侧专项策略在推力结束后 0.52 秒确认恢复跟踪。',['mixed','old','low']),
 ('brake',784009,'失败复盘  /  停车时受推','发出停车指令后 0.06 秒受到约 7 N·s 冲量。旧策略能停稳，新策略跌倒。',['old','joint','mixed']),
 ('route',788600,'组合通道  /  一次完整通过','低门槛、断缝、台阶和两侧墙体同时存在。快速跨步只通过 2/8，此例展示其中一次。',['old','ledge','curb']),
 ('gap',788202,'跨过 6.5 厘米断缝','深度 14 厘米。检查触地位置和越过缝隙后能否停稳，不能触碰缝底。',['old','mixed','tread']),
 ('high',788500,'失败复盘  /  5 厘米台阶','即使走到了台阶上，发生非足底碰撞也不能通过。右侧策略此项 0/8。',['old','curb','ledge']),
 ('sill',788000,'低门槛  /  1.6 厘米','对照普通抗扰步态。尺寸与碰撞记录来自同一个仿真模型。',['old','lift','mixed']),
 ('shards',788100,'错列碎片  /  左右脚交替','三个障碍分别高 1.3、2.1、1.1 厘米。切换俯视检查左右落点。',['old','mixed','lift']),
 ('one',782041,'转弯中斜向受推','保持左转命令，观察航向变化和恢复原路径的过程。',['old','prior','mixed']),
 ('one',782029,'未跌倒仍失败','存活不等于任务通过。本例末端位置或航向超过容许偏差。',['old','joint','mixed']),
 ('chain',783015,'两次受推  /  右转','第一轮策略未能在规定窗口内恢复跟踪，最终抗扰步态完成任务。',['old','joint','mixed']),
 ('lowpush',785013,'低重力失败复盘','专项策略仍然存在跌倒样例。硬件或旋转环境的表现没有在本轮验证。',['old','mixed','low']),
 ('clean',781001,'无外力对照  /  左转和制动','无外力条件与有扰动试验使用同样的终点误差和站稳要求。',['old','prior','mixed'])]
def caption(r):
    if r['reason']=='fall':return '跌倒   %.2f s'%r['duration']
    if r['terrain']!='flat':return REASONS[r['reason']]+'   x %.2f m'%r['x']
    return REASONS[r['reason']]+'   误差 %.1f cm'%(100*r['miss_m'])
def build():
    raw=json.loads((OUT/'episodes.json').read_text(encoding='utf8'))
    idx={(r['group'],r['seed'],r['policy']):r for r in raw}
    cases=[]
    for no,(group,seed,title,note,keys) in enumerate(CASES):
        tracks=[]
        for key in keys:
            r=idx[group,seed,key]
            tracks.append(dict(label=LABELS[key],row=r,result=caption(r),path=r['path']))
        cases.append(dict(tracks=tracks,title=title,note=note,seed=seed,group=group,video=no<6))
    (OUT/'gallery.json').write_text(json.dumps({'cases':cases},indent=1,ensure_ascii=False),encoding='utf8')
    return cases
if __name__=='__main__':print(len(build()),'cases')
