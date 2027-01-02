"""Selected illustrative cases. Counts always come from report.json, never from this subset."""
from local import *
REASON={'pass':'精停达标','position':'位置超差','heading':'朝向超差','fall':'跌倒','short':'未越过','contact':'接触违规',
        'moving':'未停稳','no_steps':'未迈步','pause':'中途未停稳'}
def build():
    data=load(EVAL/'episodes.json')
    rows={(r['seed'],r['model']):r for r in data}
    gallery=[]
    def add(i,event,title,note,view='oblique',movie=True,**extra):
        tracks=[]
        for k,label in [('old','P1.7   /   原步态'),('selected','P1.7E   /   自适应步态')]:
            r=rows[i,k]
            tracks.append(dict(label=label,path=r['path'],result=REASON[r['reason']],cadence=r['cadence'],
                        error_cm=r['error_cm'],**{'pass':bool(r['precise'])}))
        gallery.append(dict(seed=i,title=title,note=note,event=event,view=view,movie=movie,tracks=tracks,**extra))
    add(1790014,'STEADY WALK','相同速度，步幅怎么变了','两侧都以约 0.20 m/s 直行。看支撑腿能否伸展、手臂如何随对侧腿摆动，以及停下时的姿态。','side',snapshot_s=2.82)
    add(1790023,'FOOTFALL DETAIL','慢放看脚  /  支撑与摆动','两侧同步半速播放。对照脚跟离地、摆动腿前移和另一只脚接住身体的时刻。','side',
        slow=True,close=True,start_s=1.12,end_s=3.24,snapshot_s=2.18,hold_s=.36)
    add(1792022,'CHANGE OF PACE','加速入弯，再减速回正','速度指令依次为 0.16、0.35、0.18 m/s。转向同时由直行变成左转，再向右转。',snapshot_s=3.46)
    add(1791009,'RIGHT ARC','连续右转约 80°','对照转弯末尾的朝向和位置。P1.7 停车偏差 7.7 厘米，P1.7E 为 1.2 厘米。','oblique',snapshot_s=4.66)
    add(1793010,'STOP AND RESTART','中途停下，再反向转弯','先左转，停 1.60 秒后向右转。两段共用同一个控制器，步态和身体状态都没有重置。',snapshot_s=5.90)
    add(1795012,'PUSH AT BRAKING','停车前 0.10 秒受推','躯干受到 6.53 N·s 冲量。左侧跌倒，右侧停稳，骨盆距目标中心约 1.0 厘米。','side',snapshot_s=5.14)
    add(1796005,'LOW THRESHOLD','跨过 1.6 厘米门槛','控制器没有地形图。门槛通过后，右侧沿原方向前进并停在目标附近。','oblique',snapshot_s=2.78)
    add(1794025,'FAILURE  /  SIDE IMPULSE','失败复盘  /  侧后方冲击','8.41 N·s 斜向冲量使新版在 2.74 秒跌倒。旧版保持站立，最终也偏离了目标。','front',snapshot_s=2.66)
    add(1794001,'WALKING PUSH','行进中斜向受推','同一时刻受到 6.53 N·s 冲量。右侧停下时的位置误差约 0.9 厘米。','oblique',False)
    add(1793000,'RESTART','直行、停顿与转向','观察中途双脚接触地面的时长，以及再次抬脚时双臂的过渡。','front',False)
    add(1797005,'DEBRIS','穿越错列碎片','本项共 8 组，新版 4 组达标。注意脚下的碎片与落脚点。','oblique',False)
    add(1797001,'DEBRIS  /  SECOND TRIAL','错列碎片的另一个起点','相同障碍布局，改变初态、摩擦与速度。每次试验均使用同一套参数。','side',False)
    add(1795008,'YAW ERROR','停车位置合格，方向超差','新版距目标仅 1.9 厘米，但朝向偏差 14.2°，超过 8.6° 的限制。','oblique',False)
    add(1793012,'RESTART  /  YAW','重新起步后的朝向偏差','新版停车位置在圈内，最终朝向偏差约 9.6°，因此未通过。','oblique',False)
    add(1798002,'RISER  /  SHORT','3.2 厘米台阶  /  未能登上','新版保持站立，但双脚没有完全越过台阶边缘。上阶与精停同时达标的回合为 0/8。','side',False)
    add(1798000,'RISER  /  FALL','3.2 厘米台阶  /  跌倒','两种控制器都在上阶尝试中失稳。跌倒后冻结最后一帧。','oblique',False)
    save(EVAL/'gallery.json',dict(cases=gallery))
    save(EVAL/'movie.json',dict(cases=[s for s in gallery if s['movie']]))
    print('cases',len(gallery))
if __name__=='__main__':build()
