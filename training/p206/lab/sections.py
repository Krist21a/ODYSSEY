"""Supplementary conditions. Aggregate by predeclared distance, speed, and controller."""
from check206 import *
labels={'P205':'P2.0.5','P206':'P2.0.6','plan':'规划','imit':'动捕'}

def med(rows,k):
    a=[r[k] for r in rows if r[k] is not None]
    return f"{np.median(a):.3f}" if a else '—'

def basic(rows):
    return [len(rows),sum(r['reaches_5cm'] for r in rows),sum(r['arrival'] for r in rows),sum(r['success'] for r in rows),sum(r['fall'] for r in rows)]


def test_table(name):
    data=read(O/name/'checked.json')
    key=lambda r:(r['dist'],r['request'],r['tag'])
    tab=['|距离 m|请求 m/s|控制器|回合|跨线|对位|稳站完成|跌倒|巡航 m/s|脚距 cm|步/分|','|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for d,v,k in sorted(set(map(key,data))):
        rows=[r for r in data if key(r)==(d,v,k)]
        tab.append('|'+'|'.join(map(str,[f'{d:g}',v,labels[k],*basic(rows),med(rows,'cruise'),med(rows,'gap_cm'),med(rows,'cadence')]))+'|')
    return tab

def report():
    long=[r for r in read(O/'long/checked.json') if r['tag']=='P206']
    assert len(long)==100
    n,hit,arr,ok,fall=basic(long)
    lo,hi=wilson(ok,n)
    rows=read(O/'factor/checked.json')
    assert len(rows)==32
    text=['# P2.0.6 · 平地行走与操作因素','',
        f"在 20 m 空场的 100 个新场景中，{hit} 例跨过 19.95 m 线，{arr} 例达到对位要求，{ok} 例完成对位并稳站，{fall} 例跌倒。成功率 Wilson 95% 区间为 {lo:.1%} 至 {hi:.1%}。跨线仅指骨盆沿行进轴相对起点的最大前移达到距离减 5 cm，跌倒过程也可能跨线。",'',
        '空场移除了近处柜体接触，完成条件为对位且末态稳定。对位同时检查 6 cm 水平误差、0.18 rad 偏航、0.15 rad 倾斜和 0.10 m/s 水平速度门槛。末态要求最后一秒保持低速、低倾斜和双足接触。未操作配电柜。','',
        '## 长道','','P2.0.5 只有前四个配对场景。P2.0.6 使用全部 100 例，样本规模不同。','',*test_table('long'),'',
        '[长道逐例](long/checked.csv) · [长道重积分](long/integration.json)','',
        '## 变速与短距离','','同一请求速度下比较。快速组仅评估完整策略，每个组合只有 4 例。','',*test_table('flat'),'',
        '[空场逐例](flat/checked.csv) · [空场重积分](flat/integration.json)','',
        '速度、脚距和步频为回合中位数。空场使用 20 ms 记录中的足底球接触标志，要求落地前至少 80 ms 无接触。优先使用第 1 秒到停车指令前 0.75 秒，未发出停车指令的轨迹按终止前 0.75 秒截断。这些运动学事件与完整工作任务中按 2 ms 受力阈值计算的触地定义不同。','',
        '## 起步镜像、柜位与提前抬臂','','四个开发以外的种子各组合八次。镜像作用于运动控制输入及输出，提前抬臂开关只改变准备动作，接触操作保持启用。柜位符号沿任务横向坐标。每格 4 例，无法支持大样本效果判断。','',
        '|镜像|横向目标 cm|提前抬臂|到位|复电|撤手稳站完成|跌倒|','|---|---:|---|---:|---:|---:|---:|']
    for right in [False,True]:
        for side in [-.032,.032]:
            for arm in [False,True]:
                seq=[r for r in rows if (r['right'],r['side'],r['arm'])==(right,side,arm)]
                assert len(seq)==4
                text.append('|'+ '|'.join(map(str,['开' if right else '关',f'{side*100:+.1f}','开' if arm else '关',*[sum(r[k] for r in seq) for k in ['arrival','power','success','fall']]]))+'|')
    text+=['','[逐例结果](factor/checked.csv) · [因素重积分](factor/integration.json)','',
        '## 复核范围','']
    all_stats={}
    for g in ['work','flat','long','factor']:
        meta=read(O/g/'verification.json')
        if g!='work':
            integ=read(O/g/'integration.json')
            assert integ['verified']==meta['episodes']
            count=integ['physics_steps']
        else:count=meta['steps']
        text.append(f"- {g} 的 {meta['episodes']} 条轨迹共 {count:,} 个物理步。冻结网络与逐帧激活的最大绝对误差为 {meta['nn_max_abs']:.2e}。")
        all_stats[g]=dict(n=meta['episodes'],steps=count,ledger=meta['ledger'],max_nn_error=meta['nn_max_abs'])
    text+=['','全部轨迹由初始工况和执行器指令重新积分，每个控制帧的 qpos 和 qvel 逐值相同。work 的复核另逐个物理步计算接触、力和滑移。空场的设备通道是重复采样的占位记录，未用于评价设备接触。介入参数和控制记录来自仿真日志。']
    write(O/'verification.json',dict(groups=all_stats,n=sum(r['n'] for r in all_stats.values()),steps=sum(r['steps'] for r in all_stats.values())))
    (O/'sections.md').write_text('\n'.join(text)+'\n',encoding='utf8')
if __name__=='__main__':report()
