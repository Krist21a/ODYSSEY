"""Supplementary, post-freeze experiments. Keep held-out results separate."""
from base206 import *
def summarize():
    extra=read(R6/'heading_factor.json');assert len(extra)==60
    groups=[extra[20:40],extra[40:],read(R6/'pace426.json'),read(R6/'pace405.json'),extra[:20],read(R6/'reserve_test.json')]
    lines=['# 20 米巡航与摆腿探索','','在首轮长道失败后，用 4 个开发初态在 12 m 试了 8 组参数。选择 0.38 m/s、步时参数 0.46 s、局部航向反馈，再用 20 个新初态 2168200 至 2168219 测试，左右起步各半。其余速度和关闭局部反馈是同批初态的追加诊断。步时参数用于分配步数，不等同于实测步时。各档保留相同 6 cm 对位和末态稳站判据。','','|请求 m/s|局部航向|实速 m/s|脚距 cm|步/分|对位 /20|对位稳站 /20|跌倒 /20|','|---:|---|---:|---:|---:|---:|---:|---:|']
    for a in groups:
        assert [r['seed'] for r in a]==list(range(2168200,2168220))
        mid=lambda k:np.median([r[k] for r in a])
        count=lambda k:sum(r[k] for r in a)
        lines.append(f"|{a[0]['request']:.3f}|{['关闭','开启'][a[0]['q']]}|{mid('cruise'):.3f}|{mid('step_cm'):.2f}|{mid('cadence'):.1f}|{count('arrival')}|{count('success')}|{count('fall')}|")
    print(*lines[6:],sep='\n')
    lines+=['','0.38 档的局部反馈组 20/20 通过，Wilson 95% 区间为 83.9% 至 100%。20 例最大前移都越过 19.95 m，按 2 ms 重积分的足底接触点滑移中位数为 42.80 mm/m。停车时位置误差用于判定对位，末态另看稳定性，因此最终骨盆位置可能略退至 19.95 m 之前。对照速度改变时，步时规划也改变，不能将改善全归于航向。只在无柜平地验证。','','[原速长道](film/Reserve.mp4) · [20 条轨迹重积分](run/reserve_verify.json) · [更多速度](pace206.py) · [航向消融](factor_long.py)','','## 末摆前送','','冻结后另试了髋踝协同前送。开发组 10 种设置，每种 4 个初态，前送增益 0.054 和 0.078 rad 时频繁失衡。选取 0.018 rad 与相位目标 −0.32 半周期，在 16 个新初态上对照原策略。2 ms 重积分复核每条轨迹。下表中触地脚距按控制器日志的巡航落地事件计算，横摆按停车前 0.10 s 至后 1.05 s 的质心横向极差计算。','','|指标|冻结版|前送版|平均配对差与 95% 自举区间|','|---|---:|---:|---:|']
    A=read(R6/'sweeptest.json');V=read(R6/'excursion_verify.json')
    for r in A:r['slip']=next(t['slip_mm_m'] for t in V if t['file']==f"{r['seed']}_{r['advance']}.npz")
    for k,name in [('success','复电稳站比例'),('cruise','实速 m/s'),('step_cm','脚距 cm'),('cadence','步/分'),('brake_sway','停车横摆 cm'),('slip','滑移 mm/m')]:
        a,b=np.array([r[k] for r in A],float).reshape(2,-1)
        d=b-a;low,high=np.percentile(np.random.default_rng(2206).choice(d,(10000,16)).mean(1),[2.5,97.5])
        f=np.mean if k=='success' else np.median
        lines.append(f'|{name}|{f(a):.3f}|{f(b):.3f}|{d.mean():+.3f} [{low:+.3f}, {high:+.3f}]|')
    lines+=['','冻结版完成 14/16，前送版完成 15/16。样本少，多个指标同时探索，保留为候选。两列除成功比例外均为中位数，末列按初态配对取均值差。此处只报告探索，不用于替换主测试。','','[摆腿开发与测试](sweep206.py) · [逐例结果](run/sweeptest.json) · [重积分](run/excursion_verify.json)']
    (D6/'EXTRA.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':summarize()
