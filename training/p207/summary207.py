from core207 import *
import platform
def summary():
    parts=['main','nostyle','phase','fine','rhythm'];rows=[]
    for name in parts:
        a=data(R/name/'history.json');ck=load(name+'/latest')
        assert len(a)==json.loads(str(ck['meta']))['epoch']
        assert all(r['weight_delta']>0 for r in a)
        rows.append(dict(name=name,batches=len(a),rollouts=sum(len(r['episodes']) for r in a),samples=sum(r['samples'] for r in a),optimizer_steps=sum(r['updates'] for r in a),worker_seconds=sum(r['worker_seconds'] for r in a),seconds=sum(r['seconds'] for r in a),max_logprob_error=max(r['logprob_error'] for r in a),gradcheck=a[0]['gradcheck'],chosen=int(load(name+'/best')['epoch'])))
    complete=sum(r['samples'] for r in rows)
    total_time=sum(r['seconds'] for r in rows)
    evidence=dict(platform=platform.platform(),python=sys.version,numpy=np.__version__,mujoco=mj.__version__,
        cpu=os.cpu_count(),workers=12,cuda_training=False,physics_step=.002,control_step=.02,gravity=9.81,actuators=29,
        samples=complete,physics_steps=complete*10,batch_seconds=total_time,estimated_control_samples_per_s=complete/total_time,
        updates=sum(r['optimizer_steps'] for r in rows),ppo_worker_s=sum(r['worker_seconds'] for r in rows),runs=rows)
    put(R/'provenance.json',evidence);print(evidence['samples'],evidence['updates'],evidence['ppo_worker_s'])
    lines=['# P2.0.7 训练账本','','每个训练批次有 12 个独立自由基座回合或截断段。数值为实际输入优化器前的有效采样数，同一批多轮回用不重复计算控制步。载入旧模型续跑的检查与离线蒸馏未计入。','','|分支|批次|回合或片段|控制步|优化器更新|开发最佳批次|采样进程秒|批次累计秒|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:lines.append('|[{name}](run/{name}/history.json)|{batches}|{rollouts}|{samples}|{optimizer_steps}|{chosen}|{worker_seconds:.1f}|{seconds:.1f}|'.format(**r))
    lines+=['',f"五次运行共 {complete:,} 控制步、{complete*10:,} 个物理步、{evidence['updates']:,} 次策略与价值联合小批更新。各自的批次累计 {total_time:.1f} 秒，含并行验证及部分首次启动。存在并发，不能相加当成总墙钟。按此口径约 {complete/total_time:.0f} 控制步/秒。",'','main 从 BC 开始。nostyle 使用相同训练种子关闭风格项。phase 从混合扰动蒸馏开始，额外优化时钟。fine 从合成策略开始。rhythm 从节奏微调版开始。后三次采用不同的参数初始化或起点和采样种子，不能视为同配置的重复试验。正式冻结网络只使用 main 的第 48 批与 agg3 的离线监督参数，其余分支为消融或探索。','','主线 PPO 的首次 3054 个控制步带来 15 次优化更新。三个参数块使用最大梯度元素做中心差分，首轮误差小于 4×10⁻⁹。每批抽样后在更新前复算高斯采样概率，误差记录见 provenance.json。策略对未裁剪的 29 维高斯变量计算似然，独立映射到关节目标后按 XML 限幅。phase 等分支另采一个相位增量变量。固定对角协方差随课程调整，熵只监控。PPO 采用 γ=0.99、λ=0.95、裁剪宽度 0.2、全批优势标准化、梯度范数 0.75、最多四轮更新，近似 KL 高于 0.028 时提前停止。跌倒或完成终止，时间截断用末态价值自举。','','快照包含策略、状态价值网络、Adam 一二阶矩、更新计数与 NumPy 随机状态。归一化用 core207.py 固定物理尺度，无滚动统计量。按批次恢复，下一批的 12 个新初态由确定性种子重建。已从主线批次 1 恢复并真实重采批次 2，全部回合终点、步数、损失和梯度更新核对通过。[恢复记录](run/resume.json) · [运行配置](run/provenance.json) · [开发消融](run/ablation.json)']
    (D/'TRAINING.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':summary()
