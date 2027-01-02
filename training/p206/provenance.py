from train206 import *
import platform
def check():
    audits=[]
    for seed in [61601,61602,61603]:
        history=read(R6/f'es{seed}.json')
        step=5;old=np.load(R6/f'es{seed}_4.npz');after=np.load(R6/f'es{seed}.npz')
        eps=np.random.default_rng(seed*100+step).normal(size=(5,16,10))
        values=np.array([r['value'] for r in history[-1]['trials']]).reshape(-1,2)
        out=update(old['w'],old['m'],old['v'],step,eps,values,float(after['sigma']))
        for k,p in zip(['w','m','v','grad'],out):np.testing.assert_array_equal(p,after[k])
        audits.append(dict(seed=seed,episodes=sum(len(a['trials']) for a in history),updates=len(history),ticks=sum(a['ticks'] for a in history),time=sum(a['seconds'] for a in history),resume_4_to_5=True))
    def h(paths):return {str(p.relative_to(T)):sha(p) for p in paths}
    put(R6/'provenance.json',dict(platform=platform.platform(),python=sys.version,numpy=np.__version__,mujoco=mj.__version__,device='CPU, no CUDA training or GPU memory profiling',train=audits,
      contact_stride_train=10,physics_dt=.002,control_dt=.02,gravity=9.81,
      code=h([D6/i for i in ['base206.py','control206.py','train206.py','choose206.py','evaluate206.py','endurance.py','sweep206.py','stop/early.py']]+[T/'p204/teacher204.py',T/'p115/run/teacher.npz',R6/'frozen.npz',R6/'protocol.json',R6/'choice.json'])))
    print(audits)
if __name__=='__main__':check()
