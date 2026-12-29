"""Small, checkpointable PPO for the ASTERIA Unitree G1.
Torch lives only in the learner. Importing load_policy only needs NumPy.
"""
import argparse,hashlib,json,math,os,platform,struct,subprocess,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
DEFAULT_SIM=HERE.parents[1]/'26_ECHO'/'.sim'/'Scripts'/'python.exe'
def transform():
    # Observable physical scales, never estimated on evaluation episodes.
    center=np.zeros(93,np.float32);center[63]=-1.
    scale=np.repeat(np.float32([.026,1.16,.642,.079,.153]),[29,29,3,3,29])
    # Eight coordinated postural degrees of freedom. The Gaussian is sampled
    # in this nonredundant space, prior to tanh and expansion to 29 controls.
    W=np.zeros((8,29),np.float32)
    for base in (0,6):
        W[0,base+4]=1.
        W[1,base+5]=1.
        W[2,base]=.87
        W[3,base+1]=.91
        W[4,base+3]=.77
        W[7,base+2]=.46 if base==0 else -.46
    W[5,14]=1.
    W[6,13]=1.
    return center,scale,W

def load_policy(path):
    with np.load(Path(path).with_suffix('.npz'),allow_pickle=False) as archive:
        q={k:archive[k] for k in archive.files}
    def act(obs):
        x=np.clip((np.asarray(obs,np.float32)-q['center'])/q['scale'],-7.,7.)
        for j in range(3):
            x=np.tanh(x @ q[f'w{j}'].T+q[f'b{j}'])
        return x @ q['basis']
    return act

class Bridge:
    def __init__(self,interpreter,cfg):
        self.n=cfg['lanes']
        self.p=subprocess.Popen([str(interpreter),'-B','-u',str(HERE/'rollout_worker.py'),
                   *[str(cfg[k]) for k in ('lanes','workers','horizon','seed')]],
                   cwd=str(HERE),stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        self.obs=self.getobs()
    def request(self,x):
        self.p.stdin.write(x);self.p.stdin.flush()
    def receive(self):
        header=self.p.stdout.read(4)
        if not header:raise RuntimeError('Simulator ended before sending its response')
        n,=struct.unpack('<I',header);payload=self.p.stdout.read(n)
        if len(payload)!=n:raise IOError('Incomplete worker reply')
        return payload
    def getobs(self):return np.frombuffer(self.receive(),'<f4').copy().reshape(self.n,93)
    def step(self,a):
        assert a.shape==(self.n,29)
        self.request(b'A'+a.astype('<f4',copy=False).tobytes())
        block=np.frombuffer(self.receive(),'<f4').copy().reshape(self.n,192)
        self.obs=block[:,:93].copy()
        return block[:,93:186],block[:,186:]
    def state(self):
        self.request(b'S')
        return self.receive()
    def restore(self,data):
        self.request(b'R'+struct.pack('<I',len(data))+data)
        self.obs=self.getobs()
    def close(self):
        if self.p.poll() is None:
            self.request(b'Q');self.p.stdin.close();self.p.wait(timeout=30)
        if self.p.returncode:raise RuntimeError('Simulator returned '+str(self.p.returncode))

def provenance():
    files=[HERE/f for f in ['g1_env.py','rollout_worker.py','ppo.py']]
    files += [HERE.parent/'ASTERIA'/'assets'/f for f in ['unitree_g1/g1.xml','sources.json']]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

def train(args):
    import torch
    from torch import nn
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    path=Path(args.run).resolve()
    path.mkdir(exist_ok=True,parents=True)
    cpath=path/'latest.pt'
    history=path/'progress.jsonl'
    if args.resume:
        saved=torch.load(cpath,map_location='cpu',weights_only=True)
        cfg=saved['config']
        if saved['sha256']!=provenance():raise ValueError('Code or G1 asset changed; use a new run')
    else:
        if any(path.iterdir()):raise FileExistsError('Specify a new run, or --resume')
        saved=None
        cfg=dict(lanes=args.lanes,workers=args.workers,seed=args.seed,horizon=200,
                 length=args.length,epochs=4,lr=.00048,mini=256,gamma=.985,gae=.951,clip=.16,
                 obs_dim=93,latent_dim=8,act_dim=29,gravity=9.81,device='cpu',control_dt=.02,
                 scale_reward=.1,init_std=.142,implementation='PPO-Clip',threads=1)
        assert 0<=cfg['seed']<800000 and cfg['lanes']>0 and cfg['length']>0 and cfg['workers']>0
        capabilities=dict(learner_python=sys.version,torch=str(torch.__version__),numpy=np.__version__,
               cuda=torch.cuda.is_available(),device_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               simulation_python=str(args.sim),code=provenance(),cmd=sys.argv)
        (path/'config.json').write_text(json.dumps({**cfg,**capabilities},indent=2),encoding='utf-8')
    torch.manual_seed(cfg['seed'])
    center,scale,basis=map(torch.from_numpy,transform())
    def normalize(x):return ((x-center)/scale).clamp(-7.,7.)
    def net(out,gain):
        model=nn.Sequential(nn.Linear(93,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,out))
        for j in [0,2,4]:
            nn.init.orthogonal_(model[j].weight,math.sqrt(2.) if j<4 else gain)
            nn.init.zeros_(model[j].bias)
        return model
    actor=net(8,.062);critic=net(1,1.)
    logstd=nn.Parameter(torch.full((8,),math.log(cfg['init_std'])))
    actor_params=[*actor.parameters(),logstd];critic_params=list(critic.parameters())
    optimizer=torch.optim.Adam([{'params':actor_params,'lr':cfg['lr']},
                                 {'params':critic_params,'lr':.0016}],eps=1e-5)
    def lp(sample,mu):
        return (-.5*((sample-mu)/logstd.exp())**2-logstd-.5*math.log(2*math.pi)).sum(-1)
    def theta():
        return torch.cat([p.detach().flatten() for p in actor.parameters()])
    T,N=cfg['length'],cfg['lanes']
    baseline=theta().clone();start=0;steps=0;gradient_steps=0
    env=Bridge(args.sim,cfg)
    print('MuJoCo running. Batch',T,'x',N,'workers',cfg['workers'],'training CPU',flush=True)
    def export(label,iteration):
        ck=dict(config=cfg,sha256=provenance(),seed=cfg['seed'],iteration=iteration,env_steps=steps,
            optimizer_steps=gradient_steps,actor=actor.state_dict(),critic=critic.state_dict(),
            logstd=logstd.detach(),optimizer=optimizer.state_dict(),
            center=center,scale=scale,basis=basis,rng=torch.get_rng_state(),obs=torch.from_numpy(env.obs),
            environments=env.state(),initial_actor=baseline)
        # Atomic replace keeps the last full checkpoint if power is lost during a save.
        tmp=path/(label+'.pending');torch.save(ck,tmp)
        data=dict(center=center.numpy(),scale=scale.numpy(),basis=basis.numpy())
        for j in range(3):
            for name,p in [('w',actor[2*j].weight),('b',actor[2*j].bias)]:data[name+str(j)]=p.detach().numpy()
        tmp_n=path/(label+'.pending.npz')
        np.savez(tmp_n,**data)
        os.replace(tmp_n,path/(label+'.npz'));os.replace(tmp,path/(label+'.pt'))
        # Check the simulation-side NumPy actor against this exact Torch snapshot.
        x=torch.from_numpy(env.obs)
        with torch.no_grad():a=torch.tanh(actor(normalize(x)))@basis
        diff=np.max(np.abs(a.numpy()-load_policy(path/(label+'.pt'))(env.obs)))
        if diff>1.e-5:raise RuntimeError('Export drift '+str(diff))
        return float(diff)
    try:
        if saved:
            actor.load_state_dict(saved['actor']);critic.load_state_dict(saved['critic'])
            with torch.no_grad():logstd.copy_(saved['logstd'])
            optimizer.load_state_dict(saved['optimizer'])
            center,scale,basis=saved['center'],saved['scale'],saved['basis']
            torch.set_rng_state(saved['rng'])
            start,steps,gradient_steps=saved['iteration'],saved['env_steps'],saved['optimizer_steps']
            baseline=saved['initial_actor'];env.restore(saved['environments'])
            assert np.array_equal(env.obs,saved['obs'].numpy())
            print('Restored observation, optimizer and simulator states',steps,gradient_steps,flush=True)
            with (path/'resume.jsonl').open('a') as f:
                f.write(json.dumps(dict(start=start,steps=steps,optimizer_steps=gradient_steps,obs_exact=True,cmd=sys.argv))+'\n')
        else:export('initial',0)
        for it in range(start+1,start+args.updates+1):
            starttime=time.perf_counter()
            x=torch.empty((T,N,93));end=torch.empty_like(x)
            samples=torch.empty((T,N,8));oldlp=torch.empty((T,N));stats=torch.empty((T,N,6))
            with torch.no_grad():
                for j in range(T):
                    x[j]=normalize(torch.from_numpy(env.obs))
                    mu=actor(x[j])
                    samples[j]=mu+logstd.exp()*torch.randn_like(mu)
                    oldlp[j]=lp(samples[j],mu)
                    a=torch.tanh(samples[j])@basis
                    post,meta=env.step(a.numpy())
                    end[j]=normalize(torch.from_numpy(post));stats[j]=torch.from_numpy(meta)
                steps+=T*N
                rew,fall,timeout,tilt,slip,pushed=stats.unbind(-1)
                values=critic(x).squeeze(-1)
                # Bootstrap timeouts from the final observation, never the reset state.
                residual=rew*cfg['scale_reward']+cfg['gamma']*(1-fall)*critic(end).squeeze(-1)-values
                advantages=torch.empty_like(values);carry=0.
                for j in reversed(range(T)):
                    carry=residual[j]+cfg['gamma']*cfg['gae']*(1-fall[j]-timeout[j])*carry
                    advantages[j]=carry
                target=(advantages+values).reshape(-1)
                adv=advantages.reshape(-1)
                adv=(adv-adv.mean())/adv.std(unbiased=False).clamp_min(1.e-7)
            x=x.flatten(0,1);samples=samples.flatten(0,1);oldlp=oldlp.flatten()
            losses=[];deltas=[];before=theta().clone()
            for epoch in range(cfg['epochs']):
                kls=[]
                for idx in torch.randperm(N*T).split(cfg['mini']):
                    logratio=lp(samples[idx],actor(x[idx]))-oldlp[idx]
                    ratio=logratio.exp()
                    pg=-torch.minimum(ratio*adv[idx],ratio.clamp(1-cfg['clip'],1+cfg['clip'])*adv[idx]).mean()
                    vf=(critic(x[idx]).squeeze(-1)-target[idx]).square().mean()
                    loss=pg+.5*vf
                    if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
                    optimizer.zero_grad(set_to_none=True);loss.backward()
                    nn.utils.clip_grad_norm_(actor_params,.65,error_if_nonfinite=True)
                    nn.utils.clip_grad_norm_(critic_params,1.0,error_if_nonfinite=True)
                    optimizer.step();gradient_steps+=1
                    with torch.no_grad():
                        logstd.clamp_(-2.95,-1.48)
                        kl=(ratio-1.-logratio).mean().item()
                        kls.append(kl);losses.append([pg.item(),vf.item(),kl])
                if np.mean(kls)>.024:break
            change=torch.linalg.vector_norm(theta()-before).item()
            assert change>0 and torch.isfinite(theta()).all()
            error=export('latest',it)
            sec=time.perf_counter()-starttime
            mean_pg,mean_vf,mean_kl=np.mean(losses,axis=0)
            line=dict(iteration=it,env_steps=steps,optimizer_steps=gradient_steps,minibatches=len(losses),seconds=sec,
                throughput=T*N/sec,mean_step_reward=rew.mean().item(),falls=int(fall.sum()),timeouts=int(timeout.sum()),
                mean_tilt_rad=tilt.mean().item(),step_slip_m=slip.mean().item(),push_steps=int(pushed.sum()),
                policy_loss=mean_pg,value_loss=mean_vf,kl=mean_kl,std=logstd.exp().mean().item(),
                actor_l2_change=change,actor_l2_from_init=torch.linalg.vector_norm(theta()-baseline).item(),numpy_error=error)
            with history.open('a',encoding='utf8') as f:f.write(json.dumps(line,allow_nan=False)+'\n')
            print('batch %02d | env %d | grad %d | %.0f/s | reward %.4f | fall %d / end %d | KL %.5f | change %.4f'%
                 (it,steps,gradient_steps,T*N/sec,rew.mean(),fall.sum(),(fall+timeout).sum(),mean_kl,change),flush=True)
    finally:env.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',default='runs/trial')
    parser.add_argument('--sim',type=Path,default=DEFAULT_SIM)
    parser.add_argument('--updates',type=int,default=23,help='Number of additional rollout batches')
    parser.add_argument('--lanes',type=int,default=16)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--length',type=int,default=128)
    parser.add_argument('--seed',type=int,default=272087)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.updates<1:parser.error('updates must be positive')
    train(args)
