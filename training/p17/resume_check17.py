"""Test a resumed generation in two disposable copies of mixed. Never update the selected run."""
from lab import *
import tempfile, subprocess, shutil

def run():
    root=HERE.parents[1]
    with tempfile.TemporaryDirectory(dir=root,prefix='qa_resume_') as t:
        test=Path(t)
        folder=test/'training/p17'
        folder.mkdir(parents=True)
        for p in HERE.glob('*.py'):shutil.copy2(p,folder/p.name)
        for rel in ('training/g1_env.py','training/p16/cadence.py','training/p16/move.py',
                    'training/p16/run/turn/best.npy','training/p16/run/stride/best.npy','training/p17/run/joint/best.npy'):
            (test/rel).parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(root/rel,test/rel)
        shutil.copytree(root/'ASTERIA/assets/unitree_g1',test/'ASTERIA/assets/unitree_g1')
        states=[]
        for i in range(2):
            copy=folder/'run/mixed'
            shutil.copytree(RUN/'mixed',copy,dirs_exist_ok=True)
            subprocess.run([sys.executable,'-B',str(folder/'train.py'),'--stage','mixed','--resume',
                            '--generations','1','--workers','5'],check=True,cwd=folder.parent,stdout=subprocess.DEVNULL)
            with np.load(copy/'state.npz',allow_pickle=False) as n:
                states.append(dict(n))
        a,b=states
        with np.load(RUN/'mixed/state.npz',allow_pickle=False) as original:
            assert all(np.array_equal(a[k],b[k]) for k in a)
            assert int(a['iteration'])==int(original['iteration'])+1
            assert not np.array_equal(a['mean'],original['mean'])
            result=dict(original=int(original['iteration']),resumed=int(a['iteration']),
                        steps=int(a['steps']-original['steps']),same_state=True,
                        norm_mean_change=float(np.linalg.norm(a['mean']-original['mean'])))
    (OUT/'resume_check.json').write_text(encode(result),encoding='utf8')
    print(result)

if __name__=='__main__':run()
