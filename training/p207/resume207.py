from train207 import *
import shutil
def resume():
    # Continue exactly one complete update from epoch 1 in a separate directory.
    p=R/'restore';p.mkdir(exist_ok=True)
    orig=data(R/'main/history.json')
    shutil.copyfile(R/'main/001.npz',p/'latest.npz')
    put(p/'history.json',orig[:1])
    stage('restore',2,20751,True,12)
    new=data(p/'history.json')[-1]
    for key in ['samples','reward','updates','weight_delta','policy_loss','value_mse','kl','clipfrac','gradnorm']:
        assert np.allclose(orig[1][key],new[key],rtol=1.e-12,atol=1.e-12),(key,orig[1][key],new[key])
    for a,b in zip(orig[1]['episodes'],new['episodes']):
        for key in ['seed','x','y','steps','fall','stop']:assert a[key]==b[key]
    put(R/'resume.json',dict(version='main',from_epoch=1,to_epoch=2,all_episode_endpoints_exact=True,policy_loss=new['policy_loss'],weight_delta=new['weight_delta'],samples=new['samples'],updates=new['updates']))
if __name__=='__main__':resume()
