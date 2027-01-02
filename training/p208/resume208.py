"""Resume at batch 12, rerun through 16 and compare optimizer plus model."""
from train208 import *
import shutil
if __name__=='__main__':
    temp=O/'scratch';temp.mkdir(exist_ok=True)
    shutil.copyfile(O/'main/012.npz',temp/'latest.npz')
    put(temp/'history.json',data(O/'main/history.json')[:12])
    stage('scratch',16,20852,True,12)
    a=np.load(temp/'latest.npz');b=np.load(O/'main/016.npz')
    assert a.files==b.files
    diff={k:float(np.max(np.abs(a[k]-b[k]))) for k in a.files if k!='meta'}
    assert max(diff.values())==0. and str(a['meta'])==str(b['meta'])
    put(O/'resume.json',dict(from_epoch=12,through=16,updates=json.loads(str(a['meta']))['updates'],max_error=diff))
    print('exact resume',max(diff.values()))
