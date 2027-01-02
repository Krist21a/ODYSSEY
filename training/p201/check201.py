"""Read-only verification of source hashes, videos and control re-execution."""
from release import *
from film201 import verify,FILM,CHECK,FF,O
import subprocess
def check():
    base.verify();selected()
    spec=read(G/'protocol.json')
    assert json.dumps(spec)==json.dumps(protocol())
    cfg=read(G/'movie.json')
    assert cfg['old']['hash']==read(HERE/'film/take.json')['selection']['hash']
    rows=read(G/'results.json');rec=read(G/'replay.json')
    assert len(rows)==rec['verified']==76
    for r,t in zip(rows,rec['rows'],strict=True):
        assert r['sha']==t['source_sha256']==sha(G/'traces'/r['trace'])
        assert t['verified'] and r['success']==t['recorded_task_success']
    print('Verified 76 simulation logs')
    c=case_list()[-1]
    b=session.episode(c,'p115',SPEED,frozen())
    assert b['hash']==cfg['old']['hash']
    n=guided(c,spec['screen'],tail=cfg['result']['tail'])
    assert n['hash']==cfg['result']['hash']
    print('Controller repeats match. Power at',b['power_on'],n['power_on'])
    assert verify(FILM)==read(CHECK)
    weight=read(O/'weight_qc.json')
    assert weight['sha256']==sha(O/'WeightTransfer.mp4') and weight['source']==sha(O/'floor.npz')
    b=subprocess.check_output([FF,'-v','error','-xerror','-i',str(O/'WeightTransfer.mp4'),'-vf','scale=96:54','-f','rawvideo','-pix_fmt','rgb24','pipe:1'])
    assert len(b)==201*96*54*3
    print('Decoded 674 + 201 frames')
if __name__=='__main__':check()
