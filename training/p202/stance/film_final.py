"""Independent stance-calibrated release. Never write to the original P202 film folder."""
from pathlib import Path
import argparse
import shutil
import sys

ROOT=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT.parents[1]))
from p202.film import make


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='validate the released film without encoding')
    check=parser.parse_args().check
    original=make.OUT
    target=ROOT/'film'
    target.mkdir(exist_ok=True)
    make.OUT=target
    make.FILM=target/'LastThree.mp4'
    # The renderer binds CACHE when imported. Keep any original SQLite cache untouched.
    make.CACHE=target/'panels.sqlite'
    trace=ROOT/'movie.npz'
    meta=make.read(ROOT/'movie.json')
    assert make.sha(trace)==meta['sha256'] and meta['result']['family']=='P2.0.2_width'
    if not check:
        # Only the force arrays for the two unchanged, hash-pinned baselines are reusable.
        # Every panel is rendered from 3D again. The new run has its own replay verification.
        for r in make.read(original/'sources.json')['simulation'][:2]:
            src=original/r['force_file']
            if src.exists() and make.sha(src)==r['force_sha256']:
                shutil.copyfile(src,target/src.name)
    A,sc=make.data(trace)
    assert A[2]['stats']['hash']==meta['result']['hash']
    if not check:
        make.encode(A,sc)
    report=make.read(target/'qc.json')
    info=make.read(target/'sources.json')
    assert info['simulation'][2]['path']=='p202/stance/movie.npz'
    stamp=dict(script_sha256=make.sha(Path(__file__)),gain=meta['gain'],
        recording_sha256=make.sha(trace),state_hash=meta['result']['hash'],
        family=meta['result']['family'],slip_mm=[a['stats']['slip_mm'] for a in A],
        film_sha256=make.sha(make.FILM),manifest_sha256=make.sha(target/'sources.json'),
        qc_sha256=make.sha(target/'qc.json'))
    assert report['sha256']==stamp['film_sha256']
    if check:
        assert stamp==make.read(target/'release.json')
        assert make.verify(make.FILM,A)==report
        print('Verified',report['frames'],'frames',report['sha256'])
    else:
        make.write('release.json',stamp)

if __name__=='__main__':main()
