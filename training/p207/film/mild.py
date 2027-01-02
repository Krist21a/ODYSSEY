"""Supplementary, lower-amplitude tempo adjustment on a separate holdout. No edits to the frozen films."""
from routes import *
MOVIE=O/'Mild.mp4'
SEED=2178800
def main():
    paths=[RUN/'reserve_test'/f'{SEED}_{s}.npz' for s in ['tempo0','match0']]
    with np.load(paths[0]) as z:room=Room({'case':json.loads(str(z['scenario']))},912,354)
    try:
        A=[data(p) for p in paths]
        assert A[0]['case']==A[1]['case']
        assert A[0]['r']['reset_sha256']==A[1]['r']['reset_sha256']
        assert A[1]['src']['policy']=='match0'
        n=213
        start=max(0,min(round(a['r']['stop_s']*50) for a in A)-2*n+25)
        assert start+2*(n-1)<min(len(a['time']) for a in A)
        shots=[dict(columns=[0,1],start_tick=0,end_cards=True,valid_frames=lengths(A),frames=max(lengths(A))+25,detail=False),
               dict(columns=[0,1],start_tick=start,frames=n,detail=True)]
        meta=dict(inputs=[a['src'] for a in A],shots=shots,
            dependencies={p.relative_to(T).as_posix():sha(p) for p in [O/'make.py',O/'routes.py',O.parent/'audit/replay.py',O.parent/'audit/actor.py']},
            note='Additional matched trial, seed 2178800. Tick = start_tick + 2*f. First clip is uncut, second is a 1x replay with measured normal loads.')
        out=Film(MOVIE,meta,BOOK)
        for i,shot in enumerate(shots):
            for f in range(shot['frames']):
                im=show(room,A,False,shot,f)
                d=ImageDraw.Draw(im)
                d.rectangle((550,4,1370,88),fill=BG)
                d.rectangle((965,101,1355,155),fill=BG)
                text(d,960,46,'追加试验  ·  节奏微调'+('与足迹' if i else ''),34,FG,True,anc='mm')
                text(d,972,129,'P2.0.7 节奏微调候选',27,GREEN,True)
                if f in (53,shot['frames']-45,shot['frames']-1):im.save(O/f'Mild_{i}_{f}.jpg',quality=95,subsampling=0)
                out.append(im)
        out.close()
    finally:room.close()
if __name__=='__main__':
    if '--check' in sys.argv:verify_extra(MOVIE)
    else:main()
