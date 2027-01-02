"""An active safety regression: impulse exceeded while peak force remained under budget."""
from pathlib import Path
import sys
O=Path(__file__).resolve().parent
T=O.parents[1]
sys.path[:0]=[str(T/'p204/film'),str(T)]
from studio import *
from p212.film import make as b
BOOK=O/'audit'
MOVIE=O/'Impulse.mp4'
def run():
    room=Room(trace(b.ROOT/'breech_fixed.npz'),912,498)
    try:
        A=b.pair('breech')
        assert all(a['case']['seed']==2532317 and a['src']['success'] and a['peak'][-1]<20 and a['trip'] is None for a in A)
        assert A[0]['impulse'][-1]<2.5<A[1]['impulse'][-1]
        threshold=int(np.flatnonzero(A[1]['impulse']>2.5)[0])
        shot=dict(title='高静摩擦 · 复电后核对冲量',columns=[0,1],frames=(max(len(a['time']) for a in A)-510)//2+28,
             start_tick=510,end_cards=True,limit=10)
        movie=Film(MOVIE,dict(inputs=[a['src'] for a in A],shots=[shot],cross_ms=threshold*2,renderer=sha(O/'make.py'),
            note='No instantaneous peak-force violation in this pair. Integral of force since reset. Original sample 510 + 2*f, then terminal cards.'),BOOK)
        for f in range(shot['frames']):
            im=b.frame(room,A,shot,f)
            d=ImageDraw.Draw(im)
            d.rectangle((0,795,1919,1079),fill=BG)
            for i,(a,x) in enumerate(zip(A,[36,974])):
                j=min((510+2*f)*10,len(a['impulse'])-1)
                tr=a['impulse']
                val=tr[j];c=PINK if val>2.5 else GREEN
                track=tr[5750:8251]
                if j>=5750:graph(d,x,824,912,105,[track],3.,[c],min(2500,j-5750))
                limit_y=824+round(105*(1.-2.5/3.))
                for dx in range(0,912,18):
                    d.line((x+dx,limit_y,x+dx+9,limit_y),fill=AMBER,width=2)
                text(d,x,970,'累计冲量    %.3f N·s'%val,22,c,True)
                text(d,x+912,970,'超过预算' if val>2.5 else '未超预算',22,c,True,anc='rm')
            bottom(d,'曲线为 11.5–16.5 秒的累计冲量，纵轴 0–3 N·s。虚线为 2.5 N·s 预算。两者均未触发峰值保护。','种子 2532317   /   无硬性冲量截断')
            if f in (114,139,168):im.save(O/f'Impulse_{f}.jpg',quality=96,subsampling=0)
            movie.append(im)
        movie.close()
    finally:room.close()
if __name__=='__main__':
    if '--check' in sys.argv:
        assert read(BOOK/'Impulse.json')['renderer']==sha(O/'make.py')
        assert verify(MOVIE,BOOK/'Impulse')==read(BOOK/'Impulse.qc.json')
        print('Impulse.mp4 verified')
    else:run()
