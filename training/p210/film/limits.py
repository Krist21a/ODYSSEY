"""Three paired counterexamples. Power completion is reported separately from force safety."""
from make import load, Room, Film, BOOK, O, METHODS, CAPTIONS, canvas, bottom, text, event, panel, detail, verify, read, sha, GREEN,FG,AMBER,PINK,SUB
import numpy as np,sys
MOVIE=O/'Limits.mp4'
EXAMPLES=['miss','false_reject','over']
TITLES=['强阻尼 · 按压后未复电','高摩擦 · 误拒绝','高摩擦 · 双方接触峰值超限']
def render():
    A=[load(tag,method) for tag in EXAMPLES for method in METHODS]
    assert [a['r']['power'] for a in A]==[False,True,False,True,True,True]
    assert [a['peak'][-1]>20 for a in A]==[False,False,False,True,True,True]
    assert A[2]['act']=='reject' and A[0]['act']=='press'
    shots=[]
    for j in range(3):
        x,y=A[2*j:2*j+2]
        assert x['case']==y['case']
        for k in ['qpos','qvel']:np.testing.assert_array_equal(x[k][0],y[k][0])
        shots.append(dict(columns=[2*j,2*j+1],start_tick=530,
            frames=(max(len(a['time']) for a in (x,y))-530)//2+26,end_cards=True,title=TITLES[j]))
    movie=Film(MOVIE,dict(inputs=[a['src'] for a in A],shots=shots,scale_N=35,limit_N=20.,
        source_script=sha(O/'make.py'),note='Per shot frame f is original 50 Hz record 530 + 2*f. Ended runs switch to a labeled outcome card. The source success flag does not test force limits.'),BOOK)
    for j,s in enumerate(shots):
        group=[A[i] for i in s['columns']]
        rooms=[Room(a,910,570) for a in group]
        try:
            for f in range(s['frames']):
                tick=s['start_tick']+2*f
                im,d=canvas(s['title'],'MuJoCo   /   1.0×    ·    %.2f s'%(tick*.02),'P2.1.0    /    LIMITS')
                for col,(a,room) in enumerate(zip(group,rooms)):
                    x=[36,974][col]
                    n=len(a['time'])-1
                    w=910
                    tag,color=event(a,min(tick,n),tick>=n)
                    peak=a['peak'][min(n,tick)*10]
                    if peak>20.:
                        tag+='   /   峰值超限'
                        color=PINK
                    text(d,x,126,CAPTIONS[col],27,FG,True)
                    text(d,x+w,126,tag,24,color,True,anc='rm')
                    im.paste(panel(a,room,tick,w,570,False),(x,159))
                    detail(a,tick,im,d,x,760,w,35)
                    if peak>20:d.line((x,730,x+w-1,730),fill=PINK,width=5)
                bottom(d,'10–15 s    /    橙线为接触力 0–35 N，蓝线为杆角 0–0.60 rad。接触峰值上限为 20 N。','种子   '+str(group[0]['case']['seed']))
                if tick==668:im.save(O/f'Limits_{j}.jpg',quality=96,subsampling=0)
                movie.append(im)
        finally:
            for room in rooms:room.close()
    movie.close()
if __name__=='__main__':
    if '--check' in sys.argv:
        assert verify(MOVIE,BOOK/MOVIE.stem)==read(BOOK/'Limits.qc.json')
        assert read(BOOK/'Limits.json')['source_script']==sha(O/'make.py')
        print('Limits.mp4 verified')
    else:render()
