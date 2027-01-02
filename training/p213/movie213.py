from pathlib import Path
import sys,os
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'p204/film'))
from studio import *
OUT=Path(os.environ.get('ODY_213_RUN',str(HERE/'run')))
def render():
    A=[trace(OUT/'film'/('2533100_P205_normal_'+q+'.npz')) for q in ['P212','P213']]
    assert all(x['max_q']==x['max_v']==x['peak_diff']==0 for x in read(OUT/'replay.json'))
    start=327;n=300
    room=Room(A[0],912,498)
    movie=Film(OUT/'Handoff.mp4',dict(inputs=[a['src'] for a in A],shots=[dict(start_tick=start,frames=n,columns=[0,1],end_cards=True)]))
    try:
        for f in range(n):
            k=start+2*f;t=k*.02
            im,d=canvas('从抬臂到触杆','原速   1.0×    /    %.2f s'%t,'P2.1.3    /    HANDOFF')
            for i,(x,a) in enumerate(zip([36,974],A)):
                q=min(k,len(a['time'])-1);j=q*10
                force=a['contacts2'][:,1]
                peak=force[:j+1].max();imp=.002*force[:j+1].sum()
                color=[BLUE,GREEN][i]
                tag='抬臂对位'
                if a['power2'][j,0]:tag='门已打开'
                if t>=10.66:tag='接近控制杆'
                if peak>0:tag='已触杆'
                if t>=a['r']['decision_t']:tag=['未触杆，撤回','继续按压'][i]
                if a['power2'][j,1]:tag='已复电，撤手'
                if k>q:tag=['未复电','完成'][i]
                text(d,x,128,['P2.1.2    固定交接','P2.1.3    姿态补偿'][i],27,color,True)
                text(d,x+912,128,tag,24,color,True,anc='rm')
                if k>q:
                    d.rectangle((x,164,x+911,662),fill='#122738')
                    text(d,x+456,400,tag+'   /   回合结束',32,color,True,anc='mm')
                else:
                    z=ease((t-10.)/1.42)*(1.-ease((t-14.85)/1.62))
                    center=np.array([a['cx'][k]+.14,0.,.69])*(1.-z)+z*np.array([a['case']['dist']+.236,a['case']['side']-.14,.99])
                    im.paste(room.get(a,k,angle(center,-110-21*z,3.10-1.84*z,6.7,31.-6*z)),(x,164))
                text(d,x,724,'峰值   %.2f N'%peak,25,AMBER,True)
                text(d,x+456,724,'冲量   %.3f N·s'%imp,24,FG,anc='mm')
                text(d,x+912,724,'杆角   %.3f rad'%max(0.,a['device2'][j,1]),24,FG,anc='rm')
                w=np.zeros(n*20+1);sl=force[start*10:start*10+len(w)];w[:len(sl)]=sl
                graph(d,x,780,910,157,[w],2.,[AMBER],j-start*10,2)
                for tick in [7,9,11,13,15,17]:text(d,x+round((tick-start*.02)*910/12),970,str(tick)+' s',18,SUB,anc='mm')
            bottom(d,'橙线为仿真杆接触力，范围 0–2 N，仅供诊断。两侧按相同仿真时间播放。','P205    /    正常柜    /    2533100')
            if f==183:im.save(OUT/'Handoff.jpg',quality=95)
            movie.append(im)
        movie.close()
    finally:room.close()
if __name__=='__main__':render()
