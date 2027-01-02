from movie213 import *
def failfilm():
    A=[trace(OUT/'film'/(q+'_P213.npz')) for q in ['2533102_P206_damping','2533103_P204_locked']]
    logs=read(OUT/'failure_replay.json')
    assert len(logs)==3 and all(x['max_q']==x['max_v']==x['peak_diff']==0 for x in logs)
    start=545;n=180
    rooms=[Room(a,912,498) for a in A]
    movie=Film(OUT/'Limits.mp4',dict(inputs=[a['src'] for a in A],shots=[dict(start_tick=start,frames=n,columns=[0,1],end_cards=True)]))
    try:
        for f in range(n):
            k=start+2*f;t=k*.02
            im,d=canvas('失效案例','原速   1.0×    /    %.2f s'%t,'P2.1.3    /    LIMITS')
            for i,(x,a) in enumerate(zip([36,974],A)):
                q=min(k,len(a['time'])-1);j=q*10
                force=a['contacts2'][:,1]
                peak=force[:j+1].max();imp=.002*force[:j+1].sum()
                tag='探压'
                if t>=a['r']['decision_t']:tag='控制器选择继续按压'
                if a['power2'][j,1]:tag='已复电'
                if peak>20 or imp>2.5:tag+='  /  超限'
                text(d,x,128,['P206    强阻尼    /    2533102','P204    锁死    /    2533103'][i],27,BLUE,True)
                text(d,x+912,128,tag,24,PINK if peak>20 else FG,True,anc='rm')
                if k>q:
                    d.rectangle((x,164,x+911,662),fill='#122738')
                    text(d,x+456,400,'回合结束   /   跌倒',32,PINK,True,anc='mm')
                else:
                    center=np.array([a['cx'][k]+.14,0.,.69])
                    im.paste(rooms[i].get(a,k,angle(center,-121,3.42,7.,31.)),(x,164))
                text(d,x,724,'峰值   %.2f N'%peak,25,AMBER,True)
                text(d,x+456,724,'冲量   %.3f N·s'%imp,24,FG,anc='mm')
                text(d,x+912,724,'杆角   %.3f rad'%max(0.,a['device2'][j,1]),24,FG,anc='rm')
                w=np.zeros(n*20+1);sl=force[start*10:start*10+len(w)];w[:len(sl)]=sl
                graph(d,x,780,910,157,[w],55.,[AMBER],j-start*10,1)
                d.line((x,880,x+910,880),fill=PINK,width=1)
                for tick in range(11,19):text(d,x+round((tick-start*.02)*910/7.2),970,str(tick)+' s',18,SUB,anc='mm')
            bottom(d,'橙线为仿真杆接触力，范围 0–55 N。粉线为 20 N 预算。两侧为不同工况，均未通过安全验收。','P2.1.3    /    两个独立反例')
            if f==86:im.save(OUT/'Limits.jpg',quality=95)
            movie.append(im)
        movie.close()
    finally:
        for room in rooms:room.close()
if __name__=='__main__':failfilm()
