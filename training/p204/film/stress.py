"""Original 20 m and speed-stress trajectories. Align terminals, never retime."""
from studio import *
O=Path(__file__).resolve().parent
BOOK=O/'audit'
MOVIE=O/'Stress.mp4'
SEEDS=range(2145104,2145108)
TITLES=['20 m 走廊 · 两次独立测试','4 m 走廊 · 高速指令']
def record(seed):
    a=trace(O.parent/'run/extended'/f'{seed}_P204.npz')
    r=a['r']
    a['tilt']=np.arccos(np.clip(1-2*(a['qpos'][:,4:6]**2).sum(1),-1,1))
    assert bool((a['tilt'][-1]>.78) or (a['qpos'][-1,2]<.58))==r['fall']
    t=a['time']
    win=(t>1.)&(t<(r['approach_done'] or t[-1])-.75)
    x=a['qpos'][win,0]
    assert abs((x[-1]-x[0])/np.ptp(t[win])-r['cruise'])<1.e-7
    a['src'].update(cruise=r['cruise'],fall=r['fall'],success=r['success'],power_on=r['power_on'],
        end_t=float(t[-1]),end_tilt=float(a['tilt'][-1]),end_x=float(a['qpos'][-1,0]))
    return a

def draw(group,rooms,section,shot,f):
    done=f>=shot['motion_frames']
    im,d=canvas(TITLES[section], 'MuJoCo    /    原速  1.0×','P2.0.4    /    STRESS')
    for i,(x,a,room) in enumerate(zip([36,974],group,rooms)):
        r=a['r']; c=a['case']
        k=shot['column_starts'][i]+2*min(f,shot['motion_frames']-1)
        assert k<len(a['time'])
        q=a['qpos'][k]
        text(d,x,129,'种子   '+str(c['seed']),24,FG,True)
        text(d,x+910,129,f"回合时刻    {k*.02:.2f} s",24,SUB,anc='rm')
        if not done:
            cam=angle(np.array([a['cx'][k]+.14,0.,.69]),-115,3.16,7.,31.)
            im.paste(room.get(a,k,cam),(x,164))
        else:
            d.rectangle((x,164,x+909,805),fill='#132536')
            word,color=('复电 · 撤手站稳',GREEN) if r['success'] else ('触发跌倒终止',PINK)
            text(d,x+455,437,word,42,color,True,anc='mm')
            text(d,x+455,524,f"终止位置   {q[0]:.2f} m      /      骨盆倾角   {np.degrees(a['tilt'][k]):.1f}°",27,FG,anc='mm')
        text(d,x,855,"目标   %.2f m/s"%c['request'],27,FG,True)
        text(d,x+910,855,"巡航实测   %.3f m/s"%r['cruise'],27,AMBER if section else BLUE,True,anc='rm')
        d.line((x,900,x+910,900),fill=LINE,width=5)
        d.line((x,900,x+910*min(1,max(0,q[0]/c['dist'])),900),fill=BLUE,width=5)
        text(d,x,950,f"前向位置   {q[0]:.2f} m",24,FG)
        text(d,x+455,950,f"骨盆倾角   {np.degrees(a['tilt'][k]):.1f}°",24,FG,anc='mm')
        text(d,x+910,950,'已复电' if a['power2'][10*k,1] else '未通电',24,GREEN if a['power2'][10*k,1] else SUB,anc='rm')
    bottom(d,'各列按回合终点对齐，起点时间不同。骨盆倾角超过 44.7° 或高度低于 0.58 m 即终止。','9.81 m/s²    /    仿真')
    return im

def render():
    A=[record(seed) for seed in SEEDS]
    assert [a['r']['fall'] for a in A]==[False,True,True,True] and A[0]['r']['success']
    shots=[]
    for j,n in enumerate([301,160]):
        columns=[2*j,2*j+1]
        starts=[len(A[i]['time'])-1-2*(n-1) for i in columns]
        assert min(starts)>=0
        shots.append(dict(start_tick=min(starts),column_starts=starts,columns=columns,motion_frames=n,frames=n+18,end_cards=True))
    out=Film(MOVIE,dict(inputs=[a['src'] for a in A],shots=shots,
        note='Source sample per column = column_starts[col] + frame*2, including the true terminal configuration. Each chapter ends with 18 diagnosis frames.'),BOOK)
    for j,s in enumerate(shots):
        group=A[j*2:j*2+2]
        rooms=[Room(a,910,642) for a in group]
        try:
            for f in range(s['frames']):
                im=draw(group,rooms,j,s,f)
                if f in [s['motion_frames']-1,s['motion_frames']-70]:im.save(O/f'Stress_{j}_{f}.jpg',quality=96,subsampling=0)
                out.append(im)
        finally:
            for rm in rooms:rm.close()
    out.close()

if __name__=='__main__':
    if '--check' in sys.argv:
        assert verify(MOVIE,BOOK/MOVIE.stem)==read(BOOK/'Stress.qc.json')
        for s in read(BOOK/'Stress.json')['shots']:
            for idx,k in zip(s['columns'],s['column_starts']):
                assert k+2*(s['motion_frames']-1)==len(record(SEEDS[idx])['time'])-1
        print('Stress.mp4 verified')
    else:render()
