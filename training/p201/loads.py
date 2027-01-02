"""Force-plate reconstruction, floor contact forces sampled immediately after mj_step."""
from film201 import *
from p116.cabinet import Monitor
def force(a):
    c=json.loads(str(a['scenario']));m,d,feet,_=origin(c)
    sides={int(g):j for j,geoms in enumerate(feet) for g in geoms}
    floor=m.geom('floor').id
    f=np.zeros((10*(len(a['ctrl'])-1),2,3));w=np.empty(6)
    for i,u in enumerate(a['ctrl'][1:]):
        d.ctrl[:]=u
        for sub in range(10):
            mj.mj_step(m,d)
            for k,(p,q) in enumerate(d.contact.geom):
                if p!=floor and q!=floor:continue
                obj=q if p==floor else p
                if obj not in sides:continue
                mj.mj_contactForce(m,d,k,w)
                row=d.contact[k]
                vertical=(row.frame.reshape(3,3).T@w[:3])[2]*(1 if p==floor else -1)
                f[i*10+sub,sides[obj]]+=vertical*np.array([1.,*row.pos[:2]])
        mj.mj_fwdPosition(m,d)
        np.testing.assert_array_equal(d.qpos,a['qpos'][i+1])
    return f,float(np.sum(m.body_mass[1:m.body('cabinet').id])*9.81)
def prep():
    A,c=load();out=[];rows=[]
    for a in A:
        f,mg=force(a)
        vals=f.reshape(-1,10,2,3).mean(1)
        out.append(vals)
        w=np.maximum(0.,vals[:,:,0]);frac=w[:,0]/np.maximum(1e-6,w.sum(1))
        t=a['time'][1:];stop=a['stats']['approach_done']
        seg=(t>stop-1.)&(t<stop+1.2)
        at=np.flatnonzero((t>stop-.35)&(t<stop+2))
        time=next((t[i] for i in at if (np.min(w[i:i+20],axis=1)>.15*mg).all()),None)
        rows.append(dict(source=a['hash'],weight_N=mg,static_load_N=float(w[-50:].sum(1).mean()),
             peak_sum_bw=float(w[seg].sum(1).max()/mg),late_share_std=float(frac[seg].std()),shared_stance=time))
        assert abs(rows[-1]['static_load_N']/mg-1.)<.01
    np.savez_compressed(O/'floor.npz',forces=np.array(out))
    (O/'floor.json').write_text(json.dumps(rows,indent=2))
    print(rows)
LEFT='#69c9ff';RIGHT='#ffc280'
def trace(dr,x,y,w,h,z,tick,col):
    pts=[(x+w*i/(len(z)-1),y-h*v) for i,v in enumerate(z)]
    dr.line(pts,fill='#3c5367',width=2)
    dr.line(pts[:tick+1],fill=col,width=3)
    xx,yy=pts[tick];dr.ellipse((xx-5,yy-5,xx+5,yy+5),fill=col)
def frame(A,M,r,f):
    canvas=Image.new('RGB',(1920,1080),BG);dr=ImageDraw.Draw(canvas)
    tick=f*2
    head(dr,5,'左右脚承重与质心转移',f'同一起点    /    1.0×    /    {f/25:04.2f} s')
    for i,a in enumerate(A):
        x=36+i*934
        text(dr,x,126,['P2.0    原工作版','P2.0.1    融合控制'][i],29,INK[i],True)
        text(dr,x+912,126,'正面     /     绿点为质心及其地面投影',21,GRAY,anc='rm')
        target=np.array([a['track'][tick],0,.69])
        pic=r.get(a,tick,angle(target,-3,3.04,8,30.),cabinet=False,marker=True)
        canvas.paste(pic,(x,166));dr=ImageDraw.Draw(canvas)
        left=M[i][tick];right=1-left
        # Facing the robot, its anatomical right foot is on the left side of the image.
        top=749
        text(dr,x,top,f"右脚    {100*right:3.0f}%",23,RIGHT,True)
        text(dr,x+456,top,'竖直承重占比',21,FG,anc='mm')
        text(dr,x+912,top,f"左脚    {100*left:3.0f}%",23,LEFT,True,anc='rm')
        dr.rectangle((x,top+27,x+911,top+38),fill=LEFT)
        if right>.001:dr.rectangle((x,top+27,x+round(911*right),top+38),fill=RIGHT)
        dr.line((x+456,top+22,x+456,top+43),fill=FG,width=2)
        for j in range(9):dr.line((x+j*912/8,825,x+j*912/8,956),fill='#233949')
        dr.line((x,890,x+912,890),fill='#374d5f',width=1)
        trace(dr,x,955,912,130,1-M[i][:401],tick,RIGHT)
        trace(dr,x,955,912,130,M[i][:401],tick,LEFT)
        at=x+tick*912/400;dr.line((at,808,at,961),fill=FG,width=1)
        for j in range(1,8):text(dr,x+j*912/8,980,str(j)+'s',18,GRAY,num=True,anc='mm')
    text(dr,36,1033,'按 2 ms 物理步重算足底接触力，取过去 20 ms 的平均值。零时刻均分，正面隐藏柜体。',22,GRAY)
    text(dr,1880,1033,'MuJoCo   /   2016010',22,GRAY,anc='rm')
    return canvas
def encode_load():
    A,c=load();data=npz(O/'floor.npz')['forces'][:,:,:,0]
    M=data[:,:,0]/np.maximum(1.e-8,data.sum(2))
    M=np.column_stack([M[:,0],M]);M[:,0]=.5
    r=View(c,912,540)
    dst=O/'WeightTransfer.mp4'
    enc=subprocess.Popen([FF,'-v','error','-nostdin','-y','-f','rawvideo','-s','1920x1080','-pix_fmt','rgb24','-r','25','-i','pipe:0','-vf','scale=out_color_matrix=bt709,format=yuv420p','-colorspace','bt709','-c:v','libx264','-threads','5','-preset','fast','-crf','15','-movflags','+faststart',str(dst)],stdin=subprocess.PIPE)
    try:
        for f in range(201):
            im=frame(A,M,r,f)
            if f in [82,161,175]:im.save(O/f'weight_{f}.jpg',quality=94,subsampling=0)
            enc.stdin.write(im.tobytes())
    finally:enc.stdin.close();r.close();assert enc.wait()==0
    b=subprocess.check_output([FF,'-loglevel','error','-xerror','-i',str(dst),'-vf','scale=96:54','-f','rawvideo','-pix_fmt','rgb24','pipe:1'])
    assert len(b)==201*96*54*3
    (O/'weight_qc.json').write_text(json.dumps(dict(sha256=sha(dst),source=sha(O/'floor.npz'),fps=25,frames=201),indent=2))
if __name__=='__main__':prep();encode_load()
