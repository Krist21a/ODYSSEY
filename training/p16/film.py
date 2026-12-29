"""Render a synchronized comparison movie from stored MuJoCo poses, without re-simulating."""
from league import *
import mujoco as mj
import imageio_ffmpeg as ff
from PIL import Image,ImageDraw,ImageFont
import subprocess

W=500;H=508
SIZE=(1600,900)
FONT=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
TEAL='#8aedda';GRAY='#96abc2';PAPER='#edf5fc';AMBER='#ffc07e'
@lru_cache(maxsize=40)
def face(px,bold=False,mono=False):
    file=('consolab.ttf' if bold else 'consola.ttf') if mono else ('msyhbd.ttc' if bold else 'msyh.ttc')
    return ImageFont.truetype(str(FONT/file),size=px)

class Stage:
    def __init__(self):
        e=G1Env()
        self.m=m=e.model;self.d=e.data
        m.vis.global_.offheight=H
        m.vis.quality.shadowsize=1024
        m.vis.global_.fovy=34
        m.vis.headlight.ambient[:]=(.30,.35,.39)
        m.vis.headlight.diffuse[:]=(.17,.16,.15)
        m.vis.headlight.specular[:]=(.23,.26,.34)
        m.geom_rgba[0]=(.091,.137,.194,1.)
        m.mat_rgba[0]=(.105,.131,.160,1.)
        m.mat_rgba[1]=(.79,.827,.875,1.)
        m.vis.map.fogstart=.9;m.vis.map.fogend=4.5
        m.vis.rgba.fog[:]=(.035,.055,.091,1.)
        self.r=mj.Renderer(m,H,W)
        self.cam=mj.MjvCamera();mj.mjv_defaultCamera(self.cam)
        self.opt=mj.MjvOption();self.opt.geomgroup[3:]=0
    def add(self,kind,size,xyz,rgba):
        s=self.r.scene
        g=s.geoms[s.ngeom]
        mj.mjv_initGeom(g,kind,np.array(size,dtype=float),np.array(xyz,dtype=float),np.eye(3).ravel(),np.array(rgba,dtype=np.float32))
        s.ngeom+=1
        return g
    def view(self,q,center=(0.,0.),angle=110,dist=3.00,high=-20,push=(0,0),path=None,pts=None):
        m,d,c=self.m,self.d,self.cam
        d.qpos[:]=q
        mj.mj_fwdPosition(m,d)
        c.lookat[:]=[*center,.658];c.distance=dist;c.azimuth=angle;c.elevation=high
        self.r.update_scene(d,c,scene_option=self.opt)
        s=self.r.scene
        for j,(pos,col) in enumerate([((2.5,-1.8,4.7),(.92,.84,.78)),((-1.3,2.9,1.8),(.36,.61,.88))]):
            L=s.lights[s.nlight];s.nlight+=1
            L.type=1;L.pos[:]=pos;L.dir[:]=-np.array(pos)/np.linalg.norm(pos)
            L.diffuse[:]=col;L.specular[:]=np.array(col)*.42
            L.attenuation[:]=[1,0,0];L.headlight=False;L.castshadow=j==0
            L.cutoff=180;L.texid=-1
        box=mj.mjtGeom.mjGEOM_BOX
        for i in range(-13,15):
            x=i*.25
            col=(.177,.264,.355,1.) if i%4==0 else (.118,.18,.253,1.)
            for a in [0,1]:
                self.add(box,[.0014,4.,.00022] if a else [4.,.0014,.00022],[x,0,.00021] if a else [0,x,.00021],col)
        if path is not None:
            for x,y in path[::7]:
                self.add(mj.mjtGeom.mjGEOM_CYLINDER,[.009,.001,0],[x,y,.002],[.43,.87,.80,1.])
        if pts is not None:
            for j,p in enumerate(pts):
                self.add(mj.mjtGeom.mjGEOM_CYLINDER,[.028,.001,0],[p[0],p[1],.002],
                         [.18,.78,.90,1.] if j==0 else [.99,.65,.29,1.])
        if math.hypot(*push)>0:
            g=self.add(mj.mjtGeom.mjGEOM_ARROW,[0]*3,[0]*3,[1.,.34,.2,1.])
            dest=np.array([q[0],q[1],q[2]+.14])
            start=dest-np.r_[push,0.]*.44/np.linalg.norm(push)
            mj.mjv_connector(g,mj.mjtGeom.mjGEOM_ARROW,.021,start,dest)
        return Image.fromarray(self.r.render())
    def close(self):self.r.close()

def sample():
    st=Stage();env=environment(200,9.81)
    env.reset(123,False)
    t=time.perf_counter()
    for i in range(30):
        env.step(np.zeros(29))
        im=st.view(env.data.qpos,push=[-80,0])
        if i==3:im.save(RUN/'stage.png')
    st.close()
    print('30 renders',time.perf_counter()-t)

if __name__=='__main__':sample()
