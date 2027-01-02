"""Render a synchronized comparison movie from stored MuJoCo poses, without re-simulating."""
from scores import *
import mujoco as mj
import imageio_ffmpeg as ff
from PIL import Image,ImageDraw,ImageFont
import subprocess

W=750;H=520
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
        m.vis.global_.offheight=H;m.vis.global_.offwidth=W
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
    def view(self,q,center=(0.,0.),angle=110,dist=3.00,high=-20,push=(0,0),path=None,pts=None,kind="flat",ref=None):
        m,d,c=self.m,self.d,self.cam
        d.qpos[:]=q
        mj.mj_fwdPosition(m,d)
        c.lookat[:]=[*center,.658];c.distance=dist;c.azimuth=angle;c.elevation=high
        self.opt.geomgroup[0]=1
        self.r.update_scene(d,c,scene_option=self.opt)
        s=self.r.scene
        if kind!='flat':
            # A dark visual backdrop below the physical floor. The mapped gap remains visible.
            for j in range(s.ngeom):
                if s.geoms[j].type==mj.mjtGeom.mjGEOM_PLANE:
                    s.geoms[j].pos[2]=-.21
        for j,(pos,col) in enumerate([((2.5,-1.8,4.7),(.92,.84,.78)),((-1.3,2.9,1.8),(.36,.61,.88))]):
            L=s.lights[s.nlight];s.nlight+=1
            L.type=1;L.pos[:]=pos;L.dir[:]=-np.array(pos)/np.linalg.norm(pos)
            L.diffuse[:]=col;L.specular[:]=np.array(col)*.42
            L.attenuation[:]=[1,0,0];L.headlight=False;L.castshadow=j==0
            L.cutoff=180;L.texid=-1
        box=mj.mjtGeom.mjGEOM_BOX
        solids=layout(kind)
        for name,x0,x1,y0,y1,z0,z1 in solids:
            color=(.091,.137,.194,1.)
            if name.startswith('wall'):color=(.20,.39,.45,.16 if name=='wallR' else .46)
            elif name=='bottom':color=(.025,.036,.062,1.)
            elif z1>0.:color=(.59,.39,.185,1.) if name!='step' else (.21,.27,.355,1.)
            self.add(box,[(x1-x0)/2,(y1-y0)/2,(z1-z0)/2],[(x0+x1)/2,(y0+y1)/2,(z0+z1)/2],color)
            if name.startswith('wall'):
                for z in (.012,z1):
                    self.add(box,[(x1-x0)/2,.012,.004],[(x0+x1)/2,(y0+y1)/2,z],(.35,.77,.84,.92))
            elif name in ('step','after_gap'):
                self.add(box,[.0075,.68,.001],[x0,0.,z1+.0008],(.90,.61,.24,1))
        zones=[(p[1],p[2],0.) for p in solids if p[0] in ('floor','after_gap')] or [(-5.,5.,0.)]
        for name,x0,x1,y0,y1,z0,z1 in solids:
            if name=='step':zones.append((x0,x1,z1))
        for left,right,z in zones:
            for i in range(-12,18):
                value=i*.25
                col=(.182,.273,.365,1.) if i%4==0 else (.123,.19,.258,1.)
                if z>0:col=(.24,.31,.385,1.)
                if left<value<right:self.add(box,[.00165,1. if z>0 else 3.,.00032],[value,0,z+.0003],col)
                if abs(value)<=(1. if z>0 else 3.):self.add(box,[(right-left)/2,.00165,.00032],[(right+left)/2,value,z+.0003],col)
        def height(x,y):
            return max([row[-1] for row in solids if row[1]<=x<=row[2] and row[3]<=y<=row[4] and not row[0].startswith('wall')] or [0.])
        if ref is not None:
            for x,y in ref[::8,:2]:
                self.add(mj.mjtGeom.mjGEOM_CYLINDER,[.009,.001,0],[x,y,height(x,y)+.002],(.77,.57,1.,1.))
        if path is not None:
            for x,y in path[::5]:
                self.add(mj.mjtGeom.mjGEOM_CYLINDER,[.007,.002,0],[x,y,height(x,y)+.004],[.36,.85,.79,1.])
        if pts is not None:
            for j,p in enumerate(pts):
                self.add(mj.mjtGeom.mjGEOM_CYLINDER,[.024,.001,0],[p[0],p[1],height(*p[:2])+.003],
                         [.18,.78,.90,1.] if j==0 else [.99,.65,.29,1.])
        if math.hypot(*push)>0:
            g=self.add(mj.mjtGeom.mjGEOM_ARROW,[0]*3,[0]*3,[1.,.34,.2,1.])
            dest=np.array([q[0],q[1],q[2]+.14])
            start=dest-np.r_[push,0.]*.44/np.linalg.norm(push)
            mj.mjv_connector(g,mj.mjtGeom.mjGEOM_ARROW,.021,start,dest)
        return Image.fromarray(self.r.render())
    def close(self):self.r.close()
