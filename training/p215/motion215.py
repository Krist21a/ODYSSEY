from task215 import *
def rot(k,a):
    c=math.cos(a);s=math.sin(a);r=np.array([[1.,0,0],[0,c,-s],[0,s,c]])
    return np.roll(r,(k,k),(0,1))
def ori(pitch,roll=-1.57,yaw=0):return rot(2,yaw)@rot(1,pitch)@rot(0,roll)
def blend(a,b,i):return ease((i-a)/(b-a))
def basis():
    u=np.zeros((END+1,35));u[:,:29]=Z['ctrl']+(PROFILE['ctrl'][-1,:29]-Z['ctrl'][H])
    u[:,29:]=PROFILE['ctrl'][-1,29:]
    return u
def hand(i):
    return knots(i,[(804,PROFILE['ctrl'][-1,29:]),(858,[1.18,.082,.39,.41,.39,.28]),(930,[1.18,.12,.39,.41,.39,.28]),(1005,[1.285,.028,.17,.17,.17,.17]),(1160,[1.285,.028,.17,.17,.17,.17]),(1230,[1.16,.147,.38,.38,.38,.38])])
W0=np.array([-.195,-.061,-.025]);Q0=np.array([1.30,.12489624,.13655823,.14222351,.14265930,.14396667])
def grip(a,shift=W0,pit=-.38,roll=-np.pi*.5,yaw=0):
    R=rot(1,a)
    return np.array([.103,0,.851])+R@(np.array([-.004,0,.104])+shift),R@ori(pit,roll,yaw)
def knots(i,rows):
    t=np.array([x[0] for x in rows]);j=np.clip(np.searchsorted(t,i)-1,0,len(t)-2)
    h=blend(t[j],t[j+1],i)
    return (1-h)*np.array(rows[j][1])+h*np.array(rows[j+1][1])
def plan(i):
    y=-.062
    pose=knots(i,[(804,[-.19,y,.71,1.3,-.07]),(836,[-.294,y,.87,-.45,-.88]),(865,[-.257,y,1.035,-.36,-1.29]),(882,[-.245,y,1.060,-.20,-1.39]),(931,[-.159,y,1.095,-.14,-1.40]),(970,[-.243,y,1.012,-.26,-1.49]),(1010,[-.166,y,.940,-.38,-1.57]),(1044,[-.096,y,.935,-.38,-1.57]),(1145,[-.096,y,.935,-.38,-1.57]),(1186,[-.245,y,.935,-.47,-1.47]),(1220,[-.274,y,.85,.32,-1.19]),(1265,[-.215,y,.71,1.3,-.07])])
    if NEW and 843<=i<=982:
        pose+=blend(843,882,i)*blend(982,938,i)*np.array([.008,.040,-.031,-.098,.06])
    return pose[:3],ori(*pose[3:])
class IK:
    def __init__(self):
        self.m,self.d,_,_,x,y=world();self.origin=np.array([x,y,0])
        self.w=self.m.body('right_wrist_yaw_link').id
        self.jp=np.zeros((3,self.m.nv));self.jr=self.jp.copy()
    def solve(self,q,pos,R,n=7):
        d=self.d;m=self.m;d.qpos[:]=q
        for j in range(n):
            mj.mj_kinematics(m,d);mj.mj_comPos(m,d)
            mat=d.xmat[self.w].reshape(3,3)
            D=R@mat.T;D=.5*(D-D.T)
            v=np.r_[self.origin+pos-d.xpos[self.w],.136*D[[2,0,1],[1,2,0]]]
            mj.mj_jac(m,d,self.jp,self.jr,d.xpos[self.w],self.w)
            J=np.vstack((self.jp[:,28:35],self.jr[:,28:35]*.136))
            inv=J.T@np.linalg.inv(J@J.T+np.eye(6)*.00009)
            a=d.qpos[29:36]
            a+=np.clip(inv@v+.16*(np.eye(7)-inv@J)@(np.array([.46,-.18,-.45,-.84,-1.28,-.14,.08])-a),-.28,.28)
            np.clip(a,*m.actuator_ctrlrange[22:29].T,out=a)
        return a.copy(),inv,float(np.linalg.norm(v))
def initial():
    ik=IK();z=Trial(export=True).walk();q=z.d.qpos.copy()
    off=q[:36]-Z['qpos'][804,:36];u=basis()
    prev=q[29:36].copy()
    for i in range(805,1266):
        q[:36]=Z['qpos'][i,:36]+off
        q[29:36]=prev
        a,_,err=ik.solve(q,*plan(i));prev=a.copy()
        w=blend(805,819,i)*blend(1265,1241,i)
        u[i,22:29]+=w*(a-u[i,22:29])
        u[i,29:]+=blend(805,858,i)*blend(1265,1200,i)*(hand(i)-u[i,29:])
        if i in (841,888,932,982,1044,1205):print('IK',i,a.round(3),round(err,4))
    if NEW:
        # Create room by abducting shoulder and steering ulnar side away from thigh.
        i=np.arange(len(u))
        fade=blend(804,816,i)*blend(837,818,i)
        u[:,23]-=.102*fade
        u[:,28]-=.12*fade
        exit=blend(1210,1263,i)
        u[:,23]-=.057*exit
        u[:,28]-=.093*exit
    z.play(u)
    return z,u
def describe(z):
    print(z.report())
    w=z.m.body('right_wrist_yaw_link').id
    for i in [804,834,860,885,908,935,960,990,1020,1045,1100,1180,1230,1300]:
        if i>=len(z.states):break
        d=z.d;d.qpos[:]=z.states[i][0];mj.mj_fwdPosition(z.m,d)
        print(i,(d.xpos[w]-z.origin).round(3),d.qpos[-2:].round(2),d.qpos[:3].round(2),[(z.names[a],z.names[b]) for a,b in d.contact.geom if a in z.arm or b in z.arm][:2])
if __name__=='__main__':
    z,u=initial();z.store(RUN/'reach.npz');np.save(RUN/'targets.npy',u);describe(z)
