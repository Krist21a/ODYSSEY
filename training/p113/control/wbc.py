"""One-contact incremental whole-body inverse dynamics around the running G1 servo.
The linearised support is only used by the controller. MuJoCo runs full free-base dynamics.
"""
import math
import numpy as np
import mujoco as mj
from observer110 import nominal
from core113 import rot

class WholeBody:
    def __init__(self):
        m=self.m=nominal().model
        self.d=mj.MjData(m)
        self.feet=[m.body(n+'_ankle_roll_link').id for n in ('left','right')]
        self.body=m.body('torso_link').id
        self.mass=m.body_subtreemass[1]
        self.K=m.actuator_gainprm[:,0].copy()
        self.D=-m.actuator_biasprm[:,2].copy()
        assert (m.nv,m.nu)==(35,29) and np.all(m.actuator_trnid[:,0]==np.arange(1,30))
        self.M=np.zeros((35,35))
        self.Jcom=np.zeros((3,35));self.T=np.zeros_like(self.Jcom)
        self.A=np.zeros_like(self.Jcom)
        self.leg=np.zeros((2,6,35))
        self.lhs=np.zeros((41,41))
        self.rhs=np.zeros((41,29))
        self.rhs[6:35]=np.diag(self.K)
        self.reg=np.asarray([1.,1.,1.45,1.,.85,1.]*2+[1.1,1.,1.]+[1.15,1.15,1.5,1.5,3.,3.,3.]*2)
        self.cap=np.asarray([.063,.059,.03,.076,.061,.046]*2+[.031,.037,.04]+[.065]*14)
        self.ind=np.arange(6,35)
        self.err=0.
    def state(self,e):
        q=e.data.qpos;u=e.data.qvel
        d=self.d;m=self.m
        d.qpos[:]=q;d.qvel[:]=u
        mj.mj_kinematics(m,d);mj.mj_comPos(m,d)
        mj.mj_jacSubtreeCom(m,d,self.Jcom,1)
        O=rot(q)
        return O,d.subtree_com[1,:2],self.Jcom[:2]@u
    def solve(self,feet,O,swing,step,cop,drift,tilt,herr,cue,diag=False):
        d,m=self.d,self.m
        mj.mj_makeM(m,d);mj.mj_fullM(m,self.M,d.qM)
        for i,j in enumerate(self.feet):
            mj.mj_jac(m,d,self.leg[i,:3],self.leg[i,3:],feet[i],j)
        mj.mj_jacBody(m,d,None,self.T,self.body)
        mj.mj_angmomMat(m,d,self.A,1)
        # Implicit PD response over a short interval h. Eliminate acceleration
        # and support wrench, subject to floating-base dynamics and Jsupport da=0.
        h=.062;dt2=h*h*.5
        L=self.lhs;J=self.leg[1-swing]
        L[:35,:35]=self.M
        L[self.ind,self.ind]+=h*self.D+dt2*self.K
        L[:35,35:]=-J.T;L[35:,:35]=J
        response=np.linalg.solve(L,self.rhs)
        if diag:self.err=float(np.max(abs(L@response-self.rhs)))
        Q=response[:35]*dt2
        # Small-angle effective centre of pressure, using nominal body weight.
        pressure=np.vstack([-response[39],response[38]])/(9.81*self.mass)
        # Tasks use meters, radians, and angular momentum scaled to comparable errors.
        sf=self.leg[swing];Rf=sf[:3]@Q;Rc=self.Jcom@Q
        V=self.T[:2]@Q
        rows=np.vstack([Rf[:2],1.45*Rf[2:],.15*(sf[3:5]@Q),1.85*Rc[:2],1.25*Rc[2:],
                        .22*V,.34*pressure,.0075*(self.A[:2]@response[:35])*h])
        ref=np.empty(14)
        ref[:2]=O@step;ref[2:5]=0.
        ref[5:7]=1.85*(O@drift);ref[7]=0.
        ref[8:10]=.22*(O@tilt)
        ref[10:12]=.34*(O@cop)
        ref[12:]=.0075*(O@herr)
        # Strictly positive regularizer, higher posture retention for busy arms.
        R=self.reg.copy()
        if cue in (1,3):R[22:]*=2.65
        if cue in (2,4):R[15:22]*=2.65
        B=rows.T/(R[:,None]**2)
        H=rows@B
        H.flat[::15]+=.047**2
        raw=B@np.linalg.solve(H,ref)
        scale=max(1.,float(np.max(abs(raw)/self.cap)))
        return raw/scale
