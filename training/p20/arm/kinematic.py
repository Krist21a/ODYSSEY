"""Local hand edge IK. Only an independent MjData kinematic copy is modified."""
import numpy as np
import mujoco as mj
from math import sin,cos
EDGE=np.array([.173,.030,.002])
def direction(angle):
    return np.array([cos(angle),0.,sin(angle)])
class Reach:
    def __init__(self,m):
        self.m=m
        self.body=m.body('right_wrist_yaw_link').id
        self.s=mj.MjData(m)
        self.A=np.zeros((3,m.nv));self.B=np.zeros_like(self.A)
        self.low,self.high=m.actuator_ctrlrange[22:29].T
        self.low=self.low+.022;self.high=self.high-.022
        self.nominal=np.array([.025,-.32,.02,-.42,.0,.42,0.])
    def hand(self,d):
        R=d.xmat[self.body].reshape(3,3)
        return d.xpos[self.body]+R@EDGE,R
    def solve(self,q,q0,xyz,angle=0.,iterations=4,roll=0.):
        s,m=self.s,self.m
        s.qpos[:]=q
        s.qpos[29:36]=q0
        tgt=direction(angle)
        side=np.array([-sin(angle)*sin(roll),cos(roll),cos(angle)*sin(roll)])
        for i in range(iterations):
            mj.mj_kinematics(m,s);mj.mj_comPos(m,s)
            x,R=self.hand(s)
            mj.mj_jac(m,s,self.A,self.B,x,self.body)
            T=self.B[:,28:35]
            normal=np.cross(R[:,0],tgt)
            # Orientation task is softer than the fingertip position objective.
            drag=.07*np.eye(3)-.048*np.outer(tgt,tgt)
            J=np.vstack((self.A[:,28:35],drag@T));Z=np.concatenate((xyz-x,drag@(normal+.6*np.cross(R[:,1],side)@tgt*tgt)))
            H=J.T@J;H.flat[::8]+=.00026
            update=np.linalg.solve(H,J.T@Z+.000055*(self.nominal-s.qpos[29:36]))
            s.qpos[29:36]=np.clip(s.qpos[29:36]+update/max(1.,np.max(np.abs(update))/.18),self.low,self.high)
        return s.qpos[29:36].copy()
