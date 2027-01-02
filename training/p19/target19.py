"""Freeze the portion of the measured bilateral walk needed for feedback and tracking."""
from space19 import *
def target():
    x=np.load(HERE/'human/walk_fit.npz')
    pitch=x['L_foot_pitch_rad']
    # Straight foot at mid support. Scale the rapid human foot rotation to the rigid G1 sole.
    columns=np.column_stack((x['root_mid_y_L']*.63,np.clip(pitch,-.95,.62),
                np.clip(x['L_knee_rad']-.44,-.4,.65),x['shoulder_hip_yaw_rad']))
    assert columns.shape==(512,4) and np.isfinite(columns).all()
    RUN.mkdir(exist_ok=True,parents=True);np.save(RUN/'target.npy',columns)
if __name__=='__main__':target()
