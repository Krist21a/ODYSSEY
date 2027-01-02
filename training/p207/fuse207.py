from core207 import *
def fuse(a,b,r=.5):
    # Combine independently trained single-hidden-layer actors exactly in parameter space.
    # Both policies use the same sensor vector and nonlinear hidden units, no teacher callback.
    n=a['W'].shape[0];z=dict(W=np.c_[a['W'],b['W']],bias=np.r_[a['bias'],b['bias']])
    for k in ['B','rate']:
        z[k]=np.concatenate([a[k][:n]*(1-r)+b[k][:n]*r,a[k][n:]*(1-r),b[k][n:]*r])
    return z
if __name__=='__main__':
    np.savez(R/'joint.npz',**fuse(load('main/best'),load('agg0'),.45))
    np.savez(R/'joint2.npz',**fuse(load('main/best'),load('agg3'),.5))
