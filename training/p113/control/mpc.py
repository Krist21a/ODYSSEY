"""Three contact intervals, two variable footholds, independent X/Y box QPs."""
import math
import numpy as np
def footplan(xi,remaining,period,omega,swing,penalty,history):
    # Exact backwards preview for the unstable LIPM component x+v/omega.
    # xi_k = exp(-omega*t)*xi_next + (1-exp(-omega*t))*z_k.
    # The planned terminal deviation after the second foot is zero.
    h=math.exp(-omega*remaining);b=math.exp(-omega*period)
    a=np.array([1.-h,h*(1.-b),h*b*(1.-b)])
    # Penalise support pressure displacement, first landing, then second landing.
    # Slew regularisation applies to the first landing while its side is unchanged.
    weights=np.array([.145*penalty,.040,.025])
    bias=np.zeros((3,2))
    if history is not None:
        weights[1]+=.029
        bias[1]=history*(.029/weights[1])
    lo=np.array([[-.061,-.021],[-.106,-.062],[-.093,-.060]])
    hi=-lo
    if swing==0:lo[1,1]=-.042;hi[2,1]=.042
    else:hi[1,1]=.042;lo[2,1]=-.042
    out=solve(a,weights,xi,bias,lo,hi)
    return out,xi-a@out

def solve(a,w,xi,bias,lo,hi):
    """min ||a@z-xi||² + sum(w_i ||z_i-bias_i||²). Exact finite active set.
    For a>=0 and feasible bias all free coordinates move in the sign of
    xi-a@bias. Saturations make the dual magnitude increase monotonically.
    """
    v=a/w
    den=1.+a@v
    z=bias+v[:,None]*((xi-a@bias)/den)
    if np.all((z>=lo)&(z<=hi)):return z
    for j in (0,1):
        mask=np.ones(3,dtype=bool)
        for _ in range(3):
            col=z[:,j]
            hit=mask&((col<lo[:,j])|(col>hi[:,j]))
            if not hit.any():break
            col[hit]=np.clip(col[hit],lo[hit,j],hi[hit,j]);mask[hit]=False
            if not mask.any():break
            col[mask]=bias[mask,j]
            r=(xi[j]-a@col)/(1.+a[mask]@v[mask])
            col[mask]+=r*v[mask]
    return z
