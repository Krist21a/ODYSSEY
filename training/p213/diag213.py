from task213 import *
if __name__=='__main__':
    for i,g in [(2522600,'P205'),(2522601,'P206'),(2522602,'P206'),(2522606,'P206')]:
        a=Trial13(nominal(i),pre13(i,g))
        print(i,g,np.round(a.delta,3),'e',a.entry,'first',a.base[:3],a.d.qpos[:3],a.d.qvel[:3])
        for k in (a.k,a.k+36,a.k+102,len(a.rows)-1):
            print(k,np.round(a.rows[k][0][:7],3),np.round(a.rows[k][1][:3],3))
        for j in range(155):
            a.drive(1. if j<16 else .14)
            if j in (20,50,80,118,146): print(j,np.round(a.d.qpos[:7],3),np.round(a.kin.hand(a.d)[0],4),a.mon.peak_l)
