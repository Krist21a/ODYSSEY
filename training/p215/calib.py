from approach import *
import concurrent.futures as cf
def one(p):
    m,d,a,feet,x,y,cmd,stop=approach(*p)
    err=d.qpos[:36]-Z['qpos'][804,:36];key=round(float(np.linalg.norm(err[:2])+np.linalg.norm(err[3:7])*.85+np.linalg.norm(err[7:])*.13+np.linalg.norm(cmd[-1][:29]-Z['ctrl'][804])*.24+a.peak),6)
    return (key,p,stop,err[:7].round(4).tolist(),np.linalg.norm(err[7:]),np.linalg.norm(cmd[-1][:29]-Z['ctrl'][804]),a.peak,cmd)
if __name__=='__main__':
    ps=[(float(np.round(d,5)),float(np.round(side,5)),None,float(np.round(f,5)),float(l),float(t),float(v)) for d,side,f,l,t,v in np.random.default_rng(21523).uniform([5.135,-.014,.045,-.105,-.095,.386],[5.20,.02,.32,.070,.08,.432],(145,6))]
    with cf.ProcessPoolExecutor(9) as ex:
        ps.insert(0,(5.15609,.00423,None,.03705))
        results=[]
        for z in ex.map(one,ps):
            if not results or z[0]<min(r[0] for r in results):
                print(z[:-1],flush=True)
                np.savez_compressed(HERE/'calib.npz',ctrl=z[-1],args=json.dumps(z[1]))
            results.append(z[:-1])
            (HERE/'calib.json').write_text(json.dumps(results,indent=1))
