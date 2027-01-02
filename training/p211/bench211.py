from common211 import *
if __name__=='__main__':
    for c in schedule('train'):
        if c['seed']!=2521100:break
        a=Sim(c,tmpl(c['seed']))
        for v in [.10,.18,.28]:
            b=a.fork();f=0;row=[]
            for i in range(int(11/v)):
                b.advance(v,'probe')
                peak=max(x[1] for x in b.sub[-10:])
                if peak>.04:f+=1
                if f:
                    row.append(np.round([b.i-b.touch,peak,b.mon.imp_l,b.mon.lever,*(1000*b.d.qvel[28:32])],3).tolist())
                    if len(row)==7:break
            with (OUT211/'bench.log').open('a') as fp:print(c['condition'],v,row,file=fp)
            print(c['condition'],v,row[:1],flush=True)
