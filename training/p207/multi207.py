from eval207 import *
def job(arg):return deterministic(*arg)
if __name__=='__main__':
    cases=[case(2172200+j,[.38,.405,.426,.448][(j//4)%4],4. if j<16 else 8.) for j in range(24)]
    with ProcessPoolExecutor(5) as ex:
        for tag in sys.argv[1:]:
            vals=list(ex.map(job,[(c,tag) for c in cases]))
            put(R/('compare_'+tag.replace('/','_')+'.json'),vals)
            print(tag,len(vals),sum(r['success'] for r in vals),sum(r['fall'] for r in vals),[round(np.mean([r['max_x'] for r in vals[i:i+4]]),2) for i in range(0,len(vals),4)],flush=True)
