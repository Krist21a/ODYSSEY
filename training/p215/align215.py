from transfer import *
import fit215 as fit
def align(row):
    k,p=row
    fn=RUN/f'align{k}';fn.mkdir(exist_ok=True)
    pref=approach_safe(p)['ctrl']
    PROFILE['ctrl']=pref
    u=build(pref,0.);z=Record(export=True).walk().play(u)
    if len(z.states)!=1338:return
    np.savez_compressed(fn/'prefix.npz',ctrl=pref,args=json.dumps(p))
    np.save(fn/'targets.npy',u);z.store(fn/'reach.npz')
    fit.U=u;fit.RUN=fn;fit.REF=dict(np.load(fn/'reach.npz'));fit.generate();fit.M=dict(np.load(fn/'map.npz'));ready.cache_clear()
    seed=np.load(RUN/'seed.npz')['p']
    r=[evaluate(x) for x in [seed,init,seed+sigma*.4,seed-sigma*.4]]
    (fn/'report.json').write_text(json.dumps(r))
    print(k,[(x['center'],round(x['f'],2),round(x['imp'],2),round(x['side'],2),x['pwr']) for x in r])
if __name__=='__main__':
    ps=[x['p']for x in sorted(json.load(open(RUN/'align.json')),key=lambda x:x['score'])[:6]]
    with ProcessPoolExecutor(6) as pool:list(pool.map(align,enumerate(ps)))
