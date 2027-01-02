from eval207 import *
def job(t):
    c,tag,factor=t
    br=brain(tag);old=br.k;br.k=old*factor
    try:
        r=deterministic(c,tag)
        return {**r,'mult':factor}
    finally:br.k=old
def candidate(tags,factors,group,n,offset):
    # Same independent development starts for every candidate; no evaluation seeds.
    cases=[case(offset+i,[.38,.405,.405,.426,.448][i//4],4.) for i in range(20)]
    rows=[]
    with ProcessPoolExecutor(n) as ex:
        for tag in tags:
            for factor in factors:
                a=list(ex.map(job,[(c,tag,factor) for c in cases]))
                score=sum(r['success']-.65*r['fall']+.3*r['end_in_gate']-.1*min(1.,r['position_error']) for r in a)
                rec=dict(tag=tag,factor=factor,n=len(a),success=sum(r['success'] for r in a),fall=sum(r['fall'] for r in a),strict=sum(r['end_in_gate'] and r['stable'] for r in a),score=score)
                print(rec,flush=True);rows.append(dict(**rec,trials=a));put(R/(group+'.json'),rows)
if __name__=='__main__':candidate(['main/best'],[1.,.972,.947,1.022],'duration',5,2172400)
