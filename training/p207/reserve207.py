"""Second post hoc experiment. Smaller, fixed phase adjustment, unused confirmation starts."""
from tempo207 import *
if __name__=='__main__':
    cases=[case(i,.405,4. if i<2178820 else 8.) for i in range(2178800,2178840)]
    with ProcessPoolExecutor(5) as ex:
        for tag in ['tempo0','match0']:
            a=go(tag,cases,ex,'reserve_test')
            put(R/f'reserve_test_{tag}.json',a)
            print(tag,sum(r['success'] for r in a),sum(r['end_in_gate'] and r['stable'] for r in a),sum(r['fall'] for r in a),[np.median([r[t] for r in a if r[t]]) for t in ('gap','cadence','cruise')])
