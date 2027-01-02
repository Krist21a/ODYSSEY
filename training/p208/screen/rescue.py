"""Two independently restarted policies. No blending, intervention or resumed fall."""
import details as d
from physics import save,digest
from stats import combine,one,src,O
from p208.style.style208 import Style
import csv,sys
def balance_stats():
    tags=['P206','P207','Mild','New','Balance']
    model=Style()
    rows=[one(src(i,k),model) for i in range(2188000,2188020) for k in tags]
    groups=combine(rows,tags)
    # All paired deltas point from the named earlier version toward Balance.
    import p207.audit.evaluate as ev
    groups['balance_deltas']={}
    for k in tags[:-1]:
        groups['balance_deltas']['Balance-'+k]=ev.paired([r for r in rows if r['tag']==k],[r for r in rows if r['tag']=='Balance'])
    save(O/'balance.json',groups)
    with (O/'balance.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    values=groups['summary']['Balance']
    print({k:v.get('median',v.get('count')) for k,v in values.items() if isinstance(v,dict)})
if __name__=='__main__':
    if '--stats' in sys.argv:balance_stats()
    else:
        d.COL.update(Balance='#90C1FF')
        d.NAMES.update(Balance='P2.0.8')
        d.MODE.update(Balance='稳态候选',New='风格候选')
        d.make2('Rescue',[(2188000,'New'),(2188000,'Balance')],'同初态独立重跑    /    无中途接管')
