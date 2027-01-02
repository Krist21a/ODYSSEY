"""Standalone interactive comparison. Only uses verified physical logs, no external assets."""
from run203 import *
def series(src,group):
    with np.load(O/group/'kinematics'/src['cache']) as z:
        n=len(z['time'])
        f=dict(trunk=z['trunk_deg'],waist=z['waist_deg'],com=z['com_cm'],shoulder=z['shoulder_cm'],palm=z['palm_cm'],
               reach=z['reach_cm'],gap=z['gap_cm'],left=100*z['left_load'],x=z['com'][:,0]*100,y=z['com'][:,1]*100,
               pressure=z['contact_Ns'].sum(1)/.02)
        assert all(len(x)==n and np.isfinite(x).all() for x in f.values())
        result={k:np.round(v,4).tolist() for k,v in f.items()}
    result.update({k:src[k] for k in ('tag','seed','success','arrival','approach_done','door_contact','lever_contact','power_on','anchor_s','duration')})
    return result

def build(preview=False):
    allrows={}
    for group in ('film','holdout'):
        loc=O/group/('partial' if preview else '')
        for r in read(loc/'trials.json'):
            allrows.setdefault(str(r['seed']),[]).append(series(r,group))
    assert len(allrows)==17 and all(len(v)==(2 if preview else 3) for v in allrows.values())
    dest=O/('holdout/partial' if preview else '')
    html=(O/'template.html').read_text('utf8').replace('__DATA__',json.dumps(allrows,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    (dest/'signals.html').write_text(html,encoding='utf8')
    print('Signal viewer',len(allrows),len(html))
if __name__=='__main__':build('--preview' in sys.argv)
