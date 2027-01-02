from guard214 import *
import audit214 as audit
if __name__=='__main__':
    r=json.loads((RUN/'holdout.json').read_text())
    for x in r:
        if x['audit']['powered_stable']:continue
        name='held_%02d'%x['index']
        a,l=simulate(x['case'],opts[4],True)
        path=RUN/(name+'.npz');a.store(path)
        rr=audit.audit(path,name)
        print(rr['final_wrist_margin_m'],rr['final_min_gap_m'],rr['unintended_peak_s'])
