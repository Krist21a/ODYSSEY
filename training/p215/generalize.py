"""Keep the approach initial state and control law fixed, perturb only the cabinet."""
from release215 import *
import audit215 as audit
import contextlib,tempfile,io
params=json.loads((RUN/'final.json').read_text())
def inspect_case(arg):
    j,c=arg
    a=Record(c,True).walk().play(soften(np.array(params['v']['v'])))
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        name=Path(tmp)/'episode.npz';a.store(name);audit.OUT=Path(tmp)
        if j==0 or j==16 or not a.a.power or a.a.imp_l>2.5:
            (RUN/f'vary_{j}.npz').write_bytes(name.read_bytes())
        with contextlib.redirect_stdout(io.StringIO()):r=audit.audit(name,'audit')
    return dict(j=j,case=c,**{k:r[k] for k in ['events','lever_impulse_Ns','lever_peak_N','clear','stable','fall','powered_stable','inside_load_budget','task','strict','held_over_center','held_over_414','digits_at_center','all_five_s','post_center_s','qpos_max_error','qvel_max_error','dfq','hand_body_contact']})
if __name__=='__main__':
    rng=np.random.default_rng(21596);cases=[]
    for rad,scale in [(.002,.05),(.008,.20)]:
        for i in range(16):
            x,y,d,f=rng.uniform(-1,1,4)
            cases.append(dict(SCENE,dist=SCENE['dist']+x*rad,side=SCENE['side']+y*rad,damping=SCENE['damping']*(1+scale*d),friction=SCENE['friction']*(1+scale*f)))
    result=[]
    (RUN/'fresh.json').write_text(json.dumps(cases,indent=1))
    with ProcessPoolExecutor(5) as pool:
        for z in pool.map(inspect_case,enumerate(cases)):
            result.append(z);(RUN/'sensitivity.json').write_text(json.dumps(result,indent=1,default=lambda x:x.item()))
            if len(result)%8==0:print(len(result),sum(x['strict'] for x in result),flush=True)
