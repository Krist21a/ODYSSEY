from trial import *
if __name__=='__main__':
    for n,x in [('miss','2510305_damping'),('over','2510303_friction'),('false_reject','2510309_friction')]:
        c=read(R/'test'/(x+'.json'))['case']
        a=Sim(c,template(c['seed']))
        for method in ('active','passive'):
            r=finish_trial(*decide(a,method),dest=R/'film'/f"{n}_{method}.npz")
            print(n,method,r['peak'],r['success'],r['action'],flush=True)
