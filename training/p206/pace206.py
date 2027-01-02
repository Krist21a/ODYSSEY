from endurance import *
if __name__=='__main__':
    for v,p in [(.426,.466),(.405,.464)]:
        batch(f'pace{round(v*1000)}',[(dict(flatcase(i,20.,v),period=p),1,False) for i in range(2168200,2168220)])
