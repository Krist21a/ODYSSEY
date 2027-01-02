from endurance import *
if __name__=='__main__':
    batch('heading_factor',[(dict(flatcase(i,20.,v),period=p),q,False) for v,p,q in [(.38,.460,0),(.448,.474,0),(.448,.474,1)] for i in range(2168200,2168220)])
