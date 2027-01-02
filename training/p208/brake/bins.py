from probe import *
def table(rows):
    a=np.array([[r[k] for k in ('p','vx','vy','yerr','ok','strict','miss','dx','dy','stop_room','sway','back','unload','sx','sy')] for z in rows for r in z['rows'] if not r['fall']])
    cols=['p','vx','vy','yerr','ok','strict','miss','dx','dy','coast','sway','back','unload','sx','sy']
    a[:,9]+=a[:,7]
    print(' '.join(f'{k:>6}' for k in cols))
    for j in range(16):
        b=a[(a[:,0]>=j*np.pi/8)&(a[:,0]<(j+1)*np.pi/8)]
        print(' '.join(f'{k:6.2f}' for k in np.mean(b,axis=0)))
if __name__=='__main__':table(data(H/'probe_match0.json'))
