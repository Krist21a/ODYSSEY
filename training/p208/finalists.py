from select208 import *
def rank(dest,rows,n):
    # Cold-start long track. Select reliability first, then style, pace and impact of speed differences.
    eligible=[r for r in rows if r['fall']==0][:3]
    specs={r['tag']:r['spec'] for r in eligible}
    return compare(specs,[case(2182800+j,.405,20.) for j in range(12)],dest,n)
if __name__=='__main__':
    rank(sys.argv[1]+'20',data(O/(sys.argv[1]+'.json')),int(sys.argv[2]))
