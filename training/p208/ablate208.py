from eval208 import *
if __name__=='__main__':
    with ProcessPoolExecutor(5) as ex:
        for tag,k in [('NoStyle','short'),('NoUpdate','short'),('NoBrake','short'),('NoBrake','stop')]:
            cs=testset(k)
            a=list(ex.map(task,[(tag,c,True) for c in cs]))
            put(O/f"{tag}_{cs[0]['seed']}.json",a);print(tag,summary(a),flush=True)
