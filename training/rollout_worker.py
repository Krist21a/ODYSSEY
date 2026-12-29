"""Python 3.12 MuJoCo side. Only the calling learner has the two inherited pipes."""
import sys, json, struct, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from g1_env import G1Env
def encode(obj):
    if isinstance(obj,np.ndarray):return obj.tolist()
    if isinstance(obj,np.generic):return obj.item()
    raise TypeError(type(obj))
def send(x):
    if isinstance(x,bytes):body=x
    else: body=json.dumps(x,default=encode,allow_nan=False,separators=(',',':')).encode()
    sys.stdout.buffer.write(struct.pack('<I',len(body))+body)
    sys.stdout.buffer.flush()
def main():
    lanes,workers,horizon,seed=map(int,sys.argv[1:])
    envs=[G1Env(gravity=9.81,horizon=horizon) for _ in range(lanes)]
    idx=np.zeros(lanes,dtype=np.int64)
    def init(i):
        s=int(seed+idx[i]*lanes+i)
        if s>=900000:raise RuntimeError('The reserved seed interval is not for training.')
        idx[i]+=1
        return envs[i].reset(s,push=(s%12!=0))
    current=np.stack([init(i) for i in range(lanes)])
    out=np.empty((lanes,93*2+6),'<f4')
    def step(i):
        obs,r,fall,trunc,info=envs[i].step(action[i])
        out[i,93:186]=obs
        out[i,186:]=r,fall,trunc,info['tilt'],info['slip'],info['pushed']
        current[i]=init(i) if (fall or trunc) else obs
        out[i,:93]=current[i]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        send(current.tobytes())
        reader=sys.stdin.buffer
        while True:
            op=reader.read(1)
            if not op or op==b'Q':break
            if op==b'A':
                action=np.frombuffer(reader.read(lanes*29*4),dtype='<f4').reshape(lanes,29)
                if workers==1:
                    for i in range(lanes):step(i)
                else:list(pool.map(step,range(lanes)))
                send(out.tobytes())
            elif op==b'S':
                send({'envs':[e.state_dict() for e in envs], 'episode_indices':idx})
            elif op==b'R':
                n,=struct.unpack('<I',reader.read(4));snap=json.loads(reader.read(n))
                idx[:]=snap['episode_indices']
                for i,st in enumerate(snap['envs']):
                    for k in ('state','last','xy','touch'):st[k]=np.array(st[k],dtype=(bool if k=='touch' else np.float64))
                    current[i]=envs[i].load_state_dict(st)
                send(current.tobytes())
            else:raise ValueError('Unexpected simulation request')
if __name__=='__main__':main()
