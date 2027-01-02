from package207 import *
keys=list(json.loads((NEW/'upstream.json').read_text()))
keys+=['training/p207/'+p for p in ['upstream.json','reproduce207.py','eval207.py','core207.py','fuse207.py','run/choice.json','run/main/best.npz','run/agg3.npz','run/frozen.npz','run/match0.npz','run/reserve_test/2178800_match0.npz','traces/2176100_PPO.npz']]
for base in [T/'p213']:
    keys+=[p.relative_to(R).as_posix() for p in base.rglob('*') if p.is_file() and 'smoke' not in p.parts]
for k in keys:
    dst=NEW/'smoke'/k;dst.parent.mkdir(exist_ok=True,parents=True)
    if not dst.exists():shutil.copyfile(R/k,dst)
print(len(keys))
