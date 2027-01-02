"""Paced replays of independent tests. Hash matching includes all state and control ticks."""
from live112 import play,resolve,summarize_runs,STORE,save
if __name__=='__main__':
    rows=[]
    for seed,k in ((8222009,'p112'),(8252011,'p112'),(8263001,'range'),(8714000,'ankle')):
        result=play(resolve(seed),k)
        print(seed,k,summarize_runs([result]),flush=True)
        assert result['verified']
        rows.append(result)
    save(STORE/'extra_speed.json',rows)
