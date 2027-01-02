"""Retain the original cold allocation in extra_speed.json. Repeat after moving FK allocation before tick zero."""
from live112 import play,resolve,save,STORE,summarize_runs
if __name__=='__main__':
    r=play(resolve(8714000),'ankle')
    assert r['verified']
    print(summarize_runs([r]))
    save(STORE/'ankle_preloaded.json',r)
