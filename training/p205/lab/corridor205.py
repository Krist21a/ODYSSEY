"""Sequential independent verification of six transfer routes while the main pool runs."""
from eval205 import jobs,replay_one,summarize,time,zipfile
if __name__=='__main__':
    data=[]
    start=time.monotonic()
    for p,k in jobs('extended'):
        while not (p.exists() and zipfile.is_zipfile(p)):
            if time.monotonic()-start>1800:raise FileNotFoundError(p)
            time.sleep(4)
        item=replay_one(p,k)
        data.append(item)
        print(p.stem,item['row']['success'],item['row']['fall'],item['row'].get('cruise_speed'),flush=True)
    summarize('extended',data)
