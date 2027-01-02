"""Fetch only the numerical, CC BY 4.0 G1 joint sequences and their catalog. No models or media."""
import pathlib,hashlib,json,urllib.request,concurrent.futures,ssl
HERE=pathlib.Path(__file__).resolve().parent
DST=HERE/'source'/'g1moves'
REV='9ed267dcd6d1938e31eb4068dfead483b76f817c'
BASE='https://huggingface.co/datasets/exptech/g1-moves/resolve/'+REV+'/'
CLIPS={'bonus':['B_Fence1','B_Fence2','B_HandsUp','B_HandsChop'],'karate':['B_BowKarate','B_ForwardKarate'],'dance':['B_StretchDance','J_Dance0_StepTouch','J_ShortDance16_JazzWalk']}
def get(file):
    url=BASE+file
    dest=DST/file.split('/')[-1]
    if not dest.is_file():
        with urllib.request.urlopen(url,timeout=26) as r:
            data=r.read(12000000)
        if len(data)>=12000000:raise ValueError('Exceeded single file size limit')
        if file.endswith('.csv'):
            line=data.split(b'\n',1)[0]
            assert len([float(x) for x in line.split(b',')])==36
        if file.endswith('.json'):json.loads(data)
        with dest.open('xb') as f:f.write(data)
    data=dest.read_bytes()
    print(dest.name,len(data),flush=True)
    return dict(url=url,file=dest.name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
if __name__=='__main__':
    DST.mkdir(parents=True,exist_ok=True)
    files=['manifest.json']+[f'{k}/{c}/retarget/{c}.csv' for k,v in CLIPS.items() for c in v]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        records=list(pool.map(get,files))
    (DST/'sources.json').write_text(json.dumps(dict(credit='Mitch Chaiet, Experiential Technologies, G1 Moves (2026)',license='https://creativecommons.org/licenses/by/4.0/',revision=REV,files=records),indent=2))
