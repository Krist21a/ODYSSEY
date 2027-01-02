"""Mux lossless chapter markers into the existing silent MP4 and write an offline scene index."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json, math, subprocess, os
import imageio_ffmpeg as ff

def ffmpeg(args,payload=b''):
    proc=subprocess.run([ff.get_ffmpeg_exe(),'-loglevel','error','-hide_banner',*map(str,args)],
                        input=payload,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if proc.returncode:raise RuntimeError(proc.stderr.decode('utf8','replace'))
    return proc.stdout

def marker_text(chapters):
    rows=[';FFMETADATA1','title=ASTERIA · P1.13','artist=ODYSSEY']
    last=0
    for j,c in enumerate(chapters):
        a,b=[round(c[k]*1000) for k in ('from_s','to_s')]
        if not a==last<b:raise ValueError('Chapters must cover the movie consecutively')
        last=b
        title=c['title']
        if any(s in title for s in ('\n','\r')):raise ValueError('Multiline chapter name')
        for s in ('\\',';','#','='):title=title.replace(s,'\\'+s)
        rows.extend(['[CHAPTER]','TIMEBASE=1/1000',f'START={a}',f'END={b}',f'title={j+1:02d}  {title}'])
    return '\n'.join(rows)+'\n'

def check_markers(src,chapters):
    actual=ffmpeg(['-i',src,'-f','ffmetadata','-']).decode('utf8')
    names=actual.split('[CHAPTER]\n')[1:]
    if len(names)!=len(chapters):raise ValueError('Wrong native MP4 chapter count')
    expected=marker_text(chapters).split('[CHAPTER]\n')[1:]
    for a,b in zip(names,expected):
        # Native ffmpeg MP4 chapters are serialized with a millisecond time base.
        for k in b.strip().splitlines():
            if k not in a.splitlines():raise ValueError((k,a))
    return len(names)

def tag(src,chapters):
    with TemporaryDirectory(prefix='chapters_',dir=src.parent) as folder:
        tagged=Path(folder)/'chaptered.mp4'
        ffmpeg(['-i',src,'-f','ffmetadata','-i','pipe:0','-map','0:v:0','-map_chapters','1','-map_metadata','1',
                '-an','-c:v','copy','-movflags','+faststart',tagged],marker_text(chapters).encode('utf8'))
        count=check_markers(tagged,chapters)
        os.replace(tagged,src)
    return count

def page(src,body):
    rows=[]
    for i,c in enumerate(body['chapters']):
        outcomes=[r['result'] for r in c['tracks']]
        rows.append(dict(title=c['title'],seed=c['seed'],a=c['from_s'],b=c['to_s'],first=.02*c['ticks'][0],
                         last=.02*c['ticks'][-1],speed=c['speed'],note=c['notes'],terrain=c['terrain'],
                         slope=c['slope'],view=c['view'],human=c.get('human',{}).get('id'),outcomes=outcomes,
                         anticipate=c['anticipate'],height=c['height'],
                         labels=[r['label'].split('/')[0].strip() if r['family']!='height' else 'P1.13＋高度图' for r in c['tracks']]))
    data=json.dumps(dict(src=src.name,chapters=rows),ensure_ascii=False,allow_nan=False).replace('</','<\\/')
    template=Path(__file__).with_name('index113.html').read_text(encoding='utf8')
    if template.count('/*LIST*/null')!=1:raise ValueError('Missing chapter data slot')
    (src.parent/'index.html').write_text(template.replace('/*LIST*/null',data),encoding='utf8')
