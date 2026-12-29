"""Validate the local study, build a portable archive, then verify every entry."""
import csv
import hashlib
import json
import os
from html.parser import HTMLParser
from pathlib import Path
import re
import struct
from urllib.parse import urlsplit, unquote
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
import imageio_ffmpeg as ff
from xml.etree import ElementTree as ET
root=Path(__file__).resolve().parents[1]
os.chdir(root)
def sha(data):
    return hashlib.sha256(data).hexdigest()
def text(where):
    return Path(where).read_text(encoding='utf-8-sig')

class Reader(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls=[]
        self.anchor=set()
    def handle_starttag(self, tag, attrs):
        a=dict(attrs)
        self.urls.extend(a[k] for k in ('href','src','poster') if k in a)
        if 'id' in a:
            assert a['id'] not in self.anchor
            self.anchor.add(a['id'])

def run():
    refs={}
    for f in [Path("index.html"),Path("p0/plan.html")]:
        refs[f]=Reader()
        refs[f].feed(text(f))
    loc={f:p.urls for f,p in refs.items()}
    for f in [Path('p0/plan.md'),Path('README.md')]:
        loc[f]=re.findall(r'\]\((.*?)\)',text(f))
    files=[]
    for d in ('assets','blender','p0','p1','media','checks'):
        files.extend(f for f in Path(d).rglob('*') if f.is_file() and '__pycache__' not in f.parts
                     and f.name not in ('test_robot.py','inventory.json') and f.suffix not in ('.pyc','.blend1'))
    files+=list(map(Path,['README.md','index.html','打开原型.cmd','复核物理.cmd']))
    count=0
    for page,links in loc.items():
        for link in links:
            url=urlsplit(link)
            if url.scheme:continue
            rel=(page.parent/unquote(url.path)).resolve().relative_to(root) if url.path else page
            assert rel in files and rel.is_file(), (page,link)
            if url.fragment:assert url.fragment in refs[rel].anchor
            count+=1
    for tag in ET.parse('assets/unitree_g1/g1.xml').findall('./asset/mesh'):
        if 'file' in tag.attrib: assert Path('assets/unitree_g1/assets')/tag.attrib['file'] in files
    rows=list(csv.DictReader(text('p0/protocol.csv').splitlines()))
    assert len(rows)==11 and all(a['状态']=='未执行' and len(a)==9 for a in rows)
    out={}
    for name, width in [('FirstLight',3840),('Cargo03',3840),('Asteria',3200),('Optics',2560),('Inspection',2560),('Readiness',2560)]:
        raw=Path('media',name+'.png').read_bytes()
        assert raw[:8]==b'\x89PNG\r\n\x1a\n' and raw[-8:-4]==b'IEND'
        dims=struct.unpack('>II',raw[16:24])
        assert dims==(width,width*9//16)
        out[name]=dims
    v=ff.read_frames('media/ODY01.mp4',output_params=['-threads','2'])
    info=next(v)
    assert info['size']==(1280,720) and info['fps']==25 and info['codec']=='h264'
    numbers={sha(frame) for frame in v}
    assert len(numbers)==250 and ff.count_frames_and_secs('media/ODY01.mp4')==(250,10.)
    print('PASS',count,'links,',len(rows),'protocols,',len(out),'PNGs and',len(numbers),'unique decoded film frames.')
    hashes={f.as_posix():sha(f.read_bytes()) for f in sorted(files)}
    report=Path('checks/inventory.json')
    report.write_text(json.dumps(dict(links_checked=count,images=out,video=dict(frames=len(numbers),fps=info['fps'],
          codec=info['codec'],size=info['size'],seconds=10),sha256=hashes),indent=2,ensure_ascii=False),encoding='utf-8')
    files.append(report)
    archive=Path('ODYSSEY_P0_P1.zip')
    with ZipFile(archive,'w',compression=ZIP_DEFLATED,compresslevel=5) as z:
        for f in sorted(files):
            key='27_ODYSSEY/'+f.as_posix()
            z.write(f,key,compress_type=ZIP_STORED if f.suffix in {'.mp4','.blend','.npz','.png'} else ZIP_DEFLATED)
    with ZipFile(archive) as z:
        assert len(z.namelist())==len(files)
        for f in files:
            mem=z.read('27_ODYSSEY/'+f.as_posix())
            assert sha(mem)==sha(f.read_bytes())
    print('PASS archive',len(files),'files',round(archive.stat().st_size/1000000,2),'MB')

if __name__=='__main__':
    run()
