"""Build and verify a portable offline archive beside this folder."""
import zipfile,json,hashlib,struct
from pathlib import Path
import xml.etree.ElementTree as ET
root=Path(__file__).resolve().parents[1]
out=root.parent/'ASTERIA_Atlas_02.zip'
ET.parse(root/'maps/Deck.svg')
files=[p for p in sorted(root.rglob('*')) if p.is_file() and not set(('__pycache__','work')).intersection(p.relative_to(root).parts) and p.suffix.lower() not in ('.pyc','.blend1','.zip','.log')]
for p in files:
    if p.suffix=='.png':
        with p.open('rb') as fp:
            header=fp.read(24)
            assert header[:8]==b'\x89PNG\r\n\x1a\n'
            print(p.name,struct.unpack('>II',header[16:]))
for path in ['Station','Iso','Deck','Wake','Overlook']:
    assert root/('maps/'+path+'.png') in files
for item in ('TwelveYears.html','blender/Receiver.blend','blender/Solitude.blend','maps/Overlook_02.png','maps/Wake_02.png','media/TwelveYears_Study.png','media/Receiver.png','media/Gravity.png','media/Solitude.png','media/Scarf.png'):
    assert root/item in files
for state in ['open','closed']:
    src=root/('simulation/'+state+'.xml')
    xt=ET.parse(src);loc=xt.find('compiler').get('meshdir')
    for m in xt.findall('asset/mesh'):
        assert (src.parent/loc/m.get('file')).resolve() in files
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as archive:
    for path in files:archive.write(path,path.relative_to(root.parent))
    archive.writestr('ASTERIA/work/','')
with zipfile.ZipFile(out) as archive:
    assert archive.testzip() is None
    assert len(archive.namelist())==len(files)+1
    for path in files:
        assert archive.read(path.relative_to(root.parent).as_posix())==path.read_bytes()
print(out.name,len(files),'files',round(out.stat().st_size/1024**2,2),'MiB',hashlib.sha256(out.read_bytes()).hexdigest())
