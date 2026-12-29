"""Package only the first local trial, its sources and the required G1 model."""
import hashlib
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
G1 = ROOT / 'ASTERIA' / 'assets' / 'unitree_g1'
SOURCE = G1.parent / 'sources.json'


def main():
    output = ROOT / 'ASTERIA_Training_01.zip'
    files = [SOURCE, ROOT / 'p0/plan.md', ROOT / 'p0/protocol.csv']
    files.extend(p for p in HERE.iterdir() if p.suffix in ('.md', '.py', '.json') and p.is_file())
    for folder in (G1, HERE / 'probe', HERE / 'runs/trial'):
        files.extend(p for p in folder.rglob('*') if p.is_file()
                     and '__pycache__' not in p.parts and p.suffix not in ('.pyc', '.blend1'))
    hashes = json.loads(SOURCE.read_text(encoding='utf-8'))['sha256']
    for filename, expected in hashes.items():
        if hashlib.sha256((G1 / filename).read_bytes()).hexdigest() != expected:
            raise ValueError('G1 checksum mismatch ' + filename)
    if len(list((HERE / 'runs/trial/eval/traces').glob('*.npz'))) != 168:
        raise ValueError('Incomplete evaluation trace set')
    files = sorted(set(files))
    manifest = {}
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        for path in files:
            name = path.resolve().relative_to(ROOT).as_posix()
            manifest[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            z.write(path, name)
        z.writestr('SHA256.json', json.dumps(manifest, ensure_ascii=False, indent=2))
    with zipfile.ZipFile(output) as z:
        if z.testzip() is not None or len(z.namelist()) != len(files) + 1:
            raise ValueError('Bad ZIP')
        for name, expected in json.loads(z.read('SHA256.json')).items():
            if hashlib.sha256(z.read(name)).hexdigest() != expected:
                raise ValueError('Archive mismatch ' + name)
    print(output, output.stat().st_size, 'bytes', len(files), 'files, verified')


if __name__ == '__main__':
    main()
