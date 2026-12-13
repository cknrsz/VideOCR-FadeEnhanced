"""Build an isolated Windows x64 runtime using CPython 3.12. Run with py -3.12."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.request import urlopen
import zipfile

ROOT = Path(__file__).resolve().parent


def fetch(url, dest, digest):
    if not dest.exists():
        temp = dest.with_suffix(dest.suffix+'.part')
        with urlopen(url, timeout=180) as src, temp.open('wb') as out:
            while chunk := src.read(1024*1024):
                out.write(chunk)
        with temp.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != digest:
                raise ValueError(f'Checksum failed: {dest}')
        temp.rename(dest)
    with dest.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != digest:
            raise ValueError(f'Existing file differs: {dest}')


def main():
    if sys.version_info[:2] != (3,12) or sys.platform != 'win32' or sys.maxsize < 2**32:
        raise RuntimeError('Run py -3.12 hayai/prepare.py on Windows x64.')
    lock=json.loads((ROOT/'model.json').read_text('utf8'))
    model=ROOT/'model'
    model.mkdir(exist_ok=True)
    prefix='https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova/resolve/'+lock['revision']+'/'
    for name,digest in lock['sha256'].items():
        fetch(prefix+name,model/name,digest)
    if (ROOT/'python').exists():
        raise FileExistsError('Python already present. Stage a new runtime in a separate folder.')
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        tmp=Path(folder)
        fetch('https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip', tmp/'python.zip',
              '4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3')
        with zipfile.ZipFile(tmp/'python.zip') as archive:
            archive.extractall(tmp/'python')
        (tmp/'python/python312._pth').write_text('python312.zip\n.\nLib\\site-packages\nimport site\n')
        subprocess.run([sys.executable,'-m','pip','install','--only-binary=:all:','--no-compile','--no-deps',
                        '--require-hashes','--target',str(tmp/'python/Lib/site-packages'),
                        '-r',str(ROOT/'requirements-win.lock')],check=True)
        (tmp/'python').rename(ROOT/'python')
    print('Ready:',ROOT)


if __name__=='__main__':
    main()
