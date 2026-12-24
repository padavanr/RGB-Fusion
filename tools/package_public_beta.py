"""Build the source and network setup packages from an audited Source ZIP or an exact source tree.

Run on Windows with Python 3.10+ and the .NET Framework 4 compiler.
The complete offline package is assembled separately from approved local files.
Only the files already listed in SOURCE_MANIFEST.json can enter the archive.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import subprocess
import sys
import tempfile
import zipfile

if __package__:
    from .runtime_support import local_workspace_note
else:
    # A direct invocation with python -I omits the script directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from runtime_support import local_workspace_note


ROOT = Path(__file__).resolve().parents[1]
LABEL = 'RGB Fusion'
VERSION = '5.1.5'
EXE = 'RGB Fusion.exe'
README = 'Start here.txt'
MANIFEST = 'SOURCE_MANIFEST.json'
CHARACTERS = {f'assets/mannequins/{name}.fbx' for name in ('ue4', 'quinn', 'manny')}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sources():
    raw = (ROOT / MANIFEST).read_bytes()
    info = json.loads(raw.decode('utf-8-sig'))
    if info['version'] != VERSION or info['schema'] != 1:
        raise ValueError('Unexpected source manifest version')
    # Only accept clips named and hashed in the audited source resources.
    resources = json.loads((ROOT / 'installer/source-resources.json').read_bytes())
    clips = {item['path']: item for item in resources['files']
             if PurePosixPath(item['path']).parent == PurePosixPath('docs/media')
             and item['path'].endswith('.mp4')}
    files = {MANIFEST: raw}
    names = {MANIFEST.casefold()}
    for item in info['files']:
        name = item['path']
        rel = PurePosixPath(name)
        key = name.casefold()
        if (not name or name != rel.as_posix() or name.startswith('/')
                or '\\' in name or ':' in name or '..' in rel.parts
                or PureWindowsPath(name).is_reserved() or key in names
                or local_workspace_note(rel)
                or any(part.endswith((' ', '.')) for part in rel.parts)
                or key.split('/')[0] in {'.git', 'config', 'cache', 'projects', 'models',
                                         'character_scenes', '.setup', 'logs'}
                or key.startswith('runtime') or '.git' in rel.parts or '__pycache__' in rel.parts
                or rel.suffix.lower() in {'.exe', '.pyc', '.pkl', '.pt', '.ckpt', '.safetensors',
                                          '.pth', '.onnx', '.task', '.log', '.env'}
                or (key.endswith('.fbx') and name not in CHARACTERS)
                or (key.endswith('.mp4') and clips.get(name) != item)):
            raise ValueError('Unexpected distribution file ' + name)
        file = ROOT / rel
        if file.resolve() != file or not file.is_file():
            raise ValueError('Missing or redirected file ' + name)
        data = file.read_bytes()
        if len(data) != item['bytes'] or digest(data) != item['sha256']:
            raise ValueError('Changed after audit ' + name)
        names.add(key)
        files[name] = data
    for name in ('LICENSE', 'THIRD_PARTY_NOTICES.md', 'install.cmd', 'launch_source.py',
                 'installer/Launcher.cs', 'installer/BetaBootstrap.cs', 'installer/' + README):
        if name not in files:
            raise ValueError('Missing required file ' + name)
    return files


def compile_launcher(files, tmp):
    csc = Path(os.environ['SystemRoot']) / 'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
    inputs = ('assets/rgbmocap.ico', 'installer/Launcher.cs', 'installer/BetaBootstrap.cs')
    for src in inputs:
        (tmp / Path(src).name).write_bytes(files[src])
    subprocess.run([str(csc), '/nologo', '/target:winexe', '/platform:x64', '/optimize+',
                    '/define:PUBLIC_BETA_ZIP', '/codepage:65001', '/utf8output',
                    '/win32icon:rgbmocap.ico', '/r:System.Windows.Forms.dll',
                    '/r:System.Drawing.dll', '/out:' + EXE, 'Launcher.cs', 'BetaBootstrap.cs'],
                   cwd=tmp, check=True)
    return (tmp / EXE).read_bytes()


def archive(path, files):
    with zipfile.ZipFile(path, 'x', zipfile.ZIP_DEFLATED) as out:
        for name, data in files.items():
            entry = zipfile.ZipInfo(name, (2026, 12, 18, 0, 0, 0))
            entry.create_system = 0
            entry.external_attr = 0x20
            out.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    with zipfile.ZipFile(path) as check:
        if check.namelist() != list(files):
            raise ValueError('Archive file list mismatch')
        for name, data in files.items():
            if check.read(name) != data:
                raise ValueError('Archive validation failed for ' + name)
    return digest(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New or empty destination directory')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error('Use a new or empty destination directory')
    files = sources()
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        tmp = Path(scratch)
        windows = {'RGB Fusion/' + EXE: compile_launcher(files, tmp),
                   'RGB Fusion/' + README: files['installer/' + README]}
        windows.update({'RGB Fusion/App/' + name: data for name, data in files.items()})
        source = {LABEL + '/' + name: data for name, data in files.items()}
        sums = []
        for suffix, items in [('Network-Setup-Windows-x64', windows), ('Source', source)]:
            file = tmp / f'{LABEL} - {suffix}.zip'
            checksum = archive(file, items)
            sums.append(f'{checksum}  {file.name}\n')
            print(file.name, len(items), 'files', file.stat().st_size, 'bytes', checksum)
        hashes = tmp / 'SHA256SUMS.txt'
        hashes.write_text(''.join(sums), encoding='ascii', newline='\n')
        for path in [*tmp.glob('*.zip'), hashes]:
            path.rename(output / path.name)


if __name__ == '__main__':
    main()
