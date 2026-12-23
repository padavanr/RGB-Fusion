"""Build a self-contained offline update for an extracted RGB Fusion v5.0.0.

Run on Windows with --archive <original ZIP> --output <new EXE> followed by
explicit mocap/...py paths. No Git, downloaded packages or model files needed.
"""
import argparse
import base64
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
from mocap import __build__, __version__, fusion_updates as channel

LEGACY = '492cde8533e011b29e05140b6b87d688252576d196dacf2c22c7dd6ccc13f477'
PREFIX = 'RGB Fusion/'
# Pins from the shipped archive. The first run creates additional mutable receipts.
PINS = {
    'RGB Fusion.exe': '696da29f39c6679fe7689c20d172e1ad48e1d724321b602a91131a999dd47fc9',
    'App/.setup/offline-weights.json': '1cdb19412948b1311c1e84a6e68873e47789db85513728ea71cbdf8744251e45',
    'App/.setup/offline-base.json': 'ab256072b1807b44360b51d1591f2057bd49db9a80728abaff0db86e4bc7a277',
    'App/tools/prepare_offline.py': '46d4ac905a54bbf77d7988154465e3d6beab3c93a537baf9c2e14b89e33f9f52',
    'App/mocap/runtime_registry.py': '68ae06b6c230612066591c2380506dae6886b2ccb779d79c938ff14cb9894b0d',
    'App/runtime/python.exe': '3fbdcdd370c8840fa15b4f8b6c7162c1812895dd7c0c0a0cc59f49789e27f211',
}
CODE_PIN = '80fa71c7319ca0315556d27a85bc2eef493d99e93d12c36cebcf8b354e834a6a'


def signing_key():
    return Path(os.environ['LOCALAPPDATA']) / 'RGBFusionSigning/release.p256.dpapi'


def _signer(path, message=None):
    """Keep the signing key in Windows CNG / user DPAPI. Never pass it through a command line."""
    powershell = Path(os.environ['SystemRoot'])/'System32/WindowsPowerShell/v1.0/powershell.exe'
    script = r"""
    $ErrorActionPreference='Stop'
    Add-Type -AssemblyName System.Security
    $path=$env:FUSION_SIGNING_FILE
    $scope=[Security.Cryptography.DataProtectionScope]::CurrentUser
    if ($env:FUSION_SIGNING_HASH) {
        $sealed=[IO.File]::ReadAllBytes($path)
        $blob=[Security.Cryptography.ProtectedData]::Unprotect($sealed,$null,$scope)
        $key=[Security.Cryptography.CngKey]::Import($blob,[Security.Cryptography.CngKeyBlobFormat]::EccPrivateBlob)
        $ecdsa=[Security.Cryptography.ECDsaCng]::new($key)
        $result=$ecdsa.SignHash([Convert]::FromBase64String($env:FUSION_SIGNING_HASH))
    } else {
        $ecdsa=[Security.Cryptography.ECDsaCng]::new(256)
        $blob=$ecdsa.Key.Export([Security.Cryptography.CngKeyBlobFormat]::EccPrivateBlob)
        $sealed=[Security.Cryptography.ProtectedData]::Protect($blob,$null,$scope)
        $stream=[IO.File]::Open($path,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
        try { $stream.Write($sealed,0,$sealed.Length); $stream.Flush($true) } finally { $stream.Dispose() }
        $result=$ecdsa.Key.Export([Security.Cryptography.CngKeyBlobFormat]::EccPublicBlob)
    }
    [Convert]::ToBase64String($result)
    """
    path = Path(path).resolve()
    if message is None:
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
    digest = '' if message is None else base64.b64encode(sha256(message).digest()).decode('ascii')
    result = subprocess.run([powershell, '-NoProfile', '-NonInteractive', '-Command', script],
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, timeout=30, check=True,
                            env=dict(os.environ, FUSION_SIGNING_FILE=str(path), FUSION_SIGNING_HASH=digest))
    return base64.b64decode(result.stdout.strip(), validate=True).hex()


def source_paths(paths):
    seen = set()
    for arg in paths:
        name = str(arg).replace('\\', '/')
        if (not re.fullmatch(r'mocap/(?:(?:first_person|retarget)/)?[A-Za-z_][A-Za-z_0-9]*\.py', name)
                or re.fullmatch(r'(?i)(runtime_registry|con|aux|prn|nul|com\d|lpt\d)\.py', Path(name).name)
                or name.lower() in seen):
            raise ValueError(f'Unsupported or duplicate source path: {arg}')
        seen.add(name.lower())
        yield name


def baseline(archive):
    # Pin all application source bytes, without reading the 53 GB of weights.
    prefix = PREFIX + 'App/'
    with ZipFile(archive) as base:
        for name, digest in PINS.items():
            if sha256(base.read(PREFIX + name)).hexdigest() != digest:
                raise ValueError(f'Wrong offline v5.0.0 base: {name}')
        names = sorted(n[len(prefix):] for n in base.namelist()
                       if n.startswith(prefix + 'mocap/') and n.endswith('.py'))
        hashes = {n: sha256(base.read(prefix + n)).hexdigest() for n in names}
    inventory = ''.join(f'{hashes[n]}  {n}\n' for n in names)
    if sha256(inventory.encode('utf-8')).hexdigest() != CODE_PIN:
        raise ValueError('The application code in this ZIP differs from offline v5.0.0')
    return hashes


def history(previous):
    """Only trust the exact pre-channel EXE or an earlier signed channel release."""
    previous = Path(previous)
    if previous.stat().st_size > channel.LIMIT:
        raise ValueError('Previous update is too large')
    data = previous.read_bytes()
    if sha256(data).hexdigest() != LEGACY:
        fields = channel.verify_manifest(previous.with_name(channel.MANIFEST).read_bytes())
        channel.verify_package(data, fields)
        if channel.version(fields['version']) >= channel.version(channel.VERSION):
            raise ValueError('Increase the update version before building the next release')
    # csc embeds patch.zip as an assembly resource followed by PE data and padding.
    # This producer writes a ZIP without a comment. Never execute the input.
    end = data.rindex(b'PK\x05\x06') + 22
    result = {}
    with ZipFile(BytesIO(data[:end])) as package:
        for line in package.read('manifest').decode('utf8').splitlines():
            before, after, path = line.split('\t')
            if after == '=':
                continue
            if not path.startswith('App/') or sha256(package.read(path)).hexdigest() != after:
                raise ValueError('Inconsistent previous update')
            result[path[4:]] = set(before.split(',')) | {after}
    return result


def payload(archive, paths, destination, source=ROOT, prior=None):
    prior = prior or {}
    names = sorted(source_paths(set(prior).union(source_paths(paths))))
    old = baseline(archive)
    known = {n.lower() for n in old}
    rows = [f'{digest}\t=\t{name}\n' for name, digest in PINS.items()]
    source = source.resolve(strict=True)
    with ZipFile(destination, 'x', compression=ZIP_DEFLATED, compresslevel=9) as patch:
        for name in names:
            path = source / name
            if (path.resolve(strict=True) != path or (name not in old and name.lower() in known)
                    or not path.is_file() or path.stat().st_size > 4 << 20):
                raise ValueError(f'Invalid update source: {name}')
            data = path.read_bytes()
            compile(data, name, 'exec')
            digest = sha256(data).hexdigest()
            accepted = prior.get(name, set()) | {old.get(name, '-')}
            accepted.discard(digest)
            if not accepted:
                continue
            rows.append(f'{",".join(sorted(accepted))}\t{digest}\tApp/{name}\n')
            patch.writestr('App/' + name, data)
        if len(rows) == len(PINS):
            raise ValueError('None of the selected modules changed')
        patch.writestr('manifest', ''.join(rows))
    return len(rows) - len(PINS)


def build(archive, paths, output, source=ROOT, prior=None):
    output = Path(output).absolute()
    if output.suffix.lower() != '.exe' or output.exists():
        raise ValueError('Choose a new .exe path')
    pins = ROOT / 'installer/parts.sha256'
    if sha256(pins.read_bytes().replace(b'\r\n', b'\n')).hexdigest() != '559605f70c22ef13bd23a407bf3959566b7c59b3f1ec14597d5803179a673b94':
        raise ValueError('Unexpected part hashes for the offline 5.0.0 archive')
    compiler = Path(os.environ['SystemRoot']) / 'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp)
        count = payload(archive, paths, work / 'patch.zip', source, prior)
        channel.version(channel.VERSION)
        (work/'version').write_text(__version__, encoding='ascii')
        revision = 1 if __build__ == '5.1.3a' else 0
        (work/'release_version.cs').write_text(
            'using System.Reflection;\n'
            f'[assembly: AssemblyVersion("{channel.VERSION}.0")]\n'
            f'[assembly: AssemblyFileVersion("{__version__}.{revision}")]\n'
            f'[assembly: AssemblyInformationalVersion("{__version__}")]\n',
            encoding='ascii')
        subprocess.run([str(compiler), '/nologo', '/target:winexe', '/platform:x64', '/optimize+',
                        '/codepage:65001', '/utf8output', '/r:System.Windows.Forms.dll',
                        '/r:System.IO.Compression.dll', '/win32icon:' + str(ROOT / 'assets/rgbmocap.ico'),
                        '/resource:patch.zip,patch', '/resource:version,version',
                        '/define:FUSION_LAUNCHER', '/main:FusionUpdate', '/r:System.Drawing.dll',
                        '/resource:' + str(pins) + ',parts.sha256',
                        '/out:update.exe', 'release_version.cs', str(ROOT / 'installer/FusionUpdate.cs'),
                        str(ROOT / 'installer/FusionDownload.cs')],
                       cwd=work, check=True)
        (work / 'update.exe').rename(output)
    return count


def release(archive, paths, directory, previous, key):
    """Build and sign only explicit code paths plus the full history of the previous release."""
    directory = Path(directory).absolute()
    manifest = directory / channel.MANIFEST
    output = directory / channel.EXECUTABLE
    if manifest.exists() or output.exists() or not key.is_file():
        raise ValueError('Choose a new release directory and an existing signing key')
    channel.version(channel.VERSION)
    channel.version(__version__)
    micro = (__build__, __version__, channel.VERSION) == ('5.1.3a', '5.1.3', '5.1.4')
    if not micro and (__version__ != channel.VERSION or __build__ != __version__):
        raise ValueError('Update mocap/__init__.py to match the release version')
    prior = history(previous)
    for module in ('mocap/fusion_updates.py', 'mocap/__init__.py'):
        if module not in prior and module not in paths:
            paths = [*paths, module]
    with TemporaryDirectory() as temp:
        candidate = Path(temp) / channel.EXECUTABLE
        count = build(archive, paths, candidate, prior=prior)
        data = candidate.read_bytes()
        fields = dict(product=channel.PRODUCT, schema=1, version=channel.VERSION,
                      size=len(data), sha256=sha256(data).hexdigest())
        signature = _signer(key, channel.encode(fields))
        signed = channel.encode(dict(fields, signature=signature))
        channel.verify_package(data, channel.verify_manifest(signed))
        directory.mkdir(parents=True, exist_ok=True)
        with output.open('xb') as f:
            f.write(data)
        with manifest.open('xb') as f:
            f.write(signed)
    return count


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--output', type=Path, help='Unsigned offline development EXE')
    actions.add_argument('--release', type=Path, help='New directory for a signed update and its manifest')
    actions.add_argument('--init-key', action='store_true', help='Create a new user-protected signing key once')
    parser.add_argument('--previous', type=Path, help='Previous signed EXE, or the pinned 18-module update')
    parser.add_argument('paths', nargs='*')
    args = parser.parse_args()
    if args.init_key:
        print('New public key:', _signer(signing_key()))
        raise SystemExit(0)
    if not args.archive:
        parser.error('--archive is required')
    if args.release:
        if not args.previous:
            parser.error('--release requires --previous')
        count = release(args.archive, args.paths, args.release, args.previous, signing_key())
        args.output = args.release/channel.EXECUTABLE
    else:
        if args.previous:
            parser.error('Use --previous with --release')
        count = build(args.archive, args.paths, args.output)
    print(f'{args.output} ({count} modules, {args.output.stat().st_size} bytes)')
    print('SHA-256', sha256(args.output.read_bytes()).hexdigest())
