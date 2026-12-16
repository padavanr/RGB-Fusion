"""First-run verification for the complete RGB Fusion Windows archive."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / '.setup'
STATE = META / 'offline-status.json'
BUILD = '5.0.0-beta.1'
WEIGHTS_HASH = '1cdb19412948b1311c1e84a6e68873e47789db85513728ea71cbdf8744251e45'
sys.path.insert(0, str(ROOT))
from tools.source_launch import configure, verify
from tools.session_lock import app_lock
from mocap.storage import atomic_json


def configure_offline():
    configure(ROOT)
    os.environ.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
                      TRANSFORMERS_OFFLINE='1', WANDB_MODE='disabled',
                      YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false',
                      PIP_NO_INDEX='1', PIP_DISABLE_PIP_VERSION_CHECK='1',
                      NO_ALBUMENTATIONS_UPDATE='1',
                      YOLO_CONFIG_DIR=str(ROOT / 'cache' / 'ultralytics'))


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def local(name):
    rel = Path(name)
    if not rel.parts or rel.is_absolute() or '..' in rel.parts or ':' in str(rel):
        raise ValueError('Unsafe relative path')
    path = ROOT / rel
    if not path.resolve().is_relative_to(ROOT):
        raise ValueError('Archive path points outside the current folder')
    return path


def status(percent, english, russian):
    print(f'P\t{percent}\t{english}\t{russian}', flush=True)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def adjust_runtimes():
    verify(ROOT)
    from mocap import gemx_runtime, sam31_runtime
    receipt = read(META / 'offline-base.json')
    for group, row in receipt['runtimes'].items():
        row['python'] = str(ROOT / ('runtime_exmr' if group == 'exmr' else 'runtime') / 'python.exe')
        row['imports'] = {name: str(local(path)) for name, path in row['imports'].items()}
    path = ROOT / 'SETUP_RECEIPT.json'
    if not path.is_file() or read(path) != receipt:
        atomic_json(path, receipt)
    sam31_runtime.location(ROOT)
    gem = read(META / 'gemx-runtime.json')
    if gem['identity'] != gemx_runtime.runtime_id(ROOT):
        raise RuntimeError('GEM-X lock mismatch')
    folder = local('runtime_gemx/' + gem['generation'])
    if folder.parent != ROOT / 'runtime_gemx' or not (folder / 'Scripts/python.exe').is_file():
        raise ValueError('Missing GEM-X interpreter')
    venv = folder / 'pyvenv.cfg'
    base = ROOT / 'runtime_exmr'
    config = (f'home = {base}\ninclude-system-site-packages = false\nversion = 3.12.10\n'
              f'executable = {base / "python.exe"}\n')
    temp = venv.with_suffix('.offline.tmp')
    temp.write_text(config, encoding='utf-8')
    temp.replace(venv)
    gemx_runtime.configuration(ROOT)
    for name in ['runtime/python.exe', 'runtime_exmr/python.exe', 'runtime_gui/PySide6/__init__.py',
                 'runtime_character/blender.exe', 'tools/bin/ffmpeg.exe', 'tools/bin/ffprobe.exe',
                 'assets/mannequins/mixamo.fbx']:
        if not local(name).is_file():
            raise FileNotFoundError(name)
    from mocap import face_runtime as face
    face_folder = ROOT / 'cache/face_runtime' / sha(face.LOCK)[:16]
    for name, spec in [('face_landmarker.task', face.MODEL), ('canonical.obj', face.CANONICAL)]:
        if sha(face_folder / name) != spec[1]:
            raise RuntimeError('Face assets are incomplete')
    if not (face_folder / 'packages/mediapipe').is_dir():
        raise RuntimeError('MediaPipe package missing')


def validate_weights(manifest, full):
    total = sum(v[0] for v in manifest.values())
    done = 0
    log = META / 'offline-verified.json'
    try:
        prior = {} if full else read(log)
    except (OSError, ValueError):
        prior = {}
    verified = {}
    last = -1
    for name, (size, expected, receipt_needed) in manifest.items():
        p = local(name)
        if p.suffix.lower() not in ('.json','.npz','.pt','.pkl','.pth','.ckpt','.yml','.yaml',
                                   '.safetensors','.usda','.onnx','.tar') or 'models' != p.relative_to(ROOT).parts[0]:
            raise ValueError(name)
        before = p.stat()
        if before.st_size != size:
            raise RuntimeError('Wrong file size: ' + name)
        stamp = [size, before.st_mtime_ns]
        if prior.get(name) != [stamp, expected]:
            h = hashlib.sha256()
            with p.open('rb') as stream:
                for chunk in iter(lambda: stream.read(8 << 20), b''):
                    h.update(chunk)
                    done += len(chunk)
                    pct = 3 + int(84 * done / total)
                    if pct > last:
                        status(pct, f'Checking models   {done/1e9:.1f} / {total/1e9:.1f} GB',
                               f'Проверка моделей   {done/1e9:.1f} из {total/1e9:.1f} ГБ')
                        last = pct
            after = p.stat()
            if h.hexdigest() != expected or [after.st_size, after.st_mtime_ns] != stamp:
                raise RuntimeError('Checksum mismatch: ' + name)
        else:
            done += size
        if receipt_needed:
            receipt = {'source': 'RGB Fusion offline archive', 'sha256': expected, 'stat': stamp}
            path = Path(str(p) + '.receipt.json')
            if not path.is_file() or read(path) != receipt:
                atomic_json(path, receipt)
        verified[name] = [stamp, expected]
        if prior.get(name) != verified[name]:
            atomic_json(log, verified)
    atomic_json(log, verified)
    from mocap.models import BY_KEY, ready
    missing = [k for k, item in BY_KEY.items() if item.path.relative_to(ROOT).as_posix() in manifest
               and not ready(item)]
    if missing:
        raise RuntimeError('Model registry failed: ' + ', '.join(missing))


def main():
    configure_offline()
    if Path(sys.executable).resolve() != ROOT / 'runtime/python.exe':
        raise RuntimeError('Use the Python runtime from this archive')
    lock = META / 'offline-weights.json'
    if sha(lock) != WEIGHTS_HASH:
        raise RuntimeError('Unexpected archive manifest')
    models = read(lock)
    full = '--verify' in sys.argv
    try:
        previous = read(STATE)
    except (OSError, ValueError):
        previous = {}
    if (not full and previous.get('path') == str(ROOT) and previous.get('weights') == WEIGHTS_HASH
            and previous.get('build') == BUILD and (ROOT / 'SETUP_RECEIPT.json').exists()
            and not (META / 'git-sync.pending').exists()
            and (ROOT / 'runtime_gemx' / read(META / 'gemx-runtime.json')['generation'] / 'pyvenv.cfg').exists()):
        return
    status(1, 'Verifying application files', 'Проверка файлов приложения')
    with app_lock(ROOT):
        adjust_runtimes()
        validate_weights(models, full)
    status(89, 'Testing MAMMA and camera calibration', 'Проверка MAMMA и калибровки камер')
    command = [sys.executable, '-I', '-B', '-X', 'utf8', '-u', str(ROOT/'tools/portable_mamma.py')]
    with (META / 'offline-mamma.log').open('wb') as log:
        proc = subprocess.run(command, cwd=ROOT, env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT,
                              creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    status(99, 'Opening RGB Fusion', 'Запуск RGB Fusion')
    if proc.returncode:
        # Keep the single-camera workflow available without registering an unverified GPU.
        print('OPTIONAL\t' + str(proc.returncode), flush=True)
    atomic_json(STATE, dict(build=BUILD, path=str(ROOT), weights=WEIGHTS_HASH, models=len(models),
                            mamma_verified=proc.returncode == 0, timestamp=int(time.time())))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        traceback.print_exc()
        print('ERROR\t' + str(exc), flush=True)
        sys.exit(1)
