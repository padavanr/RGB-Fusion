"""Bind the offline build to its current Windows directory and GPU.

Run once after extraction or relocation. Exit 2 means the CUDA device is
unavailable or has a different architecture. Exit 1 means verification failed.
Model files and their receipts are handled by the enclosing archive bootstrap.
"""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
SETUP = ROOT / ".setup"
sys.path.insert(0, str(ROOT))

# Digests of the original verified offline generation. Times change on unzip.
ARCH = [12, 0]
ALIGNMENT_SHA = "a19c31e6a04051730a96f44cdaee03b0ef3ea8e832277dbfce12a9aaeffe9410"
ENGINE_SHA = "e261a43d904af6e8a8c40f5882ba0f869328371a9b1bce0baf33f95e024eaf88"
NATIVE = {
    "sam2/_C.pyd": "8ac50d8e7441dffca5c3a08e0aada37957b501fc36a7ec2b11a2953b22c3a5d4",
    "bvh_distance_queries_cuda.cp311-win_amd64.pyd": "a5f1a7ea8ffdb6d734e3f130acf92f0eee9e8ae7677c9a1aa98a4464b10a58fa",
    "solid_angles_cuda.cp311-win_amd64.pyd": "80407c2df1e240cdf5cbbf8d31a7732da41a732df0a238cbcd5dd8a0ee160eb8",
}


class UnsupportedGPU(RuntimeError):
    pass


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def local(base, name):
    rel = Path(name)
    if not rel.parts or rel.anchor or ".." in rel.parts or ":" in str(rel):
        raise ValueError("Invalid archive-relative path.")
    path = base / rel
    if path.resolve(strict=True) != path:
        raise ValueError("Unexpected link in the offline installation.")
    return path


def check_mamma(template):
    from mocap import mamma_runtime
    from mocap.storage import sha256
    from tools.setup_mamma import identity

    tag = identity(ROOT)
    if (template["version"] != 3 or template["license_reviewed"] is not True
            or template["managed_id"] != tag or template["packages"] != mamma_runtime.PACKAGES
            or template["compute_capability"] != ARCH
            or digest(template["engine_files"]) != ENGINE_SHA):
        raise ValueError("MAMMA registration data does not match this offline build.")
    py = local(ROOT, template["python"])
    engine = local(ROOT, template["engine"])
    generation = py.parent
    if (generation.parent != ROOT / "runtime_mamma" or not generation.name.startswith(tag[:20])
            or py.name != "python.exe" or engine != generation / "engine"):
        raise ValueError("Invalid MAMMA generation paths.")
    ready = read(local(generation, "ready.json"))
    if ready["runtime_id"] != tag or ready["cuda_arch"] != ".".join(map(str, ARCH)):
        raise ValueError("MAMMA generation and CUDA build metadata disagree.")
    for name, expected in NATIVE.items():
        if sha256(local(generation / "Lib/site-packages", name)) != expected:
            raise ValueError("Damaged MAMMA native module: " + name)
    checked = dict(template, python=str(py), engine=str(engine))
    mamma_runtime.verify_engine(checked)
    return checked


def check_alignment(template):
    from mocap import camera_alignment_support as camera
    from mocap.storage import sha256

    folder = local(ROOT, template["folder"])
    if (folder.parent != ROOT / "runtime_pear" or not folder.name.startswith("alignment-")
            or template["identity"] != camera.LEGACY_IDENTITY):
        raise ValueError("Unexpected GeoCalib configuration.")
    hashes, stamps = {}, {}
    for name, (size, _) in template["files"].items():
        path = local(folder, name)
        stat = path.stat()
        if stat.st_size != size:
            raise ValueError("Damaged camera component: " + name)
        hashes[name] = sha256(path)
        stamps[name] = [stat.st_size, stat.st_mtime_ns]
    if digest(hashes) != ALIGNMENT_SHA:
        raise ValueError("GeoCalib or Kornia content differs from the verified copy.")
    if read(folder / "PROVENANCE.json") != read(ROOT / "installer/camera-alignment.json"):
        raise ValueError("Camera support and the installation lock disagree.")
    return dict(template, base_identity=camera.base_identity(), files=stamps)


def cuda_device(component="MAMMA"):
    import torch

    if not torch.cuda.is_available():
        raise UnsupportedGPU("CUDA is unavailable. Check the NVIDIA GPU and driver.")
    actual = list(torch.cuda.get_device_capability())
    if actual != ARCH:
        raise UnsupportedGPU(
            f"This prebuilt {component} component requires GPU compute capability 12.0. Detected "
            + ".".join(map(str, actual)) + (". For MAMMA on a compatible NVIDIA GPU, close Fusion and run the standard Setup_MAMMA.cmd to build for your detected device. "
            "For other NVIDIA cards, Setup_MAMMA.cmd builds for the detected device. "
            "These source builds require CUDA Toolkit 12.8 and VS 2022; GPU kernel validation is required."
            if component == "MAMMA" else ". Verify the separate GeoCalib setup for automatic camera alignment.")
        )
    return torch


def probe_mamma():
    # The stock verifier executes SAM 2 components, SDF CUDA BVH, gradients
    # and winding tests, then checks the locked versions and RECORD hashes.
    cuda_device()
    from installer.verify_mamma import verify
    result = verify(read(ROOT / "installer/mamma-runtime-lock.json"))
    if not result["sam2_components"] or result["cuda"] != "12.8" or not result["verified_files"]:
        raise RuntimeError("Incomplete MAMMA verification.")
    return result


def probe_alignment():
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    folder = local(ROOT, read(SETUP / "portable-alignment.json")["folder"])
    sys.path.insert(0, str(folder))
    torch = cuda_device("GeoCalib alignment")
    import kornia
    import kornia_rs
    import geocalib
    from geocalib import GeoCalib
    from kornia.geometry.transform.affwarp import resize

    for module in (geocalib, kornia, kornia_rs):
        if not Path(module.__file__).resolve().is_relative_to(folder):
            raise RuntimeError("Unexpected import location: " + module.__name__)
    if kornia.__version__ != "0.7.4" or not callable(GeoCalib):
        raise RuntimeError("Incorrect camera alignment dependencies.")
    pixels = torch.arange(4, device="cuda", dtype=torch.float32).reshape(1, 1, 2, 2)
    if resize(pixels, (1, 1), align_corners=False).item() != 1.5:
        raise RuntimeError("Kornia CUDA resize failed.")
    return {"kornia": kornia.__version__, "geocalib_cuda_import": True, "resize": True}


def run_probe(python, option):
    from installer.engine import clean_env

    proc = subprocess.run(
        [str(python), "-I", "-B", "-X", "utf8", str(SCRIPT), option],
        cwd=ROOT, env=clean_env(ROOT), timeout=1800, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    )
    lines = proc.stdout.strip().splitlines()
    if proc.returncode == 2:
        raise UnsupportedGPU(proc.stdout[-1200:].strip())
    if proc.returncode or not lines:
        raise RuntimeError(f"{option} failed ({proc.returncode}). " + proc.stdout[-2000:].strip())
    return json.loads(lines[-1])


def initialize():
    from mocap import camera_alignment_support as camera, mamma_runtime
    from mocap.storage import atomic_json
    from tools.session_lock import app_lock

    base_py = local(ROOT, "runtime/python.exe")
    if Path(sys.executable).resolve() != base_py:
        raise RuntimeError("Use the extracted App/runtime/python.exe interpreter.")
    local(ROOT, ".setup")
    with app_lock(ROOT):
        print("Checking the offline MAMMA and camera files...", flush=True)
        config = check_mamma(read(local(SETUP, "portable-mamma.json")))
        alignment = check_alignment(read(local(SETUP, "portable-alignment.json")))
        print("Testing MAMMA CUDA kernels and installed packages...", flush=True)
        report = run_probe(config["python"], "--probe-mamma")
        print("Testing camera support in the FlowHMR runtime...", flush=True)
        camera_report = run_probe(base_py, "--probe-camera")

        # Configure in a private staging directory. Do not expose a live
        # pointer until all device, source, import and package checks pass.
        with tempfile.TemporaryDirectory(dir=SETUP, prefix="portable_mamma-") as tmp:
            mamma_runtime.configure(config["python"], config["engine"], root=tmp,
                                    managed_id=config["managed_id"])
            candidate = read(Path(tmp) / ".setup/mamma-runtime.json")
            if candidate != config:
                raise RuntimeError("MAMMA registration changed during verification.")
        if check_alignment(alignment) != alignment:
            raise RuntimeError("The camera runtime changed during verification.")
        atomic_json(SETUP / "pear-alignment.json", alignment)
        if camera.configuration() != ROOT / alignment["folder"]:
            raise RuntimeError("A different camera runtime is active in this folder.")
        report.update(runtime_id=config["managed_id"], cuda_arch=".".join(map(str, ARCH)),
                      camera_alignment=camera_report)
        atomic_json(SETUP / "mamma-install-report.json", report)
        atomic_json(SETUP / "mamma-runtime.json", candidate)
        print(f"MAMMA and camera support verified on {report['gpu']}.", flush=True)


def main():
    os.environ.update(RGB_MOCAP_DATA=str(ROOT), HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      NO_ALBUMENTATIONS_UPDATE="1")
    if len(sys.argv) == 1:
        initialize()
    elif sys.argv[1:] == ["--probe-mamma"]:
        print(json.dumps(probe_mamma()), flush=True)
    elif sys.argv[1:] == ["--probe-camera"]:
        print(json.dumps(probe_alignment()), flush=True)
    else:
        raise ValueError("Run portable_mamma.py without arguments.")


if __name__ == "__main__":
    try:
        main()
    except UnsupportedGPU as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2)
    except Exception as error:
        print(f"MAMMA offline verification failed: {error}", file=sys.stderr)
        raise SystemExit(1)

