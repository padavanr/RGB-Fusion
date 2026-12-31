"""Read-only hardware inventory and strict opt-in ONNX provider diagnostics.

No packages, models or drivers are installed. By default no inference runs.
Use an existing interpreter that contains ONNX Runtime (e.g. GEM-X).
    python accelerator_probe.py --provider cpu
    python accelerator_probe.py --provider cpu --yolox PATH_TO_PINNED_MODEL
Alternative providers are never automatically selected: explicitly request
--provider directml/openvino-gpu/cuda/rocm AND --allow-accelerator, on an idle
machine. OpenVINO CPU is a CPU target. The tests do not certify GPU hardware
identity, full-body reconstruction, quality or real-time performance.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from importlib import import_module, metadata
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

CPU = "CPUExecutionProvider"
PROVIDERS = {
    "cpu": (CPU, {}),
    "directml": ("DmlExecutionProvider", {"device_id": "0"}),
    "openvino-cpu": ("OpenVINOExecutionProvider", {"device_type": "CPU"}),
    "openvino-gpu": ("OpenVINOExecutionProvider", {"device_type": "GPU",
        "load_config": '{"GPU":{"EXECUTION_MODE_HINT":"ACCURACY"}}'}),
    "cuda": ("CUDAExecutionProvider", {"device_id": "0"}),
    "rocm": ("ROCMExecutionProvider", {"device_id": "0"}),
}
ACCELERATOR_TARGETS = {"directml", "openvino-gpu", "cuda", "rocm"}
PCI_VENDORS = {"10DE": "NVIDIA", "1002": "AMD", "8086": "Intel"}
PACKAGES = (
    "onnxruntime", "onnxruntime-gpu", "onnxruntime-directml", "onnxruntime-openvino",
    "onnxruntime-ep-openvino",
    "openvino", "torch", "torch-directml", "intel-extension-for-pytorch",
)
ROOT = Path(__file__).resolve().parents[1]


def gpu_vendor(pnp):
    # Do not infer the vendor from the WMI friendly name.
    match = re.match(r"PCI\\VEN_([0-9A-F]{4})(?:&|$)", str(pnp).upper())
    return PCI_VENDORS.get(match.group(1), "unknown") if match else "unknown"


def windows_adapters():
    if sys.platform != "win32":
        return {"queried": False, "adapters": [], "reason": "Windows WMI is unavailable"}
    # Win32_VideoController AdapterRAM has a 32-bit limitation; never use it
    # to select a device or claim VRAM. PNP identity is not a GPU execution test.
    command = ("$ErrorActionPreference='Stop'; "
               "[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false); "
               "ConvertTo-Json -InputObject @(Get-CimInstance Win32_VideoController | "
               "Select-Object Name,PNPDeviceID,DriverVersion,Status,ConfigManagerErrorCode) -Compress")
    try:
        completed = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
            capture_output=True, encoding="utf-8-sig", errors="replace", timeout=15, check=True,
            creationflags=0x08000000,
        )
        rows = json.loads(completed.stdout)
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError("Invalid WMI video-controller inventory.")
        return {"queried": True, "adapters": [{
            "name": row.get("Name"), "vendor": gpu_vendor(row.get("PNPDeviceID")),
            "driver": row.get("DriverVersion"), "status": row.get("Status"),
            "config_manager_error": row.get("ConfigManagerErrorCode"),
        } for row in rows]}
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        return {"queried": False, "adapters": [], "reason": str(error)}


def inventory():
    packages = {}
    for package in PACKAGES:
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            packages[package] = None
    discovered = {
        "adapters": windows_adapters(), "python": sys.version.split()[0], "packages": packages,
        "ort": {"loaded": False, "registered_providers": []},
        "xpu_execution_tested": False, "body_capture_tested": False,
    }
    try:
        ort = import_module("onnxruntime")
        discovered["ort"] = {"loaded": True, "version": ort.__version__,
                             "registered_providers": list(ort.get_available_providers())}
    except (ImportError, OSError, RuntimeError) as error:
        discovered["ort"]["reason"] = str(error)
    return discovered


def _varint(value):
    out = bytearray()
    while value > 127:
        out.append((value & 127) | 128)
        value >>= 7
    out.append(value)
    return bytes(out)


def _number(field, value):
    return _varint(field << 3) + _varint(value)


def _data(field, payload):
    if isinstance(payload, str):
        payload = payload.encode("utf-8")
    return _varint((field << 3) | 2) + _varint(len(payload)) + payload


def known_answer_model():
    """Tiny IR8 / opset13 ONNX graph with runtime inputs, no onnx package needed.

    Y = Relu(A @ B + C); dynamic values prevent folding the three operators.
    """
    def value_info(name):
        dims = _data(1, _number(1, 2)) * 2
        tensor = _number(1, 1) + _data(2, dims)  # float tensor, [2,2]
        return _data(1, name) + _data(2, _data(1, tensor))

    def node(op, inputs, output):
        return (b"".join(_data(1, name) for name in inputs) + _data(2, output)
                + _data(3, op) + _data(4, op))

    graph = b"".join(_data(1, n) for n in [
        node("MatMul", ("A", "B"), "M"),
        node("Add", ("M", "C"), "S"),
        node("Relu", ("S",), "Y"),
    ])
    graph += _data(2, "fusion_probe")
    graph += b"".join(_data(11, value_info(name)) for name in ("A", "B", "C"))
    graph += _data(12, value_info("Y"))
    return _number(1, 8) + _data(2, "RGB Fusion probe") + _data(7, graph) + _data(8, _number(2, 13))


def profile_audit(rows, provider):
    # ORT's provider list only registers candidates. Actual per-node provider
    # assignment comes from a successfully completed Run() profile.
    if not isinstance(rows, list):
        raise ValueError("Invalid ORT profile")
    counts, ops = Counter(), Counter()
    unknown = 0
    for event in rows:
        if not isinstance(event, dict) or event.get("cat") != "Node" or not str(event.get("name", "")).endswith("_kernel_time"):
            continue
        args = event.get("args")
        if not isinstance(args, dict) or not args.get("provider"):
            unknown += 1
            continue
        counts[args["provider"]] += 1
        ops[args.get("op_name", "unknown")] += 1
    verified = bool(counts[provider]) and len(counts) == 1 and not unknown
    return {"node_providers": dict(counts), "operators": dict(ops),
            "unknown_provider_events": unknown, "only_requested_provider_executed": verified}


def _session_check(ort, target, model, feeds_and_validate, *, device_index=None):
    expected, defaults = PROVIDERS[target]
    settings = dict(defaults)
    if device_index is not None:
        if target not in ("directml", "cuda", "rocm") or not isinstance(device_index,int) or not 0 <= device_index <= 31:
            raise ValueError("Invalid explicit provider adapter index")
        settings["device_id"] = str(device_index)
    if expected not in ort.get_available_providers():
        raise ValueError(f"{expected} not registered in this ONNX Runtime build")
    result = {}
    with tempfile.TemporaryDirectory(prefix="rgb-fusion-ep-") as tmp:
        options = ort.SessionOptions()
        options.enable_profiling = True
        options.profile_file_prefix = str(Path(tmp) / "probe")
        options.enable_mem_pattern = False  # Required for DirectML.
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        if expected != CPU:
            options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        # No fusion in the tiny operator probe; the realistic model uses
        # standard graph optimizations. Neither test writes optimized models.
        options.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            if isinstance(model, bytes) else ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
        start = time.monotonic()
        session = ort.InferenceSession(model, sess_options=options,
                                       providers=[(expected, settings)])
        try:
            session.disable_fallback()
            active = list(session.get_providers())
            if not active or active[0] != expected:
                raise RuntimeError(f"Requested {expected}, session uses {active}")
            details = feeds_and_validate(session)
            result = {"session_created": True, "provider": expected, "target_requested": target,
                      "active_providers": active, "requested_provider_options": settings,
                      "output_validated": True, **details}
        finally:
            trace = session.end_profiling()
        if not trace:
            raise RuntimeError("ORT did not return a profiling trace")
        # Profile path is supplied by our session and must remain inside our
        # temp directory; don't read arbitrary path values.
        profile_path = Path(trace).resolve(strict=True)
        if not profile_path.is_relative_to(Path(tmp).resolve()):
            raise RuntimeError("Unexpected ORT profiling path")
        if profile_path.stat().st_size > 64 * 1024**2:
            raise RuntimeError("ORT profiling trace too large")
        audit = profile_audit(json.loads(profile_path.read_text(encoding="utf-8")), expected)
        if not audit["only_requested_provider_executed"]:
            raise RuntimeError(f"Requested provider did not exclusively compute operators: {audit}")
        result.update(audit, elapsed_seconds=round(time.monotonic()-start, 3))
    return result


def probe_known_answer(ort, target, *, device_index=None):
    import numpy as np

    def execute(session):
        a = np.array([[1., 2.], [-3., 4.]], dtype=np.float32)
        b = np.array([[2., -2.], [1., 3.]], dtype=np.float32)
        c = np.array([[-5., 1.], [3., -15.]], dtype=np.float32)
        wanted = np.maximum(0., a @ b + c)
        observed, = session.run(["Y"], {"A": a, "B": b, "C": c})
        if observed.shape != wanted.shape or not np.isfinite(observed).all():
            raise ValueError("Invalid known-answer output")
        if not np.allclose(observed, wanted, rtol=1e-5, atol=1e-5):
            raise ValueError("Known-answer output differs from NumPy")
        return {"max_abs_error": float(np.max(np.abs(wanted-observed))),
                "shape": list(observed.shape), "scope": "synthetic MatMul/Add/ReLU"}
    return _session_check(ort, target, known_answer_model(), execute, device_index=device_index)


def verified_yolox(path):
    path = Path(path).resolve(strict=True)
    manifest = json.loads((ROOT/"installer/gemx-models.json").read_text(encoding="utf-8"))
    row = next(r for r in manifest["models"] if r["key"] == "gemx_detector")
    if path.stat().st_size != row["minimum_bytes"]:
        raise ValueError("Expected the pinned official HumanArt YOLOX ONNX file")
    # hashlib.file_digest was added in Python 3.11; Fusion also ships 3.10.
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    measured = hasher.hexdigest()
    if measured != row["expected_sha256"]:
        raise ValueError("HumanArt YOLOX file hash mismatch")
    return path, measured


def probe_yolox(ort, target, path, *, device_index=None):
    import numpy as np
    path, digest = verified_yolox(path)

    def execute(session):
        # Match the BGR/CHW/F32 detector feed. Blank border-color input only:
        # this validates inference/finite numerical outputs, not detection recall.
        inp, = session.get_inputs()
        if inp.type != "tensor(float)" or list(inp.shape)[1:] != [3, 640, 640]:
            raise RuntimeError(f"Unexpected YOLOX input signature: {inp.type}, {inp.shape}")
        image = np.full((1, 3, 640, 640), 114, dtype=np.float32)
        start = time.monotonic()
        outputs = session.run(None, {inp.name: image})
        if not outputs or any(not np.isfinite(a).all() for a in outputs):
            raise RuntimeError("YOLOX returned missing/non-finite outputs.")
        a = outputs[0]
        if (len(outputs) != 2 or a.ndim != 3 or a.shape[0] != 1 or a.shape[-1] != 5
                or outputs[1].shape != a.shape[:2] or outputs[1].dtype.kind not in "iu"
                or np.any((a[...,4] < 0.) | (a[...,4] > 1.))):
            raise RuntimeError("Unexpected YOLOX primary output shape")
        return {"scope": "HumanArt YOLOX person-detector graph; blank input",
                "model_sha256": digest, "output_shapes": [list(a.shape) for a in outputs],
                "run_seconds": round(time.monotonic()-start, 3)}
    return _session_check(ort, target, str(path), execute, device_index=device_index)


# Architecture metadata is a necessary, not sufficient, condition of a full
# CUDA engine. Vendor suffixes (90a/100f/120a...) are not generic cubins.
CUDA_REFERENCE_TARGETS = ("5.0","5.2","6.1","7.0","7.5","8.6","8.9","12.0")


def declared_cuda_coverage(flags, cc):
    """Match a generic target against a wheel's declared CUDA compiler targets.

    This performs *no* device query. Use only declared wheel targets, not the
    union of every cubin found in a DLL: some architectures have partial
    libraries and cannot run all PyTorch operators. PTX is forward-only and
    depends on the driver/toolkit; it is not proof of runnable kernels.
    """
    if not isinstance(cc,str) or not re.fullmatch(r"[1-9][0-9]?\.[0-9]",cc):
        raise ValueError("Expected numeric CUDA compute capability, e.g. 6.1")
    major,minor=map(int,cc.split("."))
    target=major*10+minor
    entries=set(str(flags or "").split())
    matched=[re.fullmatch(r"(sm|compute)_([1-9][0-9]{1,2})",v) for v in entries]
    sass=sorted({int(m.group(2)) for m in matched if m and m.group(1)=="sm"})
    ptx=sorted({int(m.group(2)) for m in matched if m and m.group(1)=="compute"})
    compatible=[n for n in sass if n//10==major and n%10<=minor]
    forward=[n for n in ptx if n<=target]
    status=("declared_sass_match" if compatible else "declared_forward_ptx_candidate" if forward
            else "no_declared_generic_target" if sass or ptx else "unknown")
    return {"target":cc,"status":status,"compatible_sass":compatible,
            "forward_ptx_candidates":forward,
            "native_bf16_architecture_candidate":major>=8,
            "full_body_or_fingers_tested":False,"gpu_execution_tested":False}


def torch_build_inventory():
    """Inspect installed Torch build features; don't query or initialize devices."""
    try:
        torch = import_module("torch")
        # Reading the DLL's compiled architecture-list constant does not
        # initialize CUDA. Never call get_arch_list(): it queries availability.
        get_flags=getattr(torch._C,"_cuda_getArchFlags",None)
        flags=get_flags() if callable(get_flags) else None
        return {"loaded": True, "version": torch.__version__,
                "cuda_build": getattr(torch.version, "cuda", None),
                "hip_build": getattr(torch.version, "hip", None),
                "declared_cuda_arch_flags":flags,
                "cuda_reference_target_matrix":[declared_cuda_coverage(flags,cc)
                    for cc in CUDA_REFERENCE_TARGETS],
                "xpu_binding_present": hasattr(torch._C, "_xpu_getDeviceCount"),
                "device_availability_queried": False, "compute_tested": False}
    except (ImportError, OSError, RuntimeError) as error:
        return {"loaded": False, "reason": str(error)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=tuple(PROVIDERS))
    parser.add_argument("--torch-build", action="store_true", help="Inspect Torch build flags without running any GPU operation")
    parser.add_argument("--allow-accelerator", action="store_true")
    parser.add_argument("--device-index",type=int,
        help="Explicit DirectML DXGI or CUDA/ROCm adapter index (not WMI order); default 0")
    parser.add_argument("--yolox", type=Path, help="Verify and run the pinned detector ONNX model once")
    args = parser.parse_args(argv)
    if args.device_index is not None and (args.provider not in ("directml","cuda","rocm") or not 0 <= args.device_index <= 31):
        parser.error("--device-index expects 0..31 with directml/cuda/rocm")
    if args.yolox and not args.provider:
        parser.error("--yolox requires an explicit --provider")
    if args.provider in ACCELERATOR_TARGETS and not args.allow_accelerator:
        parser.error("Accelerator probes require --allow-accelerator and explicit consent to compute")
    report = inventory()
    if args.torch_build:
        report["torch_build"] = torch_build_inventory()
    ret = 0
    if args.provider:
        try:
            ort = import_module("onnxruntime")
            report["known_answer"] = probe_known_answer(ort, args.provider, device_index=args.device_index)
            if args.yolox:
                report["yolox"] = probe_yolox(ort, args.provider, args.yolox, device_index=args.device_index)
        except Exception as error:
            report["failure"] = {"target": args.provider, "error": str(error)}
            ret = 1
    report["hardware_compute_identity_verified"] = False
    print(json.dumps(report, indent=2))
    return ret


if __name__ == "__main__":
    raise SystemExit(main())
