"""Regression cases for CUDA source builds; no GPU or third-party models needed."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

from installer.verify_mamma import within
from tools.mamma_cuda_arch import NATIVES, RTX_TARGETS, check_sass, sass_targets, targets


def fatbin(arches, magic=b"\x7fELF", kind=2):
    entries = bytearray()
    for arch in arches:
        hdr = bytearray(96)
        struct.pack_into("<HHIQ", hdr, 0, kind, 0x101, 96, 64)
        struct.pack_into("<I", hdr, 28, arch)
        elf = bytearray(64)
        elf[:6] = magic + b"\x02\x01"
        struct.pack_into("<H", elf, 18, 190)
        entries.extend(hdr + elf)
    return struct.pack("<IHHQ", 0xBA55ED50, 1, 16, len(entries)) + entries


class CudaBuildTests(unittest.TestCase):
    def test_device_vs_opt_in(self):
        for cap in RTX_TARGETS:
            self.assertEqual(targets(cap), (cap,))
            self.assertEqual(targets(cap, "rtx30-40-50"), RTX_TARGETS)
        self.assertEqual(targets("7.5"), ("7.5",))

    def test_dont_promise_other_arch_or_interpret_arch_list(self):
        for cap in ("8.0", "7.5", "10.0", "8.9+PTX", "8.6;8.9", "8.6\n"):
            with self.assertRaises(ValueError):
                targets(cap, "rtx30-40-50")

    def test_no_ptx_or_text_substitutes_for_cubin(self):
        self.assertEqual(sass_targets(b"sm_86 sm_89 sm_120"), set())
        self.assertEqual(sass_targets(fatbin([86], kind=1)), set())
        self.assertEqual(sass_targets(fatbin([86], magic=b"fake")), set())
        self.assertEqual(sass_targets(fatbin([86, 89])[:-1]), set())
        self.assertEqual(sass_targets(b"MZ" + fatbin([86]) + fatbin([89, 120])), {86, 89, 120})

    def test_one_missing_cubin_in_one_of_three_is_a_hard_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in NATIVES:
                path = Path(tmp, name)
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(fatbin([86, 89, 120]))
            self.assertEqual(tuple(check_sass(tmp, RTX_TARGETS)), NATIVES)
            path.write_bytes(fatbin([86, 120]))
            with self.assertRaisesRegex(RuntimeError, r"solid_angles.*89"):
                check_sass(tmp, RTX_TARGETS)
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                check_sass(tmp, RTX_TARGETS)

    def test_machine_nan_must_not_pass_numerical_acceptance(self):
        for value in (float("nan"), float("inf"), -0.01, 2.01e-6):
            self.assertFalse(within(value, 2e-6))
        for value in (0, 2e-6):
            self.assertTrue(within(value, 2e-6))

    def test_stock_cuda_gate_remains_closed_on_unsupported_hardware(self):
        from tools.portable_mamma import UnsupportedGPU, cuda_device
        torch = Mock()
        torch.cuda.is_available.return_value = True
        with patch.dict(sys.modules, torch=torch):
            for cap in ((8, 6), (8, 9)):
                torch.cuda.get_device_capability.return_value = cap
                with self.assertRaisesRegex(UnsupportedGPU, "Setup_MAMMA.cmd"):
                    cuda_device()
            torch.cuda.get_device_capability.return_value = (12, 0)
            self.assertIs(cuda_device(), torch)

    @unittest.skipUnless(sys.platform == "win32", "isolated Windows installer")
    def test_source_installer_propagates_multi_profile_and_binds_only_after_two_probes(self):
        # Exercise the actual installer, without running a compiler/driver in CI.
        # The independent cross-build checks the real NVCC binaries.
        from contextlib import ExitStack
        from types import SimpleNamespace
        from installer import engine
        from mocap import mamma_runtime
        from tools import setup_mamma as setup
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            (root/"installer").mkdir()
            (root/".setup/bootstrap-git").mkdir(parents=True)
            helper = root/".setup/bootstrap-git/uv.exe"
            helper.touch()
            lock = dict(uv_sha256=engine.sha(helper), python="3.11.17", packages=[],
                        sources={name: {"commit": "test"} for name in ("mamma", "sam2", "sdf")})
            (root/"installer/mamma-runtime-lock.json").write_text(json.dumps(lock))
            home = root/"test-python"; home.mkdir()
            (home/"python.exe").touch()
            stack.enter_context(patch.object(setup, "ROOT", root))
            stack.enter_context(patch.object(setup, "identity", return_value="ab"*32))
            stack.enter_context(patch.object(setup, "compiler", return_value=(root/"cuda",root/"vcvars64.bat")))
            stack.enter_context(patch.object(engine, "python_home", return_value=home))
            stack.enter_context(patch.object(setup.shutil, "disk_usage", return_value=SimpleNamespace(free=20*1024**3)))
            stack.enter_context(patch.object(setup, "download", return_value=root/"seed"))
            stack.enter_context(patch.object(setup, "extract_source",
                                            side_effect=lambda a,s,d: d.mkdir(parents=True,exist_ok=True)))
            stack.enter_context(patch.object(setup, "adapt_engine"))
            stack.enter_context(patch.object(setup, "adapt_sdf"))
            stack.enter_context(patch.object(setup.subprocess,"run", return_value=SimpleNamespace(stdout="8.6")))
            actions = []
            def run(args, cwd, cancel, log):
                if str(args[-1]).endswith("build-native.cmd"):
                    script = Path(args[-1]); command = script.read_text(encoding="utf-8")
                    self.assertIn('set "TORCH_CUDA_ARCH_LIST=8.6;8.9;12.0"', command)
                    self.assertIn('SAM2_BUILD_ALLOW_ERRORS=0', command)
                    for name in NATIVES:
                        module = script.parent/"Lib/site-packages"/name
                        module.parent.mkdir(parents=True,exist_ok=True)
                        module.write_bytes(fatbin([86,89,120]))
                    actions.append("compile")
            stack.enter_context(patch.object(setup,"run_step",side_effect=run))
            def verify(dest, lock):
                actions.append("probe:" + dest.parent.name)
                return {"cuda_device_arch":"8.6"}
            stack.enter_context(patch.object(setup,"verify",side_effect=verify))
            register=stack.enter_context(patch.object(mamma_runtime,"configure",side_effect=lambda *a,**kw: actions.append("bind")))
            report=setup.setup(SimpleNamespace(cuda_profile="rtx30-40-50"))
            self.assertEqual(actions,["compile","probe:mamma-staging","probe:runtime_mamma","bind"])
            self.assertEqual(report["cuda_arch"],"8.6")
            self.assertEqual(report["built_cuda_arches"],list(RTX_TARGETS))
            self.assertEqual(register.call_args.kwargs["verified_arch"],"8.6")
            self.assertEqual(len(report["native_sass"]),3)

    @unittest.skipUnless(sys.platform == "win32", "Windows user-facing command")
    def test_user_cmd_accepts_only_named_profile_and_cli_is_reachable(self):
        import os
        root=Path(__file__).resolve().parents[1]
        bad=subprocess.run([os.environ["COMSPEC"],"/d","/c","Setup_MAMMA.cmd --invalid"],
                           cwd=root,capture_output=True,timeout=10)
        self.assertEqual(bad.returncode,2)
        args=subprocess.run([sys.executable,"-I","-B",str(root/"tools/setup_mamma.py"),"--help"],
                            cwd=root,capture_output=True,timeout=15,check=True)
        self.assertIn(b"--cuda-profile {device,rtx30-40-50}",args.stdout)

    def test_registration_must_match_tested_gpu_before_write(self):
        from mocap import mamma_runtime as m
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in m.ENGINE_FILES:
                p = root/"engine"/name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.touch()
            current = dict(python=[3,11,17], packages=m.PACKAGES, cuda=True, compute_capability=[8,9])
            probe = subprocess.CompletedProcess([], 0, json.dumps(current), "")
            with patch.object(m.subprocess, "run", return_value=probe):
                with self.assertRaisesRegex(ValueError, "changed after verification"):
                    m.configure(root/"python.exe", root/"engine", root=root, managed_id="t", verified_arch="8.6")
                self.assertFalse((root/".setup/mamma-runtime.json").exists())
                m.configure(root/"python.exe", root/"engine", root=root, managed_id="t", verified_arch="8.9")
                self.assertEqual(json.loads((root/".setup/mamma-runtime.json").read_text())["compute_capability"], [8,9])


if __name__ == "__main__":
    unittest.main()
