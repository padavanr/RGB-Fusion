"""Diagnostic regressions: no GPU, driver probe or model download in unit tests."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from mocap import accelerator_probe as probe


def node(provider, op="MatMul"):
    return {"cat":"Node", "name":op+"_kernel_time", "args":{"provider":provider,"op_name":op}}


class ProbeTests(unittest.TestCase):
    def test_device_vendor_uses_pci_not_marketing_name(self):
        for pci, expected in (("PCI\\VEN_1002&DEV_73BF", "AMD"), ("PCI\\VEN_8086&DEV_56A0", "Intel"),
                              ("pci\\ven_10de&dev_1234", "NVIDIA"), ("ROOT\\NVIDIA", "unknown"),
                              ("PCI\\VEN_9000&DEV_1234", "unknown")):
            self.assertEqual(probe.gpu_vendor(pci), expected)

    def test_registered_provider_without_any_kernel_not_a_pass(self):
        self.assertFalse(probe.profile_audit([], "DmlExecutionProvider")["only_requested_provider_executed"])

    def test_fallback_is_not_a_pass(self):
        rows = [node("DmlExecutionProvider"), node(probe.CPU,"Add")]
        result = probe.profile_audit(rows,"DmlExecutionProvider")
        self.assertEqual(result["node_providers"], {"DmlExecutionProvider":1,probe.CPU:1})
        self.assertFalse(result["only_requested_provider_executed"])

    def test_unattributed_kernel_cannot_be_pass(self):
        rows = [node(probe.CPU), {"cat":"Node","name":"unknown_kernel_time","args":{}}]
        self.assertFalse(probe.profile_audit(rows,probe.CPU)["only_requested_provider_executed"])

    def test_provider_not_installed_avoids_session_creation(self):
        ort = Mock()
        ort.get_available_providers.return_value = [probe.CPU]
        with self.assertRaisesRegex(ValueError, "not registered"):
            probe._session_check(ort,"directml",b"model",Mock())
        ort.InferenceSession.assert_not_called()

    def test_cpu_implicit_substitution_is_rejected_before_run(self):
        ort = Mock()
        ort.get_available_providers.return_value = ["DmlExecutionProvider",probe.CPU]
        ort.InferenceSession.return_value.get_providers.return_value = [probe.CPU]
        execute = Mock()
        with self.assertRaisesRegex(RuntimeError, "session uses"):
            probe._session_check(ort,"directml",b"model",execute)
        execute.assert_not_called()
        config = ort.SessionOptions.return_value
        config.add_session_config_entry.assert_called_once_with("session.disable_cpu_ep_fallback","1")
        self.assertFalse(config.enable_mem_pattern)

    def test_actual_execution_trace_required_for_success(self):
        ort = Mock()
        ort.get_available_providers.return_value = ["DmlExecutionProvider",probe.CPU]
        sess = ort.InferenceSession.return_value
        sess.get_providers.return_value = ["DmlExecutionProvider",probe.CPU]
        # Even if the session advertises DML and receives a valid output,
        # only a trace reporting DML kernels and no CPU compute passes.
        def trace():
            filename = Path(ort.SessionOptions.return_value.profile_file_prefix + ".json")
            filename.write_text(json.dumps(events),"utf-8")
            return str(filename)
        sess.end_profiling.side_effect = trace
        events = [node(probe.CPU)]
        with self.assertRaisesRegex(RuntimeError, "did not exclusively"):
            probe._session_check(ort,"directml",b"model",lambda _:{"shape":[2,2]})
        events = [node("DmlExecutionProvider")]
        result = probe._session_check(ort,"directml",b"model",lambda _:{"shape":[2,2]})
        self.assertTrue(result["only_requested_provider_executed"])
        self.assertEqual(result["node_providers"],{"DmlExecutionProvider":1})

    def test_explicit_dml_adapter_index_no_wmi_inference(self):
        ort=Mock()
        ort.get_available_providers.return_value=["DmlExecutionProvider",probe.CPU]
        ort.InferenceSession.return_value.get_providers.return_value=[probe.CPU]
        with self.assertRaises(RuntimeError):
            probe._session_check(ort,"directml",b"model",Mock(),device_index=2)
        self.assertEqual(ort.InferenceSession.call_args.kwargs["providers"],
                         [("DmlExecutionProvider",{"device_id":"2"})])
        with self.assertRaises(ValueError):
            probe._session_check(ort,"cpu",b"model",Mock(),device_index=1)
        self.assertEqual(probe.PROVIDERS["directml"][1]["device_id"],"0")

    def test_no_accelerator_without_explicit_opt_in(self):
        with patch.object(probe,"inventory") as inventory:
            with self.assertRaises(SystemExit) as exc:
                probe.main(["--provider","directml"])
            self.assertEqual(exc.exception.code,2)
            inventory.assert_not_called()

    def test_yolox_hash_and_size_must_match_before_loading(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/"other.onnx";p.write_bytes(b"abc")
            with self.assertRaisesRegex(ValueError, "pinned"):
                probe.verified_yolox(p)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); p=root/"wrong.onnx";p.write_bytes(b"abc")
            (root/"installer").mkdir()
            (root/"installer/gemx-models.json").write_text(json.dumps({"models":[{
                "key":"gemx_detector", "minimum_bytes":3, "expected_sha256":"0"*64}]}))
            with patch.object(probe,"ROOT",root):
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    probe.verified_yolox(p)

    def test_pinned_model_stream_hash_works_without_python311_file_digest(self):
        import hashlib
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); p=root/"test.onnx"
            content=b"a"*(1024*1024)+b"tail"
            p.write_bytes(content)
            wanted=hashlib.sha256(content).hexdigest()
            (root/"installer").mkdir()
            (root/"installer/gemx-models.json").write_text(json.dumps({"models":[{
                "key":"gemx_detector","minimum_bytes":len(content),"expected_sha256":wanted}]}))
            with patch.object(probe,"ROOT",root):
                self.assertEqual(probe.verified_yolox(p),(p.resolve(),wanted))

    def test_torch_build_flags_are_not_gpu_execution(self):
        torch = SimpleNamespace(__version__="2.10.0+cu128", version=SimpleNamespace(cuda="12.8",hip=None),
                                _C=SimpleNamespace(_xpu_getDeviceCount=Mock()))
        with patch.object(probe,"import_module",return_value=torch):
            observed = probe.torch_build_inventory()
        self.assertTrue(observed["xpu_binding_present"])
        self.assertFalse(observed["device_availability_queried"])
        self.assertFalse(observed["compute_tested"])
        torch._C._xpu_getDeviceCount.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("onnxruntime") and importlib.util.find_spec("numpy"),
                         "Optional existing ONNX Runtime not installed in this interpreter")
    def test_live_known_answer_three_cpu_ops(self):
        import onnxruntime as ort
        result = probe.probe_known_answer(ort,"cpu")
        self.assertEqual(result["max_abs_error"],0.)
        self.assertEqual(result["operators"],{"MatMul":1,"Add":1,"Relu":1})
        self.assertEqual(result["node_providers"],{probe.CPU:3})


    @unittest.skipUnless(importlib.util.find_spec("onnxruntime") and importlib.util.find_spec("numpy"),
                         "Optional existing ONNX Runtime not installed")
    def test_registered_dml_does_not_make_cpu_trace_a_dml_pass(self):
        # A DirectML wheel also supports CPU. This uses the real Windows wheel
        # and a CPU-only session: it never initializes DML or any GPU device.
        import onnxruntime as ort
        import numpy as np
        dml = "DmlExecutionProvider"
        if dml not in ort.get_available_providers():
            self.skipTest("DirectML wheel is not present in this interpreter")
        with tempfile.TemporaryDirectory() as td:
            opts = ort.SessionOptions()
            opts.enable_profiling = True
            opts.profile_file_prefix = str(Path(td)/"trace")
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            opts.intra_op_num_threads = 2
            sess = ort.InferenceSession(probe.known_answer_model(),sess_options=opts,
                                        providers=[probe.CPU])
            sess.disable_fallback()
            identity = np.eye(2,dtype=np.float32)
            sess.run(None,{"A":identity,"B":identity,"C":identity})
            rows = json.loads(Path(sess.end_profiling()).read_text())
            self.assertTrue(probe.profile_audit(rows,probe.CPU)["only_requested_provider_executed"])
            self.assertFalse(probe.profile_audit(rows,dml)["only_requested_provider_executed"])


if __name__ == "__main__":
    unittest.main()
