"""CUDA static-architecture diagnostics cannot certify motion inference."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch, Mock

from mocap import accelerator_probe as probe


class CudaArchitectureTests(unittest.TestCase):
    def test_sass_same_major_forward_minor_only(self):
        for target in ("5.0","5.2","8.6","8.9"):
            r=probe.declared_cuda_coverage("sm_50 sm_86",target)
            self.assertEqual(r["status"],"declared_sass_match")
            self.assertFalse(r["full_body_or_fingers_tested"])
        for target in ("6.1","8.0","12.0"):
            self.assertEqual(probe.declared_cuda_coverage("sm_50 sm_86",target)["status"],
                             "no_declared_generic_target")
        self.assertEqual(probe.declared_cuda_coverage("sm_61","6.0")["status"],"no_declared_generic_target")

    def test_ptx_only_forward_not_downward(self):
        self.assertEqual(probe.declared_cuda_coverage("compute_75","8.9")["status"],
                         "declared_forward_ptx_candidate")
        self.assertEqual(probe.declared_cuda_coverage("compute_75","12.0")["status"],
                         "declared_forward_ptx_candidate")
        self.assertEqual(probe.declared_cuda_coverage("compute_75","7.0")["status"],
                         "no_declared_generic_target")

    def test_suffix_architecture_is_not_generic(self):
        self.assertEqual(probe.declared_cuda_coverage("sm_90a compute_100f","12.0")["status"],"unknown")

    def test_no_flag_does_not_promise_or_mark_hardware_failure(self):
        self.assertEqual(probe.declared_cuda_coverage(None,"8.6")["status"],"unknown")
        with self.assertRaises(ValueError):
            probe.declared_cuda_coverage("sm_50","5.2;8.6")

    def test_torch_inventory_reads_flags_without_device_queries(self):
        arch=Mock(return_value="sm_50 sm_60 sm_86")
        illegal=Mock(side_effect=AssertionError("GPU query forbidden"))
        t=SimpleNamespace(__version__="2.7.1+cu128",version=SimpleNamespace(cuda="12.8",hip=None),
                          cuda=SimpleNamespace(is_available=illegal,get_arch_list=illegal),
                          _C=SimpleNamespace(_cuda_getArchFlags=arch))
        with patch.object(probe,"import_module",return_value=t):
            r=probe.torch_build_inventory()
        arch.assert_called_once_with();illegal.assert_not_called()
        matrix={v["target"]:v for v in r["cuda_reference_target_matrix"]}
        self.assertEqual(matrix["5.2"]["status"],"declared_sass_match")
        self.assertEqual(matrix["8.9"]["status"],"declared_sass_match")
        self.assertEqual(matrix["12.0"]["status"],"no_declared_generic_target")
        self.assertFalse(matrix["7.5"]["native_bf16_architecture_candidate"])
        self.assertTrue(matrix["8.6"]["native_bf16_architecture_candidate"])
        self.assertFalse(r["device_availability_queried"])


if __name__=="__main__":
    unittest.main()
