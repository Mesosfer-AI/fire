"""CPU checks for CUDA dispatch. Run check_scaler.py for numeric parity on T4."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import dynamic_scaler


class ScalerDispatchTest(unittest.TestCase):
    def test_legacy_switch_works_after_kernel_is_cached(self):
        lib = SimpleNamespace(unscale=SimpleNamespace(), unscale_fused=SimpleNamespace())
        fire = SimpleNamespace(empty=lambda *args, **kw: None, int32="int32")
        model = SimpleNamespace(parameters=lambda: [])
        dynamic_scaler._kernel.cache_clear()
        self.addCleanup(dynamic_scaler._kernel.cache_clear)
        with patch.dict("sys.modules", fire=fire), patch.dict(os.environ), \
                patch("dynamic_scaler.subprocess.run"), patch("dynamic_scaler.ct.CDLL", return_value=lib):
            os.environ.pop("FIRE_SCALER_LEGACY", None)
            self.assertIs(dynamic_scaler.DynamicScaler(model)._unscale, lib.unscale_fused)
            os.environ["FIRE_SCALER_LEGACY"] = "1"
            self.assertIs(dynamic_scaler.DynamicScaler(model)._unscale, lib.unscale)
