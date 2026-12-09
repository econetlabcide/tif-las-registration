"""The override launcher of scripts/param_sweep.py changes a default argument in memory and nothing else."""
import importlib.util
import os

import pytest

_PATH = os.path.join(os.path.dirname(__file__), "..", "scripts", "_run_pipeline_override.py")
_spec = importlib.util.spec_from_file_location("_run_pipeline_override", _PATH)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)


def test_set_default_changes_only_the_named_parameter():
    def f(a, b=1, min_component_area_px=30, c=2.5, *, k=7):
        return (a, b, min_component_area_px, c, k)

    _mod.set_default(f, "min_component_area_px", 100)
    assert f(0) == (0, 1, 100, 2.5, 7)
    assert f(0, min_component_area_px=5) == (0, 1, 5, 2.5, 7)


def test_set_default_rejects_parameters_without_default():
    def f(a, b=1):
        return a, b

    with pytest.raises(ValueError):
        _mod.set_default(f, "a", 3)
    with pytest.raises(ValueError):
        _mod.set_default(f, "zzz", 3)


def test_patch_orb_nfeatures_only_changes_the_orb_keypoint_cap():
    import types

    cv2 = pytest.importorskip("cv2")
    fm = types.SimpleNamespace(_HAS_AKAZE=False, _make_detector=lambda name, akaze_threshold=0.001: None)
    _mod.patch_orb_nfeatures(fm, 1234)
    det = fm._make_detector("orb")
    assert det.getMaxFeatures() == 1234
    assert det.getFastThreshold() == 10 and det.getEdgeThreshold() == 15
