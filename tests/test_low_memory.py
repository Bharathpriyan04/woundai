"""Low-memory mode (Render free 512MB) tests: no checkpoint required."""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_low_memory_flag(monkeypatch):
    from deep_learning.inference.surgwound import low_memory_enabled
    monkeypatch.delenv("LOW_MEMORY", raising=False)
    assert low_memory_enabled() is False
    monkeypatch.setenv("LOW_MEMORY", "true")
    assert low_memory_enabled() is True
    monkeypatch.setenv("LOW_MEMORY", "false")
    assert low_memory_enabled() is False


def test_engine_skips_legacy_in_low_memory(tmp_path, monkeypatch):
    monkeypatch.setenv("LOW_MEMORY", "true")
    monkeypatch.setenv("SURGWOUND_CHECKPOINT", str(tmp_path / "missing.pt"))
    from deep_learning.inference.engine import WoundInferenceEngine
    eng = WoundInferenceEngine(tmp_path)
    assert eng.low_memory is True
    assert eng.seg_model is None and eng.attr_model is None
    assert eng.siamese_model is None and eng.is_loaded is False
    # Heavy training-only stacks must not be imported into the server.
    assert "sklearn" not in sys.modules
    assert "torchvision" not in sys.modules


def test_cv2_preprocess_shape(monkeypatch, tmp_path):
    monkeypatch.setenv("LOW_MEMORY", "true")
    monkeypatch.setenv("SURGWOUND_CHECKPOINT", str(tmp_path / "missing.pt"))
    from deep_learning.inference.surgwound import SurgWoundModel
    model = SurgWoundModel(tmp_path)
    rgb = (np.random.rand(480, 640, 3) * 255).astype(np.uint8)
    tensor = model._tensor_cv2(rgb)
    assert tuple(tensor.shape) == (1, 3, 224, 224)


def test_lite_efficientnet_state_dict_keys():
    """Pure-torch EfficientNet-B0 must keep torchvision's state_dict keys."""
    from deep_learning.inference.surgwound import SurgWoundNet
    keys = set(SurgWoundNet().state_dict())
    assert "features.0.0.weight" in keys
    assert "features.1.0.block.1.fc1.weight" in keys
    assert "features.8.0.weight" in keys
    assert "heads.urgency.weight" in keys
    assert os.environ.get("LOW_MEMORY") in (None, "true", "false")
