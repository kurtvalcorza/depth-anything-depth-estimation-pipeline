"""transformers 4.57.6 -> 5.x pin: the image processor stays on the PIL backend 4.57.6 used.

Under 5.20.2 ``DPTImageProcessor`` is the torchvision backend; on the pinned snapshot its pixel_values
differ from 4.57.6's by up to 0.0175 (normalised units) and the predicted depth by up to 0.012.
``DPTImageProcessorPil`` (the 5.x auto loader's ``backend="pil"``) reproduces 4.57.6 bit for bit. These
tests need transformers and only the tracked config files of the snapshot (no weights)."""

from __future__ import annotations

import pytest

from depth_anything_depth_estimation_pipeline import DEFAULT_WEIGHTS_DIR
from depth_anything_depth_estimation_pipeline import pipeline as pl

transformers = pytest.importorskip("transformers")
TRANSFORMERS_5 = int(transformers.__version__.split(".", 1)[0]) >= 5


def test_the_loaded_image_processor_is_the_pil_backend():
    processor = pl.load_image_processor(DEFAULT_WEIGHTS_DIR, local_files_only=True)
    expected = "DPTImageProcessorPil" if TRANSFORMERS_5 else "DPTImageProcessor"
    assert type(processor).__name__ == expected


@pytest.mark.skipif(not TRANSFORMERS_5, reason="transformers 4.x has only the PIL image processor")
def test_load_image_processor_refuses_a_non_pil_backend(monkeypatch):
    from transformers import AutoImageProcessor, DPTImageProcessor

    monkeypatch.setattr(
        AutoImageProcessor,
        "from_pretrained",
        classmethod(lambda cls, location, **kwargs: DPTImageProcessor()),
    )
    with pytest.raises(RuntimeError, match="DPTImageProcessorPil"):
        pl.load_image_processor(DEFAULT_WEIGHTS_DIR, local_files_only=True)


def test_from_pretrained_loads_the_processor_through_the_pin(monkeypatch, tmp_path):
    """Every load goes through load_image_processor (stubbed here, so no weights are needed)."""
    calls = []

    class Stop(Exception):
        pass

    def fake(location, **kwargs):
        calls.append((str(location), kwargs))
        raise Stop

    monkeypatch.setattr(pl, "load_image_processor", fake)
    monkeypatch.setattr(pl, "stage_missing_files", lambda root, allow_download: None)
    monkeypatch.setattr(pl, "verify_snapshot", lambda root: {})
    with pytest.raises(Stop):
        pl.DepthAnythingPipeline.from_pretrained(device="cpu", weights_dir=DEFAULT_WEIGHTS_DIR)
    assert calls == [(str(DEFAULT_WEIGHTS_DIR), {"revision": pl.MODEL_REVISION, "trust_remote_code": False,
                                                 "local_files_only": True})]
