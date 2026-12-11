"""transformers 5.x pin of the workshop's carried ZoeDepth module: its image processor stays on PIL.

No weights: the model is stubbed and the processor loads the checkpoint's own preprocessor_config.json.
Needs transformers 5 (the workshop's lock); skipped elsewhere, CI included."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
if int(transformers.__version__.split(".", 1)[0]) < 5:
    pytest.skip("the workshop lock is transformers 5.20.2", allow_module_level=True)

CARRIED = Path(__file__).resolve().parents[1] / "tools" / "depth_workshop" / "carried" / "zoe_reference.py"
# Intel/zoedepth-nyu-kitti@f364d4c, preprocessor_config.json
PREPROCESSOR = {
    "do_normalize": True,
    "do_pad": True,
    "do_rescale": True,
    "do_resize": True,
    "ensure_multiple_of": 32,
    "image_mean": [0.5, 0.5, 0.5],
    "image_processor_type": "ZoeDepthImageProcessor",
    "image_std": [0.5, 0.5, 0.5],
    "keep_aspect_ratio": True,
    "resample": 2,
    "rescale_factor": 0.00392156862745098,
    "size": {"height": 384, "width": 512},
}


class _Model(torch.nn.Module):
    """Returns the red channel as the prediction, so the runner's whole processor path runs."""

    def forward(self, pixel_values):
        return type("Output", (), {"predicted_depth": pixel_values[:, 0] + 2.0})()


@pytest.fixture
def pipe(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("carried_zoe_reference", CARRIED)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(__import__("sys").modules, spec.name, module)
    spec.loader.exec_module(module)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(PREPROCESSOR), encoding="utf-8")
    (tmp_path / module.MANIFEST_NAME).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(module, "stage_missing_files", lambda *a, **k: [])
    monkeypatch.setattr(module, "verify_snapshot", lambda root: {})
    monkeypatch.setattr(
        transformers.ZoeDepthForDepthEstimation, "from_pretrained", classmethod(lambda cls, *a, **k: _Model())
    )
    return module.ZoeDepthMetricPipeline.from_pretrained(device="cpu", weights_dir=tmp_path)


def _pixels_4_57_6(image):
    """4.57.6's numpy steps: rescale, reflect pad, bilinear resize (align_corners), normalise."""
    x = (np.asarray(image).astype(np.float64) * PREPROCESSOR["rescale_factor"]).astype(np.float32)
    pads = [int(np.sqrt(side / 2) * 3) for side in x.shape[:2]]
    x = np.pad(x, ((pads[0],) * 2, (pads[1],) * 2, (0, 0)), mode="reflect")
    scales = (384 / x.shape[0], 512 / x.shape[1])
    scale = scales[1] if abs(1 - scales[1]) < abs(1 - scales[0]) else scales[0]
    size = [int(np.round(scale * side / 32) * 32) for side in x.shape[:2]]
    chw = torch.from_numpy(x).permute(2, 0, 1)[None]
    chw = torch.nn.functional.interpolate(chw, size, mode="bilinear", align_corners=True)[0].numpy()
    return (chw - np.float32(0.5)) / np.float32(0.5)


def test_the_carried_module_loads_the_pil_processor(pipe):
    assert type(pipe.processor).__name__ == "ZoeDepthImageProcessorPil"


@pytest.mark.parametrize("size", [(320, 240), (150, 250)])
def test_pixel_values_equal_the_4_57_6_steps(pipe, size):
    grey = np.random.default_rng(0).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    image = Image.fromarray(grey)
    pixels = pipe.processor(images=image, return_tensors="pt")["pixel_values"][0].numpy()
    assert np.array_equal(pixels, _pixels_4_57_6(image))


@pytest.mark.parametrize("flip", [False, True])
def test_predict_returns_the_source_size(pipe, flip):
    image = Image.fromarray(np.full((240, 320, 3), 90, dtype=np.uint8))
    assert pipe.predict(image, flip_augmentation=flip)["depth"].shape == (240, 320)
