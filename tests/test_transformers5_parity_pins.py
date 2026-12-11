"""transformers 4.57.6 -> 5.x pin: the image processor stays on the PIL backend 4.57.6 used.

Under 5.20.2 ``DPTImageProcessor`` is the torchvision backend; on the pinned snapshot its pixel_values
differ from 4.57.6's by up to 0.0175 (normalised units) and the predicted depth by up to 0.012.
``DPTImageProcessorPil`` (the 5.x auto loader's ``backend="pil"``) reproduces 4.57.6 bit for bit. These
tests need transformers and only the tracked config files of the snapshot (no weights)."""

from __future__ import annotations

import json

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


@pytest.fixture
def pipe_without_weights():
    """A pipeline around the real architecture on the meta device: names and shapes, no weights."""
    import torch

    config = transformers.DepthAnythingConfig.from_pretrained(DEFAULT_WEIGHTS_DIR, local_files_only=True)
    with torch.device("meta"):
        model = transformers.DepthAnythingForDepthEstimation(config)
    pipe = pl.DepthAnythingPipeline.__new__(pl.DepthAnythingPipeline)
    pipe._model, pipe._processor, pipe.adapter = model, object(), None
    return pipe


def test_attention_runs_in_the_backbone_and_resolves_to_sdpa(pipe_without_weights):
    model = pipe_without_weights._model
    assert model.config._attn_implementation == "eager"  # the outer model has no attention layer
    assert model.backbone.config._attn_implementation == "sdpa"


# The same backbone tensor under both majors' names (4.57.6, 5.20.2), as read from the two libraries.
RENAMED = (
    ("attention.attention.query", "attention.q_proj"),
    ("attention.attention.key", "attention.k_proj"),
    ("attention.attention.value", "attention.v_proj"),
    ("attention.output.dense", "attention.o_proj"),
)


def _under_the_other_major(name):
    for four, five in RENAMED:
        here, other = (five, four) if TRANSFORMERS_5 else (four, five)
        if here in name:
            return name.replace(here, other)
    return name


def _artifact(root, tensors, blocks):
    policy = pl.POLICY_UNFROZEN.format(k=blocks) if blocks else pl.POLICY_FROZEN
    weights = root / pl.ARTIFACT_WEIGHTS_NAME
    weights.write_bytes(b"never deserialised")
    entry = {"path": weights.name, "bytes": weights.stat().st_size, "sha256": pl._sha256(weights)}
    base = {"id": pl.MODEL_ID, "revision": pl.MODEL_REVISION, "weight_sha256": pl.WEIGHT_SHA256}
    manifest = {
        "format": pl.ARTIFACT_FORMAT,
        "format_version": pl.ARTIFACT_FORMAT_VERSION,
        "base_model": base,
        "files": [entry],
        "tensors": tensors,
        "adapter": {"policy": policy, "trainable_blocks": blocks},
    }
    (root / pl.ARTIFACT_MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_an_adapter_from_the_other_major_is_refused_by_name(pipe_without_weights, tmp_path):
    # Run under 4.57.6 this is the 5.x -> 4.x direction; under 5.20.2, 4.x -> 5.x.
    here = pipe_without_weights._trainable_names(2)
    other = [_under_the_other_major(name) for name in here]
    assert len(set(here) - set(other)) == 16  # 2 blocks x 4 projections x weight and bias
    saved, running = ("4.x", "5.x") if TRANSFORMERS_5 else ("5.x", "4.x")
    cause = f"saved under transformers {saved} and this is transformers {running}.*re-export it"
    with pytest.raises(ValueError, match=cause):
        pipe_without_weights.load_artifact(_artifact(tmp_path, other, 2))


@pytest.mark.parametrize("renamed", [False, True], ids=["same-major", "other-major"])
def test_an_unrelated_tensor_mismatch_keeps_its_message(pipe_without_weights, tmp_path, renamed):
    names = pipe_without_weights._trainable_names(2)
    if renamed:
        names = [_under_the_other_major(name) for name in names]
    with pytest.raises(ValueError, match="^artifact tensor list does not match its recorded policy"):
        pipe_without_weights.load_artifact(_artifact(tmp_path, names[1:], 2))


def test_head_only_adapters_hold_no_renamed_tensor(pipe_without_weights):
    names = pipe_without_weights._trainable_names(0)
    assert names and [_under_the_other_major(name) for name in names] == names
