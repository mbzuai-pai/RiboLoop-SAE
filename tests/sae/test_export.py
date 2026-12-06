"""Portable SAE exports preserve weights, centering, TopK, model roles and loop depths."""

import json
import sys

import pytest
import torch

from riboloop_sae.export_sae import main
from riboloop_sae.infer_sae import decode, encode, load_sae

WEIGHTS = {"W_enc": torch.eye(4), "W_dec": torch.eye(4), "b_enc": torch.zeros(4), "b_dec": torch.ones(4)}
SCORES = {"tokens": 16, "mse": 0.1, "ev": 0.8, "l0": 2}
BETA = {
    "model_id": "mbzuai-pai-lab/RiboLoop-FM-160M-Beta-Base",
    "model_revision": "b" * 40,
    "dataset_revision": "d" * 40,
    "sites": ["core", "coda"],
    "readout_modules": {"core": "core.5", "coda": "final_norm"},
    "architecture": "beta",
    "loop_depth": {"fixed_t": 5},
}
ALPHA = {
    "model_id": "mbzuai-pai-lab/RiboLoop-FM-10M-Alpha-Base",
    "model_revision": "a" * 40,
    "dataset_revision": "d" * 40,
    "sites": ["final"],
    "readout_modules": {"final": "emb_layer_norm_after"},
    "architecture": "alpha",
    "loop_depth": {"sampler": "beta", "k_min": 4, "k_max": 20, "beta_alpha": 2.0, "beta_beta": 2.0},
}


def write_run(run, recorded, different_final=False):
    sites = recorded.get("sites", ["core", "coda"])
    for site in sites:
        (run / site).mkdir(parents=True)
        payload = {"state_dict": WEIGHTS, "config": {"k": 2, "d_model": 4, "d_sae": 4}}
        torch.save(payload, run / site / "best.pt")
        final = {**payload, "state_dict": {**WEIGHTS, "b_enc": torch.ones(4)}} if different_final else payload
        torch.save(final, run / site / "final.pt")
    result = {"status": "completed", "train_tokens": dict.fromkeys(sites, 80), "sequences_seen": 10}
    (run / "result.json").write_text(json.dumps(result))
    config = {
        **recorded,
        "expansion": 16,
        "backbone_dtype": "bf16",
        "dataset_id": "mbzuai-pai-lab/RiboLoop-SAE-Sequence",
        "batch_size": 8,
        "lr": 1e-4,
        "seed": 42,
        "centering": "learned_bias",
        "calibration_tokens": 0,
        "saeflow_version": "0.4.1",
    }
    (run / "config.json").write_text(json.dumps(config))
    depths = [4, 12] if recorded is ALPHA else []
    rows = []
    for tokens, mse in [(40, 0.5), (80, 0.1)]:
        row = {"train_tokens": tokens}
        for site in sites:
            row |= {f"{site}/validation_{key}": value for key, value in {**SCORES, "mse": mse}.items()}
            for k in depths:
                row |= {f"{site}/k{k}/validation_{key}": value + k for key, value in {**SCORES, "mse": mse}.items()}
        rows.append(json.dumps(row))
    (run / "validation.jsonl").write_text("\n".join(rows) + "\n")


def export(monkeypatch, run, output, *extra):
    monkeypatch.setattr(sys, "argv", ["export_sae", "--run", str(run), "--output", str(output), *extra])
    main()


@pytest.mark.parametrize(
    ("recorded", "names", "hooks", "revision"),
    [
        (BETA, ["RiboLoop-SAE-160M16X-T5", "RiboLoop-SAE-160M16X-Coda"], ["core.5", "final_norm"], "b" * 40),
        (ALPHA, ["RiboLoop-SAE-10M16X-Final"], ["emb_layer_norm_after"], "a" * 40),
    ],
)
def test_export_and_inference_round_trip(tmp_path, monkeypatch, recorded, names, hooks, revision):
    write_run(tmp_path / "run", recorded)
    revisions = [] if "model_revision" in recorded else ["--backbone-revision", "v1", "--dataset-revision", "v1"]
    export(monkeypatch, tmp_path / "run", tmp_path / "export", *revisions)
    sites = recorded.get("sites", ["core", "coda"])
    for name, hook, site in zip(names, hooks, sites, strict=True):
        directory = tmp_path / "export" / name
        exported, loaded = load_sae(str(directory))
        assert exported["site"] == site
        assert exported["hook_module"] == hook
        assert exported["backbone"] == {"model": recorded["model_id"], "revision": revision, "dtype": "bf16"}
        assert exported["training"]["tokens"] == 80
        assert exported["validation"]["mse"] == 0.1
        for key, tensor in WEIGHTS.items():
            torch.testing.assert_close(loaded[key], tensor, rtol=0, atol=0)
        x = torch.tensor([[4.0, 3.0, 0.0, -1.0]])
        features = encode(x, loaded, k=2)
        torch.testing.assert_close(features, torch.tensor([[3.0, 2.0, 0.0, 0.0]]))
        torch.testing.assert_close(decode(features, loaded), torch.tensor([[4.0, 3.0, 1.0, 1.0]]))
        card = (directory / "README.md").read_text()
        assert f"# {name}\n" in card and f"base_model: {recorded['model_id']}\n" in card
        assert {path.name for path in directory.iterdir()} == {
            "model.safetensors",
            "config.json",
            "infer_sae.py",
            "LICENSE",
            "README.md",
        }
    if recorded is ALPHA:
        assert exported["architecture"] == "alpha" and exported["loop_depth"]["k_max"] == 20
        assert exported["validation"]["by_loop_depth"]["12"]["mse"] == pytest.approx(12.1)
        assert "| K = 4 |" in card and "--loop-depth K" in card
    else:
        assert exported["architecture"] == "beta" and "by_loop_depth" not in exported["validation"]
        assert "--loop-depth" not in card


def test_export_refuses_ambiguous_or_unrecorded_releases(tmp_path, monkeypatch):
    write_run(tmp_path / "different", BETA, different_final=True)
    with pytest.raises(ValueError, match="best and final differ"):
        export(monkeypatch, tmp_path / "different", tmp_path / "export")
    unrecorded = {key: value for key, value in BETA.items() if key not in ("model_revision", "dataset_revision")}
    write_run(tmp_path / "unrecorded", unrecorded)
    with pytest.raises(ValueError, match="did not record its revisions"):
        export(monkeypatch, tmp_path / "unrecorded", tmp_path / "export")
