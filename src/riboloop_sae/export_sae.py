"""Export a completed SAE run as portable Hugging Face model directories."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

SITE_NAMES = {"core": "T5", "coda": "Coda", "final": "final-layer"}
SITE_NAMES.update(prelude="Prelude", **{f"t{i}": f"T{i}" for i in range(1, 5)})
NUMBER_WORDS = {5: "five"}
SITE_DESCRIPTIONS = {
    ("alpha", "final"): "The final LayerNorm output (`{hook}`), which is the backbone's `last_hidden_state`.",
    ("beta", "core"): "The last shared Core block on its fifth application (`{hook}`, last call), before Coda.",
    ("beta", "coda"): "The final encoder LayerNorm output (`{hook}`), which is the backbone's `last_hidden_state`.",
}
SITE_DESCRIPTIONS["beta", "prelude"] = "The output of the final Prelude block (`{hook}`), before the first Core pass."
for i in range(1, 5):
    SITE_DESCRIPTIONS["beta", f"t{i}"] = f"The output of the final shared Core block (`{{hook}}`) on pass {i} of 5."


def site_validation(rows: list[dict], site: str, tokens: int) -> dict:
    """Return the final model's validation scores, with one entry per loop depth for Alpha."""
    measured = min(rows, key=lambda row: row[f"{site}/validation_mse"])
    if measured["train_tokens"] != tokens:
        raise ValueError(f"{site}: the selected validation result does not describe the final model")
    scores = {key: measured[f"{site}/validation_{key}"] for key in ("tokens", "mse", "ev", "l0")}
    depths = sorted(
        {int(match[1]) for key in measured if (match := re.fullmatch(rf"{site}/k(\d+)/validation_mse", key))}
    )
    if depths:
        scores["by_loop_depth"] = {
            str(k): {key: measured[f"{site}/k{k}/validation_{key}"] for key in ("tokens", "mse", "ev", "l0")}
            for k in depths
        }
    return scores


def model_card(name: str, config: dict) -> str:
    """Describe one exported SAE for its Hugging Face model page."""
    sae, backbone, training, validation = config["sae"], config["backbone"], config["training"], config["validation"]
    width, features = sae["d_model"], sae["d_sae"]
    model, depth = backbone["model"], config["loop_depth"]
    scale = re.search(r"-(\d+M)-", model)
    rate = str(training["learning_rate"]).replace("e-0", "e-")
    if config["architecture"] == "alpha":
        depths = (
            f"loop depth K drawn for each batch of RNAs as in pretraining, "
            f"round({depth['k_min']} + {depth['k_max'] - depth['k_min']}·u) with u ~ "
            f"Beta({depth['beta_alpha']:g}, {depth['beta_beta']:g}), so K = {depth['k_min']}–{depth['k_max']}"
        )
        rows = "\n".join(
            f"| K = {k} | {row['mse']:.8g} | {row['ev']:.8f} | {row['l0']:.1f} |"
            for k, row in validation["by_loop_depth"].items()
        )
        scores = (
            "| Loop depth | MSE per activation coordinate | Explained variance | Mean positive L0 |\n"
            "|---|---:|---:|---:|\n"
            f"{rows}\n"
            f"| Mean | {validation['mse']:.8g} | {validation['ev']:.8f} | {validation['l0']:.1f} |\n\n"
            "Each loop depth is scored on the full split; the mean over these depths selects the checkpoint."
        )
        shared = f", shared across loop depths K = {depth['k_min']}–{depth['k_max']}"
        depth_usage = (
            " For this SAE, `--loop-depth K` sets the backbone's loop depth; the default is the backbone's own "
            f"inference depth. The SAE was trained on K = {depth['k_min']}–{depth['k_max']}."
        )
    else:
        depths = f"{NUMBER_WORDS.get(depth['fixed_t'], depth['fixed_t'])} Core applications"
        scores = (
            "| Metric | Value |\n|---|---:|\n"
            f"| MSE per activation coordinate | {validation['mse']:.8g} |\n"
            f"| Explained variance | {validation['ev']:.8f} |\n"
            f"| Mean positive L0 | {validation['l0']:.1f} |"
        )
        depth_usage = shared = ""
    site = SITE_DESCRIPTIONS[(config["architecture"], config["site"])].format(hook=config["hook_module"])
    naming = (
        f" In the model name, `{scale[1]}` identifies the backbone scale and `{features // width}X` "
        "denotes the SAE expansion factor."
        if scale
        else ""
    )
    return f"""---
license: cc-by-nc-4.0
library_name: pytorch
pipeline_tag: feature-extraction
base_model: {model}
datasets:
  - {training["dataset"]}
tags:
  - biology
  - rna
  - sparse-autoencoder
  - topk
  - saeflow
  - interpretability
---

# {name}

A **{features:,}-feature TopK sparse autoencoder** for the **{SITE_NAMES[config["site"]]}** activations of \
[{model.split("/")[-1]}](https://huggingface.co/{model}){shared}.{naming}

**Activation site:** {site}

| Setting | Value |
|---|---|
| Input width | {width:,} |
| Dictionary width / expansion | {features:,} / {features // width}× |
| Per-token TopK | {sae["k"]}, followed by ReLU |
| SAE parameters | {config["num_parameters"]:,}, stored in FP32 |
| Backbone | Frozen, BF16, {depths} |
| Centering | Learned decoder bias, initialized from the mean of {training["calibration_tokens"]:,} training \
activations |
| Optimizer | Adam, learning rate {rate}, batch size {training["batch_size"]} nucleotide \
activations |
| Training | One pass over {training["sequences"]:,} RNAs; **{training["tokens"]:,} tokens**, including the final \
partial batch |

Activations were generated during training from \
[{training["dataset"].split("/")[-1]}](https://huggingface.co/datasets/{training["dataset"]}). The configuration \
records the exact backbone and dataset revisions.

## Validation

Evaluated on all **{int(validation["tokens"]):,} nucleotide tokens** of the sequence validation split:

{scores}

Explained variance is `1 − sum_j Var(error_j) / sum_j Var(x_j)`. The released weights are both the \
minimum-validation-MSE checkpoint and the final checkpoint; their tensors are identical.

## Usage

Authenticate with an account that can access this repository and its backbone.

```bash
pip install torch 'transformers==4.57.6' safetensors huggingface_hub
hf auth login
hf download RiboLoop/{name} --local-dir sae
python sae/infer_sae.py --sae sae --sequence GGUUGGCGUAGGCUACAGAGAAGCCAACC
```

Add `--device cuda` for GPU inference.{depth_usage} The example captures the specified activation site, removes \
CLS/EOS/padding, and returns the feature shape, sparsity and reconstruction error. Its `load_sae`, `activations`, \
`encode` and `decode` functions can also be imported for analysis.

Weights use `W_enc` ({width:,} × {features:,}), `W_dec` ({features:,} × {width:,}), `b_enc` and `b_dec`. Encoding \
subtracts the learned `b_dec` before projection; decoding adds it back. Feed the original backbone activations \
directly. Feature indices are specific to this SAE; indices of different SAEs have independent meanings.

Files: `model.safetensors`, `config.json`, `infer_sae.py` and `LICENSE`. Released under CC BY-NC 4.0.
"""


def main() -> None:
    """Write tensor weights, inference settings, measured validation scores and a model card per site."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backbone-revision", help="Backbone commit (default: the one recorded by training)")
    parser.add_argument("--dataset-revision", help="Dataset commit (default: the one recorded by training)")
    parser.add_argument("--name-prefix", help="Default: RiboLoop-SAE-{backbone scale}{expansion}X")
    args = parser.parse_args()
    result = json.loads((args.run / "result.json").read_text())
    training = json.loads((args.run / "config.json").read_text())
    validation = [json.loads(line) for line in (args.run / "validation.jsonl").read_text().splitlines()]
    if result["status"] != "completed":
        raise ValueError("Training has not completed")
    backbone_revision = args.backbone_revision or training.get("model_revision")
    dataset_revision = args.dataset_revision or training.get("dataset_revision")
    if not backbone_revision or not dataset_revision:
        raise ValueError("This run did not record its revisions; pass --backbone-revision and --dataset-revision")
    prefix = args.name_prefix
    if prefix is None:
        scale = re.search(r"-(\d+M)-", training["model_id"])
        if scale is None:
            raise ValueError("The backbone ID does not name its scale; pass --name-prefix")
        prefix = f"RiboLoop-SAE-{scale[1]}{training['expansion']}X"
    readouts = training["readout_modules"]
    for site in training.get("sites", list(readouts)):
        hook = readouts[site]
        payload = torch.load(args.run / site / "best.pt", map_location="cpu", weights_only=True)
        final = torch.load(args.run / site / "final.pt", map_location="cpu", weights_only=True)
        state = payload["state_dict"]
        if not all(torch.equal(value, final["state_dict"][key]) for key, value in state.items()):
            raise ValueError(f"{site}: best and final differ; select their release roles explicitly")
        if not all(torch.isfinite(value).all() for value in state.values()):
            raise ValueError(f"{site}: weights contain nonfinite values")
        parameters = sum(value.numel() for value in state.values())
        suffix = "T5" if site == "core" else site.title()
        name = f"{prefix}-{suffix}"
        target = args.output / name
        target.mkdir(parents=True, exist_ok=True)
        save_file(state, str(target / "model.safetensors"), metadata={"format": "pt"})
        config = {
            "sae": payload["config"],
            "site": site,
            "hook_module": hook,
            "hook_occurrence": int(site[1:]) if site.startswith("t") else "last",
            "architecture": training["architecture"],
            "loop_depth": training["loop_depth"],
            "backbone": {
                "model": training["model_id"],
                "revision": backbone_revision,
                "dtype": training["backbone_dtype"],
            },
            "num_parameters": parameters,
            "training": {
                "dataset": training["dataset_id"],
                "dataset_revision": dataset_revision,
                "tokens": result["train_tokens"][site],
                "sequences": result["sequences_seen"],
                "batch_size": training["batch_size"],
                "learning_rate": training["lr"],
                "seed": training["seed"],
                "centering": training["centering"],
                "calibration_tokens": training["calibration_tokens"],
                "saeflow_version": training["saeflow_version"],
            },
            "validation": site_validation(validation, site, result["train_tokens"][site]),
        }
        (target / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        (target / "README.md").write_text(model_card(name, config))
        shutil.copyfile(Path(__file__).with_name("infer_sae.py"), target / "infer_sae.py")
        shutil.copyfile(Path(__file__).with_name("MODEL_LICENSE"), target / "LICENSE")
        print(f"{name}: {parameters:,} parameters, {config['training']['tokens']:,} training tokens")


if __name__ == "__main__":
    main()
