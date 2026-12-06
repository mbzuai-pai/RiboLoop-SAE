"""Check exported SAEs against their training run on real RNAs before a release.

  python -m riboloop_sae.release --run RUN --sae OUT/RiboLoop-SAE-... [...] --backbone BACKBONE \\
      --validation validation.parquet --out release_check.json

RUN is the training run given to `export_sae`, BACKBONE a local copy of the backbone it names. Each export
must hold its site's `best.pt` tensors and config exactly. On the first --rnas validation RNAs its features
and reconstructions must equal SAEFlow's bit for bit with L0 = TopK, read through `infer_sae.activations`
(which checks the hook calls and readouts). An Alpha SAE is read at k_min, the backbone's default and k_max,
and the shared block must run exactly K times. Finally the exported `infer_sae.py` must run on one RNA.
Needs the training extra (SAEFlow).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

from riboloop_sae.infer_sae import activations, decode, encode

EXAMPLE = "GGUUGGCGUAGGCUACAGAGAAGCCAACC"


def explained_variance(x: torch.Tensor, reconstructed: torch.Tensor) -> float:
    x, error = x.double(), (reconstructed - x).double()
    return float(1 - error.var(0, unbiased=False).sum() / x.var(0, unbiased=False).sum())


@torch.inference_mode()
def check(run: Path, directory: Path, backbone: Path, sequences: list[str], device: str) -> dict:
    """Run every release check on one exported SAE and return its measurements."""
    import saeflow as sf

    config = json.loads((directory / "config.json").read_text())
    weights = load_file(str(directory / "model.safetensors"), device=device)
    checkpoint = torch.load(run / config["site"] / "best.pt", map_location=device, weights_only=True)
    state = checkpoint["state_dict"]
    if config["sae"] != checkpoint["config"] or weights.keys() != state.keys():
        raise ValueError(f"{directory.name}: config or tensor names differ from the training checkpoint")
    if not all(torch.equal(weights[key], value) for key, value in state.items()):
        raise ValueError(f"{directory.name}: tensors differ from the training checkpoint")
    reference = sf.build_sae(checkpoint["config"], device=device)
    reference.load_state_dict(state)
    reference.eval()
    tokenizer = AutoTokenizer.from_pretrained(backbone, trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_pretrained(backbone, trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16)
    model = model.to(device).eval()
    alpha = config["architecture"] == "alpha"
    depths: list[int | None] = [None]
    loops: list[int] = []
    handle = None
    if alpha:
        depth = config["loop_depth"]
        depths = sorted({depth["k_min"], model.config.inference_k, depth["k_max"]})
        handle = model.get_submodule("block").register_forward_hook(lambda *_: loops.append(1))
    rows = {}
    try:
        for k in depths:
            loops.clear()
            pieces = []
            for sequence in sequences:
                x, used = activations(model, tokenizer, config, sequence, device, k)
                if used != k:
                    raise ValueError(f"{directory.name}: read at loop depth {used}, asked for {k}")
                pieces.append(x)
            x = torch.cat(pieces)
            features = encode(x, weights, config["sae"]["k"])
            reconstructed = decode(features, weights)
            reference_features = reference.encode(x)
            row = {
                "tokens": len(x),
                "features_identical": bool(torch.equal(features, reference_features)),
                "reconstruction_identical": bool(torch.equal(reconstructed, reference.decode(reference_features))),
                "positive_l0": float((features > 0).sum(-1).float().mean()),
                "ev": explained_variance(x, reconstructed),
                "loop_calls_per_forward": len(loops) / len(sequences) if alpha else None,
            }
            if not (row["features_identical"] and row["reconstruction_identical"]):
                raise ValueError(f"{directory.name} at K={k}: differs from SAEFlow")
            if row["positive_l0"] != config["sae"]["k"] or row["loop_calls_per_forward"] != k:
                raise ValueError(f"{directory.name} at K={k}: unexpected L0 or loop count {row}")
            rows["fixed" if k is None else str(k)] = row
    finally:
        if handle is not None:
            handle.remove()
    command = [sys.executable, str(directory / "infer_sae.py"), "--sae", str(directory), "--sequence", EXAMPLE]
    command += ["--device", device, "--backbone", str(backbone)]
    if alpha:
        command += ["--loop-depth", str(model.config.inference_k)]
    script = json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)
    if (
        script["feature_shape"] != [len(EXAMPLE), config["sae"]["d_sae"]]
        or script["positive_l0_mean"] != config["sae"]["k"]
    ):
        raise ValueError(f"{directory.name}: the exported infer_sae.py printed {script}")
    return {"depths": rows, "infer_script": script, "recorded_validation_ev": config["validation"]["ev"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="Training run directory given to export_sae")
    parser.add_argument("--sae", type=Path, nargs="+", required=True, help="Exported SAE directories of that run")
    parser.add_argument("--backbone", type=Path, required=True, help="Local directory of the backbone")
    parser.add_argument("--validation", type=Path, required=True, help="RiboLoop-SAE-Sequence validation.parquet")
    parser.add_argument("--rnas", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True, help="Report JSON")
    args = parser.parse_args()
    sequences = pq.read_table(args.validation, columns=["sequence"]).column("sequence").to_pylist()[: args.rnas]
    report = {}
    for directory in args.sae:
        report[directory.name] = check(args.run, directory, args.backbone, sequences, args.device)
        print(directory.name, json.dumps(report[directory.name]), flush=True)
        torch.cuda.empty_cache()
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print("ALL RELEASE CHECKS PASSED", flush=True)


if __name__ == "__main__":
    main()
