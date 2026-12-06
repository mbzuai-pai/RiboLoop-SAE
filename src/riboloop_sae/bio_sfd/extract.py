"""Frozen FM states and SAE activations for the rows of one concept task.

One BF16 forward per batch captures every SAE site (its `hook_module`, last call). Padding, <cls> and
<eos> are excluded. Outputs in <out>/ (the task files from `data.Task.save`, plus), rows in task order:

  sequence level   {site}_mean.npy, {site}_max.npy   [n, d_model] float32 mean/max-pooled FM state
                   {site}_sae_max.npz                CSR [n, d_sae] float32, max over nucleotides of SAE activations
  base level       {site}_state.npy                  [n, d_model] float32 FM state at the row's nucleotide
                   {site}_sae.npz                    CSR [n, d_sae] float32 SAE activations at that nucleotide
  extract.json     inputs with SHA-256, hook calls per forward, token L0 and explained variance as defined in
                   SAE training (1 − Var(residual) / Var(x), over the encoded tokens), timing
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from transformers import AutoModel, AutoTokenizer

from riboloop_sae.bio_sfd.data import Task, build_task, expand, load_config
from riboloop_sae.infer_sae import decode, encode, length_batches, load_saes, site_activations

SAE = tuple[dict, dict[str, torch.Tensor]]


class Moments:
    """Running sums for token L0 and the training definition of explained variance at one SAE site."""

    def __init__(self) -> None:
        self.tokens = 0
        self.l0 = 0.0
        self.sums: dict[str, torch.Tensor] = {}

    def add(self, x: torch.Tensor, acts: torch.Tensor, weights: dict[str, torch.Tensor]) -> None:
        residual = x - decode(acts, weights)
        self.tokens += len(x)
        self.l0 += float((acts > 0).sum())
        for key, value in (("x", x), ("r", residual)):  # per-batch float32 sums, accumulated in CPU float64
            for name, part in ((f"{key}1", value.sum(0)), (f"{key}2", value.square().sum(0))):
                part = part.cpu().double()
                self.sums[name] = self.sums[name] + part if name in self.sums else part

    def summary(self) -> dict[str, float]:
        if not self.tokens:
            return {"tokens": 0}
        var = {k: float((self.sums[f"{k}2"] - self.sums[f"{k}1"].square() / self.tokens).sum()) for k in ("x", "r")}
        return {"tokens": self.tokens, "l0": self.l0 / self.tokens, "ev": 1 - var["r"] / var["x"]}


@torch.inference_mode()
def run_batch(
    model: torch.nn.Module,
    tokenizer,
    saes: dict[str, SAE],
    sequences: Sequence[str],
    device: str,
    positions: Sequence[np.ndarray] | None = None,
    loop_depth: int | None = None,
) -> tuple[dict[str, np.ndarray | sp.csr_matrix], dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, int]]:
    """Arrays for one batch, the encoded (states, activations) per site, and hook calls per site.

    Without `positions`: pooled arrays per sequence. With `positions` (0-based nucleotide indices per
    sequence): the state and SAE activations at each listed nucleotide, sequence by sequence.
    """
    configs = {site: config for site, (config, _) in saes.items()}
    forward = site_activations(model, tokenizer, configs, sequences, device, loop_depth)
    valid = forward.valid
    out: dict[str, np.ndarray | sp.csr_matrix] = {}
    encoded = {}
    if positions is not None:
        b = torch.tensor(np.repeat(np.arange(len(sequences)), [len(p) for p in positions]), device=device)
        t = torch.tensor(np.concatenate(positions) + 1, device=device)  # +1 for <cls>
    for site, (config, weights) in saes.items():
        h = forward.states[site].float()
        if positions is None:
            x = h[valid]
            acts = encode(x, weights, config["sae"]["k"])
            mask = valid[..., None]
            out[f"{site}_mean"] = ((h * mask).sum(1) / mask.sum(1)).cpu().numpy()
            out[f"{site}_max"] = h.masked_fill(~mask, -torch.inf).amax(1).cpu().numpy()
            padded = torch.zeros((*valid.shape, acts.shape[1]), device=acts.device)
            padded[valid] = acts  # activations are >= 0, so zero padding never wins the max
            out[f"{site}_sae_max"] = sp.csr_matrix(padded.amax(1).cpu().numpy())
        else:
            x = h[b, t]
            acts = encode(x, weights, config["sae"]["k"])
            out[f"{site}_state"] = x.cpu().numpy()
            out[f"{site}_sae"] = sp.csr_matrix(acts.cpu().numpy())
        encoded[site] = (x, acts)
    return out, encoded, forward.calls


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def extract(
    task: Task,
    backbone: Path,
    sae_dirs: list[Path],
    out: Path,
    device: str,
    batch_tokens: int,
    loop_depth: int | None = None,
) -> None:
    """Write FM and SAE arrays for every row of one task."""
    saes: dict[str, SAE] = load_saes(sae_dirs, device)
    tokenizer = AutoTokenizer.from_pretrained(backbone, trust_remote_code=True, local_files_only=True)
    model = (
        AutoModel.from_pretrained(backbone, trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16)
        .to(device)
        .eval()
    )
    alpha = any(config.get("architecture") == "alpha" for config, _ in saes.values())
    depth = (model.config.inference_k if loop_depth is None else loop_depth) if alpha else None
    for site, (config, _) in saes.items():
        if config["sae"]["d_model"] != model.config.hidden_size:
            raise ValueError(f"{site}: SAE d_model {config['sae']['d_model']} != backbone {model.config.hidden_size}")
    base = task.level == "base"
    rows = task.rows
    if base:
        if not rows["seq"].is_monotonic_increasing:
            raise ValueError("base-level rows must be sorted by sequence")
        by_seq = rows.groupby("seq").indices
        needed = np.array(sorted(by_seq))
    else:
        if not (rows["seq"].to_numpy() == np.arange(len(rows))).all():
            raise ValueError("sequence-level rows must be the sequences in order")
        needed = np.arange(len(task.sequences))
    sequences = task.sequences["sequence"].tolist()
    lengths = task.sequences["length"].to_numpy()[needed]
    parts: dict[str, list] = {}
    order: list[np.ndarray] = []
    moments = {site: Moments() for site in saes}
    hook_calls: dict[str, set[int]] = {site: set() for site in saes}
    start = time.time()
    for n, chunk in enumerate(length_batches(lengths, batch_tokens)):
        seqs = needed[chunk]
        positions = [rows["pos"].to_numpy()[by_seq[s]] for s in seqs] if base else None
        arrays, encoded, calls = run_batch(
            model, tokenizer, saes, [sequences[s] for s in seqs], device, positions, loop_depth
        )
        for site, (x, acts) in encoded.items():
            moments[site].add(x, acts, saes[site][1])
            hook_calls[site].add(calls[site])
        for key, value in arrays.items():
            parts.setdefault(key, []).append(value)
        order.append(np.concatenate([by_seq[s] for s in seqs]) if base else seqs)
        if n % 50 == 0:
            print(f"batch {n}: {len(seqs)} sequences, {time.time() - start:.0f}s", flush=True)
    inverse = np.argsort(np.concatenate(order))  # batch order → row order
    task.save(out)
    for key, values in parts.items():
        if isinstance(values[0], np.ndarray):
            np.save(out / f"{key}.npy", np.concatenate(values)[inverse])
        else:
            sp.save_npz(out / f"{key}.npz", sp.vstack(values).tocsr()[inverse], compressed=False)
    record = {
        "task": task.name,
        "rows": len(rows),
        "sequences": int(len(needed)),
        "backbone": {"path": str(backbone), "sha256": sha256(backbone / "model.safetensors"), "dtype": "bfloat16"},
        "sae": {
            site: {"path": str(directory), "sha256": sha256(directory / "model.safetensors")}
            | {"hook_calls": sorted(hook_calls[site])}
            | moments[site].summary()
            for directory, site in zip(sae_dirs, saes, strict=True)
        },
        **({"loop_depth": depth} if depth is not None else {}),
        "batch_tokens": batch_tokens,
        "device": device,
        "seconds": round(time.time() - start, 1),
    }
    (out / "extract.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record["sae"], indent=2), flush=True)


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="Task config, e.g. configs/bio_sfd_rnascope.yaml")
    parser.add_argument("--data", type=Path, required=True, help="RNA-Scope data/ directory")
    parser.add_argument("--tasks", nargs="*", help="Task names (default: all); glob entries expand to <name>_<file>")
    parser.add_argument("--list", action="store_true", help="Print the expanded task names and exit")
    parser.add_argument("--backbone", type=Path, help="Local directory of the SAEs' backbone (required)")
    parser.add_argument("--sae", type=Path, nargs="+", help="Downloaded SAE directories (required)")
    parser.add_argument("--out", type=Path, help="Output root; one subdirectory per task (required)")
    parser.add_argument("--device", default=default_device(), help="Default: cuda, else mps, else cpu")
    parser.add_argument("--batch-tokens", type=int, default=32768)
    parser.add_argument("--loop-depth", type=int, help="Alpha only: loop depth K (default: the backbone's)")
    args = parser.parse_args()
    config, entries = load_config(args.config)
    tasks = {k: v for name, entry in entries.items() for k, v in expand(name, entry, args.data).items()}
    if args.list:
        print("\n".join(tasks))
        return
    if not (args.backbone and args.sae and args.out):
        parser.error("--backbone, --sae and --out are required (except with --list)")
    for name in args.tasks or list(tasks):
        target = args.out / name
        if (target / "extract.json").exists():
            print(f"skip {name}: extracted", flush=True)
            continue
        task = build_task(name, tasks[name], args.data, config["seed"])
        print(f"{name}: {len(task.sequences)} sequences, {len(task.rows)} rows, tests {task.test_sets}", flush=True)
        extract(task, args.backbone, args.sae, target, args.device, args.batch_tokens, args.loop_depth)


if __name__ == "__main__":
    main()
