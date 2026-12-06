"""Extract nucleotide-level SAE features from one RNA sequence."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer


class Forward(NamedTuple):
    """One backbone forward: each SAE site's readout and the positions of the nucleotides."""

    states: dict[str, torch.Tensor]  # name -> [batch, tokens, d_model] in the backbone dtype, in config order
    valid: torch.Tensor  # [batch, tokens], True at nucleotides (not CLS, EOS or padding)
    calls: dict[str, int]  # name -> calls of the hook module in this forward
    loop_depth: int | None  # Alpha loop depth K, None for Beta


def load_sae(source: str, device: str = "cpu", revision: str | None = None) -> tuple[dict, dict[str, torch.Tensor]]:
    """Load a published SAE directory or Hugging Face repository."""
    if Path(source).is_dir():
        config_path = Path(source) / "config.json"
        weights_path = Path(source) / "model.safetensors"
    else:
        config_path = Path(hf_hub_download(source, "config.json", revision=revision))
        weights_path = Path(hf_hub_download(source, "model.safetensors", revision=revision))
    return json.loads(config_path.read_text()), load_file(str(weights_path), device=device)


def load_saes(sources: Sequence[str | Path], device: str = "cpu") -> dict[str, tuple[dict, dict[str, torch.Tensor]]]:
    """Load several SAEs by site, in the order given; they must read the same backbone."""
    saes: dict[str, tuple[dict, dict[str, torch.Tensor]]] = {}
    for source in sources:
        config, weights = load_sae(str(source), device)
        if config["site"] in saes:
            raise ValueError(f"{source}: a second SAE for the {config['site']} site")
        saes[config["site"]] = (config, weights)
    if len({json.dumps(config["backbone"], sort_keys=True) for config, _ in saes.values()}) > 1:
        raise ValueError("All SAEs must read the same backbone")
    return saes


@torch.inference_mode()
def encode(x: torch.Tensor, weights: dict[str, torch.Tensor], k: int) -> torch.Tensor:
    """Apply learned-bias centering, per-token TopK, and ReLU."""
    x = x.to(weights["W_enc"])
    pre_activation = (x - weights["b_dec"]) @ weights["W_enc"] + weights["b_enc"]
    values, indices = pre_activation.topk(k, dim=-1, sorted=False)
    return torch.zeros_like(pre_activation).scatter_(-1, indices, values.relu())


@torch.inference_mode()
def decode(features: torch.Tensor, weights: dict[str, torch.Tensor]) -> torch.Tensor:
    """Reconstruct the original activation coordinates."""
    return features @ weights["W_dec"] + weights["b_dec"]


def length_batches(
    lengths: Sequence[int] | np.ndarray,
    batch_tokens: int,
    order: Sequence[int] | np.ndarray | None = None,
    max_size: int | None = None,
) -> Iterator[np.ndarray]:
    """Index arrays, in `order` (default: stably sorted by length), within a padded-token budget.

    A batch grows while its longest input plus two special tokens, times its size, fits `batch_tokens`
    (and it holds at most `max_size` inputs); an input longer than the budget forms its own batch.
    """
    if order is None:
        order = np.argsort(np.asarray(lengths), kind="stable")
    batch: list[int] = []
    longest = 0
    for index in order:
        length = int(lengths[index]) + 2
        if batch and (max(longest, length) * (len(batch) + 1) > batch_tokens or len(batch) == max_size):
            yield np.array(batch)
            batch, longest = [], 0
        batch.append(int(index))
        longest = max(longest, length)
    if batch:
        yield np.array(batch)


def capture_sites(model, batch: dict, configs: dict[str, dict]):
    """Capture selected outputs on their one-based call, or the last call for released dictionaries."""
    states: dict[str, torch.Tensor] = {}
    calls = dict.fromkeys(configs, 0)

    def hook(name, occurrence):
        def capture(_module, _inputs, output):
            calls[name] += 1
            if occurrence == "last" or calls[name] == occurrence:
                states[name] = output

        return capture

    handles = []
    try:
        for name, config in configs.items():
            occurrence = config.get("hook_occurrence", "last")
            if occurrence != "last" and not (type(occurrence) is int and occurrence >= 1):
                raise ValueError("Expected the last call or a positive one-based hook occurrence")
            module = model.get_submodule(config["hook_module"])
            handles.append(module.register_forward_hook(hook(name, occurrence)))
        output = model(**batch)
    finally:
        for handle in handles:
            handle.remove()
    if states.keys() != configs.keys():
        raise ValueError(f"Requested hook occurrence was never reached for {configs.keys() - states.keys()}")
    return states, calls, output


@torch.inference_mode()
def site_activations(
    model,
    tokenizer,
    configs: dict[str, dict],
    sequences: Sequence[str],
    device: str = "cpu",
    loop_depth: int | None = None,
) -> Forward:
    """Capture each configured module and occurrence in one forward at the specified Alpha depth or fixed Beta T=5."""
    if not configs or not sequences:
        raise ValueError("Give at least one SAE config and one sequence")
    if any("site" not in config or "hook_module" not in config for config in configs.values()):
        raise ValueError("Every SAE config needs its site and hook_module")
    architectures = {config.get("architecture", "beta") for config in configs.values()}
    if len(architectures) != 1:
        raise ValueError("SAEs read in one forward must share a backbone")
    batch = tokenizer(list(sequences), padding=True, return_tensors="pt")
    batch = {key: batch[key].to(device) for key in ("input_ids", "attention_mask")}
    # Alpha SAEs cover a range of loop depths; the backbone's default depth is used unless one is given.
    if architectures == {"alpha"}:
        batch["k"] = model.config.inference_k if loop_depth is None else loop_depth
    elif loop_depth is not None:
        raise ValueError("--loop-depth applies only to SAEs trained on Alpha backbones")
    states, calls, output = capture_sites(model, batch, configs)
    ids = batch["input_ids"]
    valid = batch["attention_mask"].bool() & (ids != tokenizer.cls_token_id) & (ids != tokenizer.eos_token_id)
    if valid.sum(1).tolist() != [len(sequence) for sequence in sequences]:
        raise ValueError("Tokenization does not map one token to each nucleotide")
    # Beta Core passes: the 33M config calls them num_recurrent_steps, the 160M config inference_k.
    core_passes = getattr(model.config, "num_recurrent_steps", None) or getattr(model.config, "inference_k", None)
    for name, config in configs.items():
        site = config["site"]
        expected = core_passes if site in ("core", "t1", "t2", "t3", "t4") else 1
        occurrence = int(site[1:]) if site in ("t1", "t2", "t3", "t4") else "last"
        if config.get("hook_occurrence", "last") != occurrence:
            raise ValueError(f"{site}: saved hook occurrence differs from the site")
        if calls[name] != expected:
            raise ValueError(f"{name}: expected {expected} calls of {config['hook_module']}, got {calls[name]}")
        if config["site"] in ("final", "coda") and not torch.equal(states[name], output.last_hidden_state):
            raise ValueError(f"{name}: {config['hook_module']} differs from the last hidden state")
    return Forward({name: states[name] for name in configs}, valid, calls, batch.get("k"))


def activations(
    model, tokenizer, config: dict, sequence: str, device: str = "cpu", loop_depth: int | None = None
) -> tuple[torch.Tensor, int | None]:
    """Return the SAE site's activations at valid nucleotides and the Alpha loop depth used."""
    forward = site_activations(model, tokenizer, {"sae": config}, [sequence], device, loop_depth)
    return forward.states["sae"][forward.valid].float(), forward.loop_depth


def main() -> None:
    """Run the frozen backbone and the SAE on valid nucleotide positions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sae", required=True, help="Model repository ID or downloaded directory")
    parser.add_argument("--revision", help="SAE Hub branch, tag or commit (default: main)")
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--loop-depth", type=int, help="Alpha only: loop depth K (default: the backbone's)")
    parser.add_argument(
        "--backbone", help="Backbone Hub ID or local directory (default: the model and revision in config.json)"
    )
    args = parser.parse_args()
    sequence = args.sequence.upper().replace("T", "U")
    if not 1 <= len(sequence) <= 1022:
        raise ValueError("Provide one RNA sequence of at most 1022 nucleotides")
    config, weights = load_sae(args.sae, args.device, args.revision)
    backbone = config["backbone"]
    if args.backbone:
        source = {"pretrained_model_name_or_path": args.backbone}
    else:
        source = {"pretrained_model_name_or_path": backbone["model"], "revision": backbone["revision"]}
    tokenizer = AutoTokenizer.from_pretrained(**source, trust_remote_code=True)
    model = AutoModel.from_pretrained(**source, trust_remote_code=True, dtype=torch.bfloat16)
    model = model.to(args.device).eval()
    x, loop_depth = activations(model, tokenizer, config, sequence, args.device, args.loop_depth)
    features = encode(x, weights, config["sae"]["k"])
    reconstructed = decode(features, weights)
    print(
        json.dumps(
            {
                "site": config["site"],
                **({"loop_depth": loop_depth} if loop_depth is not None else {}),
                "nucleotides": len(x),
                "feature_shape": list(features.shape),
                "positive_l0_mean": (features > 0).sum(-1).float().mean().item(),
                "reconstruction_mse": (reconstructed - x).square().mean().item(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
