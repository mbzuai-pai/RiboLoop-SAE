#!/usr/bin/env python3
"""Train TopK SAEs on frozen RiboLoop Alpha or Beta readouts on one GPU using SAEFlow."""

from __future__ import annotations

import argparse
import json
import signal
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModel, AutoTokenizer

from riboloop_sae.infer_sae import capture_sites

if TYPE_CHECKING:
    import saeflow as sf


class RNABatches:
    """Finite shuffled RNA pass with a resumable sequence cursor."""

    def __init__(self, path: Path, tokenizer: Any, batch_size: int, seed: int, limit: int = 0) -> None:
        table = pq.read_table(path, columns=["sequence", "length"])
        if limit:
            table = table.slice(0, limit)
        self.sequences = table["sequence"].to_numpy()
        self.lengths = table["length"].to_numpy()
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.order = np.random.default_rng(seed).permutation(len(table))
        self.position = 0

    @property
    def total_tokens(self) -> int:
        return int(self.lengths.sum())

    def __iter__(self):
        while self.position < len(self.order):
            indices = self.order[self.position : self.position + self.batch_size]
            sequences = self.sequences[indices].tolist()
            encoded = self.tokenizer(sequences, padding=True, return_tensors="pt")
            self.position += len(indices)
            yield {key: encoded[key] for key in ("input_ids", "attention_mask")}

    def state_dict(self) -> dict:
        return {"position": self.position}

    def load_state_dict(self, state: dict) -> None:
        self.position = int(state["position"])


class LoopDepth:
    """Alpha pretraining's per-batch K: round(k_min + (k_max - k_min) * u), u ~ Beta(alpha, beta).

    The draw is keyed by the RNA cursor after the batch, so a resumed run repeats every depth.
    """

    def __init__(self, k_min: int, k_max: int, alpha: float, beta: float, seed: int) -> None:
        if not 1 <= k_min <= k_max:
            raise ValueError(f"Invalid loop-depth range {k_min}-{k_max}")
        self.k_min, self.k_max, self.alpha, self.beta, self.seed = k_min, k_max, alpha, beta, seed

    def __call__(self, position: int) -> int:
        if self.k_max == self.k_min:
            return self.k_min
        generator = torch.Generator().manual_seed(self.seed * 1_000_003 + position)
        params = torch.tensor([[self.alpha, self.beta]], dtype=torch.float32)
        u = float(torch._sample_dirichlet(params, generator=generator)[0, 0].item())
        return int(round(self.k_min + (self.k_max - self.k_min) * u))


def with_depth(source: RNABatches, depth: LoopDepth | int | None) -> Iterator[dict]:
    """Attach Alpha's loop depth to each batch; Beta batches pass through unchanged."""
    for batch in source:
        if depth is not None:
            batch["k"] = depth(source.position) if isinstance(depth, LoopDepth) else depth
        yield batch


def is_alpha(model: torch.nn.Module) -> bool:
    """Alpha loops one shared `block`; Beta has Prelude, `core` and Coda blocks."""
    return hasattr(model, "block")


def readouts(model: torch.nn.Module) -> dict[str, str]:
    """Map each SAE site to the module whose output it reads."""
    if is_alpha(model):
        return {"final": "emb_layer_norm_after"}
    last_core = f"core.{len(list(model.get_submodule('core').children())) - 1}"
    last_prelude = f"prelude.{len(list(model.get_submodule('prelude').children())) - 1}"
    return {
        "prelude": last_prelude,
        **{f"t{i}": last_core for i in range(1, 5)},
        "core": last_core,
        "coda": "final_norm",
    }


def nucleotide_mask(batch: dict[str, torch.Tensor], tokenizer: Any) -> torch.Tensor:
    """Exclude CLS, EOS and padding independently for every RNA."""
    ids = batch["input_ids"]
    return batch["attention_mask"].bool() & (ids != tokenizer.cls_token_id) & (ids != tokenizer.eos_token_id)


@dataclass
class TrainingBackbone:
    model: torch.nn.Module
    configs: dict[str, dict]
    device: str

    @torch.no_grad()
    def forward(self, batch: dict) -> dict[str, sf.ActivationBatch]:
        import saeflow as sf

        inputs = {
            key: v.to(self.device) if torch.is_tensor(v) else v
            for key, v in batch.items()
            if key in ("input_ids", "attention_mask", "k")
        }
        states, _, _ = capture_sites(self.model, inputs, self.configs)
        return {name: sf.ActivationBatch(values=state, hook_name=name) for name, state in states.items()}


def make_backbone(model: torch.nn.Module, sites: list[str], device: str, dtype: torch.dtype) -> TrainingBackbone:
    modules = readouts(model)
    configs = {
        site: {"hook_module": modules[site], "hook_occurrence": int(site[1:]) if site.startswith("t") else "last"}
        for site in sites
    }
    return TrainingBackbone(model.to(device=device, dtype=dtype).eval().requires_grad_(False), configs, device)


def activation_rows(backbone: TrainingBackbone, batch: dict, tokenizer: Any) -> dict[str, torch.Tensor]:
    """Extract matching nucleotide positions from every hook in one forward."""
    captured = backbone.forward(batch)
    mask = nucleotide_mask(batch, tokenizer).to(backbone.device)
    return {name: activation.values[mask].detach() for name, activation in captured.items()}


@torch.no_grad()
def calibrate(
    backbone: TrainingBackbone, source: RNABatches, count: int, depth: LoopDepth | None = None
) -> dict[str, torch.Tensor]:
    """Estimate a training-only arithmetic mean, then rewind the source."""
    saved = source.state_dict()
    totals: dict[str, torch.Tensor] = {}
    seen = 0
    try:
        for batch in with_depth(source, depth):
            rows = activation_rows(backbone, batch, source.tokenizer)
            take = min(count - seen, next(iter(rows.values())).shape[0])
            for name, value in rows.items():
                total = value[:take].float().sum(dim=0, dtype=torch.float64)
                totals[name] = totals.get(name, torch.zeros_like(total)) + total
            seen += take
            if seen == count:
                break
    finally:
        source.load_state_dict(saved)
    if seen != count:
        raise ValueError(f"Calibration requested {count} tokens, only found {seen}")
    return {name: (total / seen).float() for name, total in totals.items()}


def make_trainers(width: int, args: argparse.Namespace, sites: list[str]) -> dict[str, sf.SAETrainer]:
    """Use SAEFlow TopK, optimizer, buffer and auxiliary-loss implementations."""
    import saeflow as sf

    return {
        name: sf.SAETrainer(
            name,
            name,
            sf.TopKSAE(width, width * args.expansion, k=args.top_k, device=args.device),
            batch_size=args.batch_size,
            buffer_capacity=args.batch_size * args.buffer_batches,
            buffer_seed=args.seed,
            lr=args.lr,
            lr_schedule=None,
            holdout=False,
            log_every=100,
        )
        for name in sites
    }


def consume_rows(trainers: dict[str, sf.SAETrainer], rows: dict[str, torch.Tensor]) -> None:
    """Send the same nucleotide positions to the independent trainers."""
    import saeflow as sf

    for name, trainer in trainers.items():
        trainer.consume(sf.ActivationBatch(values=rows[name], hook_name=name))


def finish_buffers(trainers: dict[str, sf.SAETrainer]) -> None:
    """Train on every remaining row, including the final short batch."""
    for trainer in trainers.values():
        pending = trainer.buffer.flush()
        if pending is not None:
            for batch in pending.split(trainer.batch_size):
                trainer.train_step(batch)


@torch.no_grad()
def validate_depth(
    backbone: TrainingBackbone, trainers: dict[str, sf.SAETrainer], source: RNABatches, depth: int | None
) -> dict[str, dict[str, float]]:
    """Compute full validation MSE, per-dimension EV and actual positive L0 at one loop depth."""
    source.position = 0
    width = next(iter(trainers.values())).sae.d_model
    moments = {name: torch.zeros(5, width, dtype=torch.float64, device=backbone.device) for name in trainers}
    counts = {name: 0 for name in trainers}
    for trainer in trainers.values():
        trainer.sae.eval()
    try:
        for batch in with_depth(source, depth):
            captured = activation_rows(backbone, batch, source.tokenizer)
            for name, trainer in trainers.items():
                for values in captured[name].float().split(trainer.batch_size):
                    output = trainer.sae(values)
                    residual = output.reconstruction - values
                    moments[name][0] += values.sum(0, dtype=torch.float64)
                    moments[name][1] += values.square().sum(0, dtype=torch.float64)
                    moments[name][2] += residual.sum(0, dtype=torch.float64)
                    moments[name][3] += residual.square().sum(0, dtype=torch.float64)
                    moments[name][4, 0] += (output.features > 0).sum()
                    counts[name] += values.shape[0]
    finally:
        for trainer in trainers.values():
            trainer.sae.train()
        source.position = 0
    scores = {}
    for name, moment in moments.items():
        n = counts[name]
        target_variance = (moment[1] - moment[0].square() / n).sum()
        error_variance = (moment[3] - moment[2].square() / n).sum()
        scores[name] = {
            "mse": float(moment[3].sum() / (n * width)),
            "ev": float(1 - error_variance / target_variance.clamp_min(1e-12)),
            "l0": float(moment[4, 0] / n),
            "tokens": float(n),
        }
    return scores


def validate(
    backbone: TrainingBackbone,
    trainers: dict[str, sf.SAETrainer],
    source: RNABatches,
    depths: list[int | None] | None = None,
) -> dict[str, float]:
    """Score every loop depth; the unprefixed metrics are their unweighted means."""
    depths = depths or [None]
    per_depth = {depth: validate_depth(backbone, trainers, source, depth) for depth in depths}
    metrics = {}
    for name in trainers:
        for metric in ("mse", "ev", "l0", "tokens"):
            metrics[f"{name}/validation_{metric}"] = float(np.mean([s[name][metric] for s in per_depth.values()]))
            for depth, scores in per_depth.items():
                if depth is not None:
                    metrics[f"{name}/k{depth}/validation_{metric}"] = scores[name][metric]
    return metrics


def check_hooks(backbone: TrainingBackbone, batch: dict, tokenizer: Any) -> dict:
    """Compare package hooks to the real model's loop count, Coda input and public output."""
    model = backbone.model
    reference: dict[str, torch.Tensor] = {}
    calls = []
    core_inputs: list[torch.Tensor] = []
    if is_alpha(model):
        loop, expected_calls = "block", int(batch["k"])
        handles = []
    else:
        loop, expected_calls = readouts(model)["core"], 5
        handles = [
            model.get_submodule("core.0").register_forward_pre_hook(
                lambda _module, inputs: core_inputs.append(inputs[0].detach())
            ),
            model.get_submodule("coda.0").register_forward_pre_hook(
                lambda _module, inputs: reference.update(core=inputs[0].detach().clone())
            ),
        ]
    handles.append(model.get_submodule(loop).register_forward_hook(lambda *_args: calls.append(1)))
    try:
        captured = backbone.forward(batch)
        assert len(calls) == expected_calls
        checks: dict[str, Any] = {"loop_calls_per_forward": expected_calls}
        for i, site in enumerate(("prelude", "t1", "t2", "t3", "t4")):
            if site in captured:
                assert torch.equal(captured[site].values, core_inputs[i])
                checks[f"{site}_matches_next_core_input"] = True
        if "core" in captured:
            assert torch.equal(reference["core"], captured["core"].values)
            checks["core_matches_coda_input"] = True
        inputs = {key: value.to(backbone.device) if torch.is_tensor(value) else value for key, value in batch.items()}
        with torch.no_grad():
            expected = model(**inputs).last_hidden_state
        for site in [site for site in ("final", "coda") if site in captured]:
            assert torch.equal(expected, captured[site].values)
            checks[f"{site}_matches_model_output"] = True
        valid = nucleotide_mask(batch, tokenizer)
        assert torch.all(valid.sum(1) == batch["attention_mask"].sum(1) - 2)
        assert not any(parameter.requires_grad for parameter in model.parameters())
        checks["special_tokens_excluded"] = True
        return checks
    finally:
        for handle in handles:
            handle.remove()


def depth_settings(model: torch.nn.Module, args: argparse.Namespace) -> tuple[LoopDepth | None, list[int | None]]:
    """Alpha samples K per FM batch as in pretraining and validates on a K grid; Beta is fixed at T=5."""
    config: Any = model.config
    if not is_alpha(model):
        steps = getattr(config, "num_recurrent_steps", None) or getattr(config, "inference_k", None)
        if steps != 5:
            raise ValueError("Expected a fixed-T5 Beta model")
        if args.k_min or args.k_max or args.validation_k:
            raise ValueError("Loop-depth options apply only to Alpha models")
        return None, [None]
    k_min, k_max = args.k_min or config.k_min, args.k_max or config.k_max
    depth = LoopDepth(k_min, k_max, config.beta_alpha, config.beta_beta, args.seed)
    grid = args.validation_k or sorted({*range(k_min, k_max + 1, 4), k_max, config.inference_k})
    return depth, list(grid)


def run(args: argparse.Namespace) -> None:
    import saeflow as sf

    if args.device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("This entrypoint requires an allocated CUDA GPU")
    torch.set_num_threads(args.cpu_threads)
    torch.set_float32_matmul_precision("high")
    sf.seed_everything(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    depth, validation_depths = depth_settings(model, args)
    modules = readouts(model)
    sites = args.sites or (["final"] if is_alpha(model) else ["core", "coda"])
    if not set(sites) <= set(modules) or len(set(sites)) != len(sites):
        raise ValueError(f"Sites must be distinct members of {list(modules)}")
    width = model.config.hidden_size
    backbone = make_backbone(model, sites, args.device, torch.bfloat16)
    train = RNABatches(args.data / "train.parquet", tokenizer, args.fm_batch_size, args.seed, args.smoke_sequences)
    valid = RNABatches(
        args.data / "validation.parquet",
        tokenizer,
        args.fm_batch_size,
        args.seed + 1,
        min(args.smoke_sequences, 64) if args.smoke_sequences else 0,
    )
    if not args.smoke_sequences and (len(train.sequences), train.total_tokens) != (1_292_829, 409_601_402):
        raise ValueError("Formal training requires the complete published train split")
    state = train.state_dict()
    hooks = check_hooks(backbone, next(with_depth(train, depth)), tokenizer)
    train.load_state_dict(state)
    trainers = make_trainers(width, args, sites)
    lead = trainers[sites[0]]
    manager = sf.CheckpointManager(args.output / "checkpoints", keep_last=2, keep_best=False)
    best = {name: float("inf") for name in trainers}
    if args.resume:
        payload = manager.load(args.resume)
        for name, trainer in trainers.items():
            trainer.load_state_dict(payload.trainers[name])
        train.load_state_dict(payload.producer)
        best.update(payload.get("extra", {}).get("best_validation_mse", {}))
    else:
        means = calibrate(backbone, train, min(args.calibration_tokens, train.total_tokens), depth)
        with torch.no_grad():
            for name, trainer in trainers.items():
                trainer.sae.b_dec.copy_(means[name])
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(
        dataset_id="mbzuai-pai-lab/RiboLoop-SAE-Sequence",
        architecture="alpha" if depth is not None else "beta",
        sites=sites,
        readout_modules={site: modules[site] for site in sites},
        loop_depth=(
            {
                "sampler": "per FM batch, round(k_min + (k_max - k_min) * Beta(alpha, beta))",
                "k_min": depth.k_min,
                "k_max": depth.k_max,
                "beta_alpha": depth.alpha,
                "beta_beta": depth.beta,
            }
            if depth is not None
            else {"fixed_t": 5}
        ),
        validation_depths=validation_depths,
        hidden_size=width,
        features=width * args.expansion,
        buffer_capacity=args.batch_size * args.buffer_batches,
        total_train_tokens=train.total_tokens,
        centering="train_mean_initialized_learned_decoder_bias",
        backbone_dtype="bfloat16",
        sae_dtype="float32",
        tf32=True,
        auxk_coefficient=1 / 32,
        auxk_normalized=True,
        gpu=torch.cuda.get_device_name(),
        torch_version=torch.__version__,
        saeflow_version=sf.__version__,
    )
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (args.output / "hook_checks.json").write_text(json.dumps(hooks, indent=2) + "\n")
    backbone_tag = args.model_id.split("/")[-1].lower()
    logger = sf.WandbLogger(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.name or f"sae_{backbone_tag}_{'-'.join(sites)}_topk{args.top_k}_x{args.expansion}_s{args.seed}",
        group=args.wandb_group or f"sae-{backbone_tag}",
        config=config,
        resume_id=args.wandb_id,
        mode=args.wandb_mode,
        dir=str(args.output),
    )
    (args.output / "wandb.json").write_text(json.dumps({"id": logger.run_id, "url": logger.run.url}) + "\n")
    stopped = False

    def stop(_signum, _frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGUSR1, stop)
    signal.signal(signal.SIGTERM, stop)
    start = time.monotonic()
    initial_tokens = lead.state.rows_trained
    training_seconds = 0.0
    last_save = start
    last_log = initial_tokens
    last_eval = initial_tokens
    depths_since_log: list[int] = []

    def checkpoint() -> None:
        manager.save(
            step=lead.step,
            trainers={n: t.state_dict() for n, t in trainers.items()},
            producer=train.state_dict(),
            config=config,
            extra={"best_validation_mse": best},
        )

    def evaluation() -> None:
        metrics = validate(backbone, trainers, valid, validation_depths)
        for name, trainer in trainers.items():
            mse = metrics[f"{name}/validation_mse"]
            if mse < best[name]:
                best[name] = mse
                trainer.sae.save_pretrained(args.output / name / "best.pt")
        logger.log_metrics(metrics, step=lead.state.rows_trained)
        with (args.output / "validation.jsonl").open("a") as stream:
            stream.write(json.dumps({"train_tokens": lead.state.rows_trained, **metrics}) + "\n")
        print(json.dumps(metrics), flush=True)

    try:
        print(
            json.dumps(
                {
                    "status": "started",
                    "gpu": config["gpu"],
                    "sites": sites,
                    "train_tokens": train.total_tokens,
                    "wandb_url": logger.run.url,
                    "resume": bool(args.resume),
                }
            ),
            flush=True,
        )
        if not args.resume:
            evaluation()
            checkpoint()
        for batch in with_depth(train, depth):
            batch_start = time.monotonic()
            consume_rows(trainers, activation_rows(backbone, batch, tokenizer))
            training_seconds += time.monotonic() - batch_start
            if depth is not None:
                depths_since_log.append(batch["k"])
            tokens = lead.state.rows_trained
            assert all(trainer.state.rows_trained == tokens for trainer in trainers.values())
            if tokens - last_log >= args.log_tokens:
                metrics = {key: value for trainer in trainers.values() for key, value in trainer.metrics().items()}
                metrics.update(
                    train_tokens=float(tokens),
                    sequences_seen=float(train.position),
                    tokens_per_second=(tokens - initial_tokens) / max(time.monotonic() - start, 1e-6),
                    gpu_peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                )
                metrics["training_tokens_per_second"] = (tokens - initial_tokens) / max(training_seconds, 1e-6)
                if depths_since_log:
                    metrics["loop_depth_mean"] = float(np.mean(depths_since_log))
                    depths_since_log.clear()
                logger.log_metrics(metrics, step=tokens)
                print(json.dumps(metrics), flush=True)
                last_log = tokens
            if tokens - last_eval >= args.validation_every_tokens:
                evaluation()
                last_eval = tokens
            if time.monotonic() - last_save >= args.checkpoint_seconds:
                checkpoint()
                last_save = time.monotonic()
            if stopped:
                break
        completed = train.position == len(train.sequences) and not stopped
        if completed:
            finish_buffers(trainers)
            for trainer in trainers.values():
                assert trainer.state.rows_trained == train.total_tokens
                assert trainer.buffer.pending == 0
                assert all(parameter.grad is None for parameter in backbone.model.parameters())
            evaluation()
            for name, trainer in trainers.items():
                trainer.sae.save_pretrained(args.output / name / "final.pt")
        checkpoint()
        result = {
            "status": "completed" if completed else "interrupted",
            "sequences_seen": train.position,
            "train_tokens": {n: t.state.rows_trained for n, t in trainers.items()},
            "optimizer_steps": {n: t.step for n, t in trainers.items()},
            "seconds": time.monotonic() - start,
            "training_seconds": training_seconds,
            "sae_update_seconds": {n: t.state.wall_seconds for n, t in trainers.items()},
            "gpu_peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        }
        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        logger.run.summary.update(result)
        print(json.dumps(result), flush=True)
    finally:
        logger.finish()
    if stopped:
        raise SystemExit(75)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local backbone snapshot directory")
    parser.add_argument("--model-id", required=True, help="Hub ID of the backbone, recorded in the run config")
    parser.add_argument("--model-revision", help="Hub revision of the backbone, recorded in the run config")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dataset-revision", help="Hub revision of the sequence set, recorded in the run config")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--sites", nargs="+", help="Beta sites: prelude, t1, t2, t3, t4, core (T5), coda; defaults to core/coda"
    )
    parser.add_argument("--name")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--expansion", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--buffer-batches", type=int, default=8, help="Shuffle-buffer size in SAE batches")
    parser.add_argument("--fm-batch-size", type=int, default=16)
    parser.add_argument("--k-min", type=int, help="Alpha only; default the model's training range")
    parser.add_argument("--k-max", type=int, help="Alpha only; default the model's training range")
    parser.add_argument("--validation-k", type=int, nargs="+", help="Alpha; default every 4th K, k_max, inference_k")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--calibration-tokens", type=int, default=65536)
    parser.add_argument("--validation-every-tokens", type=int, default=50_000_000)
    parser.add_argument("--checkpoint-seconds", type=int, default=600)
    parser.add_argument("--log-tokens", type=int, default=131072)
    parser.add_argument("--wandb-project", default="riboloop-sae")
    parser.add_argument("--wandb-entity", help="W&B team or user (default: your W&B default entity)")
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")
    parser.add_argument("--wandb-group")
    parser.add_argument("--wandb-id")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke-sequences", type=int, default=0)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
