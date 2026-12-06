from argparse import Namespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from riboloop.tokenization_riboloop import RiboLoopTokenizer

from riboloop_sae.train_sae import (
    LoopDepth,
    RNABatches,
    check_hooks,
    consume_rows,
    finish_buffers,
    make_backbone,
    make_trainers,
    nucleotide_mask,
    readouts,
    validate,
    with_depth,
)


def write_sequences(path, sequences):
    pq.write_table(pa.table({"sequence": sequences, "length": list(map(len, sequences))}), path)
    return path


def test_rna_source_one_pass_resume_and_no_special_tokens(tmp_path):
    sequences = ["ACGU", "G" * 20, "AU", "NRYGCU", "A" * 1022]
    write_sequences(tmp_path / "data.parquet", sequences)
    tokenizer = RiboLoopTokenizer()
    source = RNABatches(tmp_path / "data.parquet", tokenizer, 2, 42)
    assert source.total_tokens == sum(map(len, sequences))
    iterator = iter(source)
    first = next(iterator)
    saved = source.state_dict()
    remaining = list(iterator)
    resumed = RNABatches(tmp_path / "data.parquet", tokenizer, 2, 42)
    resumed.load_state_dict(saved)
    for actual, expected in zip(resumed, remaining, strict=True):
        assert torch.equal(actual["input_ids"], expected["input_ids"])
    assert sum(int(nucleotide_mask(batch, tokenizer).sum()) for batch in [first, *remaining]) == source.total_tokens
    assert len(list(source)) == 0


def test_loop_depth_is_reproducible_and_stays_in_range():
    depth = LoopDepth(4, 20, 2.0, 2.0, 42)
    draws = [depth(position) for position in range(1, 4001)]
    assert draws == [LoopDepth(4, 20, 2.0, 2.0, 42)(position) for position in range(1, 4001)]
    assert min(draws) == 4 and max(draws) == 20
    assert abs(np.mean(draws) - 12) < 0.3
    assert LoopDepth(5, 5, 2.0, 2.0, 0)(7) == 5
    with pytest.raises(ValueError):
        LoopDepth(8, 4, 2.0, 2.0, 0)


def test_with_depth_attaches_sampled_or_fixed_k(tmp_path):
    path = write_sequences(tmp_path / "data.parquet", ["ACGU", "GGC", "AUAU", "CC", "G"])
    tokenizer = RiboLoopTokenizer()
    depth = LoopDepth(4, 16, 2.0, 2.0, 42)
    source = RNABatches(path, tokenizer, 2, 42)
    sampled = [batch["k"] for batch in with_depth(source, depth)]
    assert sampled == [depth(position) for position in (2, 4, 5)]
    source.position = 0
    assert [batch["k"] for batch in with_depth(source, 12)] == [12, 12, 12]
    source.position = 0
    assert all("k" not in batch for batch in with_depth(source, None))


def test_alpha_and_beta_hooks_and_depth_validation(tmp_path, tiny_alpha, tiny_beta):
    pytest.importorskip("saeflow")
    path = write_sequences(tmp_path / "data.parquet", ["ACGUAGC", "GGCAU", "AUAUGGCC", "CCG", "GAUC"])
    tokenizer = RiboLoopTokenizer()
    args = Namespace(expansion=2, top_k=4, device="cpu", batch_size=8, buffer_batches=2, seed=42, lr=1e-5)

    alpha = tiny_alpha
    assert readouts(alpha) == {"final": "emb_layer_norm_after"}
    backbone = make_backbone(alpha, ["final"], "cpu", torch.float32)
    source = RNABatches(path, tokenizer, 2, 42)
    batch = next(with_depth(source, LoopDepth(2, 4, 2.0, 2.0, 42)))
    checks = check_hooks(backbone, batch, tokenizer)
    assert checks["loop_calls_per_forward"] == batch["k"]
    assert checks["final_matches_model_output"]
    trainers = make_trainers(16, args, ["final"])
    metrics = validate(backbone, trainers, source, [2, 4])
    assert metrics["final/validation_mse"] == pytest.approx(
        (metrics["final/k2/validation_mse"] + metrics["final/k4/validation_mse"]) / 2
    )
    assert metrics["final/validation_tokens"] == source.total_tokens
    assert metrics["final/k2/validation_mse"] != metrics["final/k4/validation_mse"]

    beta = tiny_beta
    assert readouts(beta) == {
        "prelude": "prelude.0",
        **dict.fromkeys(("t1", "t2", "t3", "t4", "core"), "core.5"),
        "coda": "final_norm",
    }
    backbone = make_backbone(beta, list(readouts(beta)), "cpu", torch.float32)
    source.position = 0
    checks = check_hooks(backbone, next(iter(source)), tokenizer)
    assert checks["loop_calls_per_forward"] == 5
    assert all(checks[f"{site}_matches_next_core_input"] for site in ("prelude", "t1", "t2", "t3", "t4"))
    assert checks["core_matches_coda_input"] and checks["coda_matches_model_output"]
    metrics = validate(backbone, make_trainers(16, args, ["core", "coda"]), source)
    assert {"core/validation_ev", "coda/validation_l0"} <= metrics.keys()
    assert not any("/k" in key for key in metrics)


@pytest.mark.gpu
def test_real_gpu_tail_and_checkpoint_resume(tmp_path):
    import saeflow as sf

    assert torch.cuda.is_available(), "This acceptance test requires a real GPU"
    args = Namespace(expansion=16, top_k=4, device="cuda", batch_size=8, buffer_batches=8, seed=42, lr=1e-5)
    sites = ["core", "coda"]
    sf.seed_everything(42)
    trainers = make_trainers(8, args, sites)
    rows = {name: torch.randn(83, 8, device="cuda") for name in trainers}
    consume_rows(trainers, {name: value[:70] for name, value in rows.items()})
    manager = sf.CheckpointManager(tmp_path, keep_best=False)
    manager.save(step=8, trainers={name: trainer.state_dict() for name, trainer in trainers.items()})
    consume_rows(trainers, {name: value[70:] for name, value in rows.items()})
    finish_buffers(trainers)
    expected = {
        name: {key: value.detach().clone() for key, value in trainer.sae.state_dict().items()}
        for name, trainer in trainers.items()
    }
    restored = make_trainers(8, args, sites)
    payload = manager.load()
    for name, trainer in restored.items():
        trainer.load_state_dict(payload.trainers[name])
    consume_rows(restored, {name: value[70:] for name, value in rows.items()})
    finish_buffers(restored)
    for name, trainer in restored.items():
        assert trainer.state.rows_trained == 83
        assert trainer.step == 11
        assert trainer.buffer.pending == 0
        for key, value in trainer.sae.state_dict().items():
            torch.testing.assert_close(value, expected[name][key], rtol=0, atol=0)
        assert np.isfinite(trainer.last_metrics["loss"])
