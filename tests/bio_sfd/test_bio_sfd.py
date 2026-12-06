"""Bio-SFD: task building, batch-invariant extraction, column scores, OFPC readouts and split discipline."""

import itertools
import json
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from riboloop_sae.bio_sfd.data import Task, build_task, expand, one_hot
from riboloop_sae.bio_sfd.extract import run_batch
from riboloop_sae.bio_sfd.ofpc import (
    best_threshold,
    column_auroc,
    column_spearman,
    group_draws,
    kmer_profile,
    run,
    window_onehot,
)
from riboloop_sae.bio_sfd.report import write


def write_json(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))


def test_build_task_sources(tmp_path):
    write_json(
        tmp_path / "cat.json",
        [
            {"id": "a", "sequence": "acgt", "label": "tRNA", "label_id": 0, "split": "train"},
            {"id": "b", "sequence": "GGUU", "label": "miRNA", "label_id": 1, "split": "validation"},
            {"id": "c", "sequence": "GGUA", "label": "miRNA", "label_id": 1, "split": "test"},
        ],
    )
    task = build_task("cat", {"family": "f", "file": "cat.json", "source": "category"}, tmp_path, 0)
    assert task.sequences["sequence"].tolist() == ["ACGU", "GGUU", "GGUA"]
    assert task.concepts == [{"name": "tRNA", "class": 0}, {"name": "miRNA", "class": 1}]
    assert task.rows["pos"].tolist() == [-1, -1, -1]

    write_json(
        tmp_path / "bin.json",
        [
            {"sequence": "ACGU", "label_input": i % 2, "split": s, "species": sp_}
            for i, (s, sp_) in enumerate(
                [
                    ("train", "homo"),
                    ("train", "homo"),
                    ("validation", "homo"),
                    ("validation", "homo"),
                    ("test", "homo"),
                    ("test", "oryza"),
                ]
            )
        ],
    )
    entry = {"family": "f", "file": "bin.json", "source": "binary", "label": "label_input", "concept": "site"}
    task = build_task("bin", entry | {"split_by": "species", "headline": "test/homo"}, tmp_path, 0)
    assert task.test_sets == ["test/homo", "test/oryza"] and task.concepts == [{"name": "site", "class": 1}]

    write_json(
        tmp_path / "pairs.json",
        [
            {"id": "p", "sequence": "GGAACC", "pairs": [5, 4, 2, 3, 1, 0], "split": s}
            for s in ("train", "validation", "test")
        ],
    )
    task = build_task("pair", {"family": "f", "file": "pairs.json", "source": "pairing"}, tmp_path, 0)
    assert task.level == "base" and task.rows["target"].tolist()[:6] == [1, 1, 0, 0, 1, 1]
    assert [c["class"] for c in task.concepts] == [1, 0]

    write_json(
        tmp_path / "react.json",
        [
            {"id": f"r{i}", "sequence": "ACG", "reactivity": [0.5, None, 1.5, None], "split": s}
            for i, s in enumerate(["train"] * 5 + ["validation", "TestS"])
        ],
    )
    entry = {"family": "f", "file": "react.json", "source": "reactivity", "concept": "r", "headline": "TestS"}
    task = build_task("react", entry | {"max_sequences": {"train": 2}}, tmp_path, 0)
    assert task.kind == "regression" and len(task.sequences) == 4
    assert task.rows["pos"].tolist() == [0, 2] * 4 and task.rows["target"].tolist()[:2] == [0.5, 1.5]


def test_expand_glob(tmp_path):
    for name in ("Binary-Binding-RBP-PUM2_K562.json", "Binary-Binding-RBP-UPF1_HepG2.json"):
        write_json(tmp_path / "bb" / name, [])
    tasks = expand("rbp", {"glob": "bb/Binary-Binding-RBP-*.json", "concept": "{name} binding"}, tmp_path)
    assert tasks["rbp_PUM2_K562"]["concept"] == "PUM2_K562 binding" and len(tasks) == 2


class Tokenizer:
    """Per-nucleotide tokenizer with <cls>=0, <eos>=1, <pad>=2 and bases 3-6."""

    cls_token_id, eos_token_id, pad_token_id = 0, 1, 2

    def __call__(self, sequences, padding, return_tensors):
        width = max(len(s) for s in sequences) + 2
        ids = torch.full((len(sequences), width), self.pad_token_id)
        mask = torch.zeros((len(sequences), width), dtype=torch.long)
        for i, s in enumerate(sequences):
            row = [self.cls_token_id, *("ACGU".index(c) + 3 for c in s), self.eos_token_id]
            ids[i, : len(row)] = torch.tensor(row)
            mask[i, : len(row)] = 1
        return {"input_ids": ids, "attention_mask": mask}


class Model(torch.nn.Module):
    """Embedding plus a causal running mean, so states depend on context but not on padding."""

    config = SimpleNamespace(num_recurrent_steps=3)

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.embed = torch.nn.Embedding(7, 4)
        self.core = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Linear(4, 4)])
        self.final_norm = torch.nn.LayerNorm(4)

    def forward(self, input_ids, attention_mask):
        x = self.embed(input_ids)
        x = x.cumsum(1) / torch.arange(1, x.shape[1] + 1)[None, :, None]
        for _ in range(3):
            x = self.core[1](x)  # the hook keeps the last of three calls
        return SimpleNamespace(last_hidden_state=self.final_norm(x))


def toy_sae(site: str, hook: str) -> tuple[dict, dict[str, torch.Tensor]]:
    generator = torch.Generator().manual_seed(len(site))
    weights = {
        "W_enc": torch.randn(4, 6, generator=generator),
        "b_enc": torch.zeros(6),
        "b_dec": torch.zeros(4),
        "W_dec": torch.randn(6, 4, generator=generator),
    }
    return {"site": site, "hook_module": hook, "sae": {"k": 2, "d_model": 4}}, weights


def test_extraction_is_batch_invariant_and_gathers_positions():
    model, tokenizer = Model().eval(), Tokenizer()
    saes = {"core": toy_sae("core", "core.1"), "coda": toy_sae("coda", "final_norm")}
    sequences = ["ACGUA", "GG", "UUUACG"]
    pooled, encoded, calls = run_batch(model, tokenizer, saes, sequences, "cpu")
    assert calls == {"core": 3, "coda": 1}
    for i, sequence in enumerate(sequences):
        alone, _, _ = run_batch(model, tokenizer, saes, [sequence], "cpu")
        for key, value in pooled.items():
            got = value.toarray()[i] if sp.issparse(value) else value[i]
            want = alone[key].toarray()[0] if sp.issparse(alone[key]) else alone[key][0]
            np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)
    x, acts = encoded["core"]
    assert ((acts > 0).sum(1) <= 2).all()
    np.testing.assert_allclose(pooled["core_sae_max"].toarray()[1], acts[5:7].amax(0).numpy(), rtol=1e-6)
    positions = [np.array([0, 4]), np.array([1]), np.array([2, 3, 5])]
    rows, _, _ = run_batch(model, tokenizer, saes, sequences, "cpu", positions)
    flat = np.r_[0, 4, 5 + 1, 7 + np.array([2, 3, 5])]
    np.testing.assert_allclose(rows["core_state"], x.numpy()[flat], rtol=1e-6)
    np.testing.assert_allclose(rows["coda_sae"].toarray(), encoded["coda"][1].numpy()[flat], rtol=1e-6)


def test_column_scores_match_sklearn_and_scipy_with_ties():
    rng = np.random.default_rng(0)
    dense = rng.integers(0, 4, (300, 9)).astype(float) * (rng.random((300, 9)) < 0.4)
    y = one_hot(rng.integers(0, 3, 300), [0, 1, 2])
    expected = np.array([[roc_auc_score(y[:, c], dense[:, j]) for c in range(3)] for j in range(9)])
    np.testing.assert_allclose(column_auroc(dense, y, chunk=4), expected)
    np.testing.assert_allclose(column_auroc(sp.csr_matrix(dense), y, chunk=4), expected)
    target = rng.normal(size=300).round(1)
    rho = np.array([spearmanr(dense[:, j], target).statistic for j in range(9)])
    np.testing.assert_allclose(column_spearman(dense, target, chunk=2), rho)
    np.testing.assert_allclose(column_spearman(sp.csr_matrix(dense), target, chunk=2), rho)
    signed = dense - 1.5
    np.testing.assert_allclose(column_spearman(signed, target)[:3], rho[:3])


def test_best_threshold_maximizes_f1():
    score = np.array([0.9, 0.8, 0.8, 0.3, 0.1])
    y = np.array([1, 1, 0, 0, 0])
    assert best_threshold(score, y) == 0.8  # tied 0.8s go together: F1 = 0.8 beats 0.9 alone (0.667)


def test_kmer_profile_and_window_onehot():
    sequence = "ACGUNACG"
    profile = kmer_profile(sequence)
    kmers = ["".join(p) for k in (1, 2, 3) for p in itertools.product("ACGU", repeat=k)]
    for k, start in ((1, 0), (2, 4), (3, 20)):
        counts = Counter(sequence[i : i + k] for i in range(len(sequence) - k + 1))
        want = [counts[m] / (len(sequence) - k + 1) for m in kmers[start : start + 4**k]]
        np.testing.assert_allclose(profile[start : start + 4**k], want, rtol=1e-6)
    onehot = window_onehot(["ACG", "UU"], np.array([0, 1]), np.array([1, 0])).reshape(2, 17, 5)
    assert onehot[0, 8].argmax() == 1 and onehot[0, 7].argmax() == 0 and onehot[0, 10].argmax() == 4
    assert onehot[1, 8].argmax() == 3 and onehot[1, 9].argmax() == 3 and onehot[1, 7].argmax() == 4


def test_group_draws_keep_groups_whole():
    groups = np.array([0, 0, 0, 1, 2, 2])
    for draw in group_draws(groups, 20, 1):
        picked = Counter(groups[draw])
        assert all(n % [3, 1, 2][g] == 0 for g, n in picked.items())
        assert len(np.unique(groups[draw])) <= 3


def toy_task(root, kind="multiclass", seed=0, shuffle_test=False, level="sequence"):
    """Synthetic task with planted SAE features. Multiclass: feature 5 marks class 1, feature 9 class 2.
    Binary: feature 3 marks class 1. Regression: feature 7 falls with the target. Base: feature 2 marks paired."""
    rng = np.random.default_rng(seed)
    splits = ["train"] * 240 + ["validation"] * 90 + ["test"] * 60 + ["test/other"] * 60
    n_seq = len(splits)
    sequences = pd.DataFrame(
        {
            "id": [f"s{i}" for i in range(n_seq)],
            "sequence": ["".join(rng.choice(list("ACGU"), int(rng.integers(20, 40)))) for _ in range(n_seq)],
        }
    )
    sequences["length"] = sequences["sequence"].str.len()
    if level == "base":
        seq = np.repeat(np.arange(n_seq), 6)
        pos = np.tile(np.arange(6), n_seq)
        split = np.asarray(splits)[seq]
    else:
        seq, pos, split = np.arange(n_seq), np.full(n_seq, -1), np.asarray(splits)
    n = len(seq)
    noise = np.random.default_rng(1)
    acts = noise.random((n, 16)) * (noise.random((n, 16)) < 0.3)
    if kind == "regression":
        truth = noise.normal(size=n)
        acts[:, 7] = np.maximum(0, 2 - truth + 0.3 * noise.normal(size=n))
        concepts, task_kind = [{"name": "affinity"}], "regression"
    else:
        k = {"multiclass": 3, "binary": 2}.get(kind, 2)
        truth = np.arange(n) % k
        concepts = (
            [{"name": n_, "class": c} for c, n_ in enumerate(["tRNA", "miRNA", "5S-rRNA"])]
            if kind == "multiclass"
            else [{"name": "paired", "class": 1}, {"name": "unpaired", "class": 0}]
            if level == "base"
            else [{"name": "bound", "class": 1}]
        )
        task_kind = "classification"
        if kind == "multiclass":
            acts[:, 5] = (truth == 1) * (2 + noise.random(n))
            acts[:, 9] = (truth == 2) * (1 + noise.random(n)) + (truth == 0) * noise.random(n) * 0.5
        else:
            acts[:, 3 if level == "sequence" else 2] = (truth == 1) * (1 + noise.random(n))
    target = truth.copy()
    if shuffle_test:
        test = np.char.startswith(split.astype(str), "test")
        target[test] = rng.permutation(target[test])
    rows = pd.DataFrame({"seq": seq, "pos": pos, "split": split, "target": target})
    task = Task("toy", "Toy", level, task_kind, concepts, ["test", "test/other"], sequences, rows)
    task.save(root)
    suffix = "sae" if level == "base" else "sae_max"
    sp.save_npz(root / f"core_{suffix}.npz", sp.csr_matrix(acts.astype(np.float32)))
    dense = noise.normal(size=(n, 8)).astype(np.float32)
    dense[:, 2] += truth
    if level == "base":
        np.save(root / "core_state.npy", dense)
    else:
        np.save(root / "core_mean.npy", dense)
        np.save(root / "core_max.npy", dense + 1)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_ofpc_multiclass_finds_planted_features_and_never_uses_test_labels(tmp_path):
    toy_task(tmp_path / "f")
    run(tmp_path / "f", tmp_path / "out", ["core"], n_boot=20, jobs=1)
    selection = pd.read_csv(tmp_path / "out" / "selection.csv")
    top = selection[selection["rank"] == 1].set_index("concept")["feature"]
    assert top["miRNA"] == 5 and top["5S-rRNA"] == 9
    per = pd.read_csv(tmp_path / "out" / "per_concept.csv")
    direct = per[(per["method"] == "feature_direct") & (per["concept"] == "miRNA") & (per["test_set"] == "test")]
    assert direct["auroc"].iloc[0] == 1.0 and direct["f1"].iloc[0] == 1.0
    summary = pd.read_csv(tmp_path / "out" / "summary.csv")
    assert {"dense_probe", "sae_probe", "feature_probe", "feature_direct", "neuron_direct"} <= set(summary["method"])
    assert summary.loc[summary["method"] == "dense_probe", "accuracy"].notna().all()

    toy_task(tmp_path / "shuffled", shuffle_test=True)
    run(tmp_path / "shuffled", tmp_path / "out2", ["core"], n_boot=20, jobs=1)
    pd.testing.assert_frame_equal(selection, pd.read_csv(tmp_path / "out2" / "selection.csv"))
    first = json.loads((tmp_path / "out" / "ofpc.json").read_text())["readouts"]
    second = json.loads((tmp_path / "out2" / "ofpc.json").read_text())["readouts"]
    for key in first:
        assert first[key]["thresholds"] == second[key]["thresholds"], key
        assert first[key]["fit"].get("C") == second[key]["fit"].get("C"), key


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_ofpc_binary_regression_and_base_level(tmp_path):
    toy_task(tmp_path / "bin", kind="binary")
    run(tmp_path / "bin", tmp_path / "bin_out", ["core"], n_boot=10, jobs=1)
    per = pd.read_csv(tmp_path / "bin_out" / "per_concept.csv")
    assert set(per["test_set"]) == {"test", "test/other"}
    assert per[(per["method"] == "feature_direct")]["feature"].eq(3).all()

    toy_task(tmp_path / "reg", kind="regression")
    run(tmp_path / "reg", tmp_path / "reg_out", ["core"], n_boot=10, jobs=1)
    per = pd.read_csv(tmp_path / "reg_out" / "per_concept.csv")
    direct = per[(per["method"] == "feature_direct") & (per["test_set"] == "test")].iloc[0]
    assert direct["feature"] == 7 and direct["sign"] == -1 and direct["spearman"] > 0.8
    assert np.isnan(direct["r2"]) and per.loc[per["method"] == "dense_probe", "r2"].notna().all()

    toy_task(tmp_path / "base", kind="pairing", level="base")
    run(tmp_path / "base", tmp_path / "base_out", ["core"], n_boot=10, jobs=1)
    selection = pd.read_csv(tmp_path / "base_out" / "selection.csv")
    assert selection.query("rank == 1 and concept == 'paired'")["feature"].iloc[0] == 2
    summary = pd.read_csv(tmp_path / "base_out" / "summary.csv")
    assert "control_probe" in set(summary["method"]) and "length_direct" not in set(summary["method"])


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_report_collects_tasks_and_labels(tmp_path):
    toy_task(tmp_path / "f")
    run(tmp_path / "f", tmp_path / "results" / "toy", ["core"], n_boot=10, jobs=1)
    labels = pd.DataFrame(
        {"site": "core", "feature": range(16), "name": [f"f{i}" for i in range(16)], "tier": "high"}
        | {"f1_test": 0.5, "description": "d"}
    )
    labels.to_parquet(tmp_path / "labels.parquet")
    atlas = write(tmp_path / "results", tmp_path / "labels.parquet")
    row = atlas.set_index("concept").loc["miRNA"]
    assert row["feature"] == 5 and row["label_name"] == "f5" and row["feature_direct"] == 1.0
    report = (tmp_path / "results" / "report.md").read_text()
    assert "## Concept to feature" in report and "f5" in report
    assert (
        json.loads((tmp_path / "results" / "atlas.json").read_text())["profiles"]["toy"]["core"]["miRNA"]["feature"]
        == 5
    )
    assert "| miRNA | core | 5 | f5 | high, F1 0.50 |" in report

    labels[["site", "feature", "name"]].to_csv(tmp_path / "plain.csv", index=False)
    atlas = write(tmp_path / "results", tmp_path / "plain.csv")
    assert atlas.set_index("concept").loc["miRNA", "label_name"] == "f5" and "label_tier" not in atlas
    assert "| miRNA | core | 5 | f5 |\n" in (tmp_path / "results" / "report.md").read_text()
    labels[["site", "feature"]].to_csv(tmp_path / "unnamed.csv", index=False)
    with pytest.raises(ValueError, match=r"missing \['name'\]"):
        write(tmp_path / "results", tmp_path / "unnamed.csv")
