"""One-Feature-Per-Concept (OFPC) probing of one concept task.

Each concept gets one SAE feature: the highest train AUROC (classification, positive direction) or the
highest train |Spearman| (regression, sign kept). Readouts per site:

  dense_probe     logistic (multinomial for >2 classes) or ridge regression on the FM state
                  (sequence level: mean-pooled; base level: the nucleotide's state)
  sae_probe       the same model on all SAE features (reference; skipped above --sae-budget train nonzeros)
  feature_probe   per-concept logistic or linear regression on the selected feature only
  feature_direct  the selected feature's activation (× sign for regression), no fitted weights
  neuron_direct   control: the single FM dimension (either sign) with the best train score
Site-free controls: control_probe (sequence: 1-3-mer frequencies + log length; base: one-hot ±8 window)
and length_direct (±log length, sequence level, when lengths vary).

Split use: features, signs and weights from train; C / ridge penalty (validation loss) and F1
thresholds (validation max-F1) from validation; every test set is scored once at the end. Intervals
resample test sequences (all rows of a sequence together). Outputs in <out>/: selection.csv,
per_concept.csv, summary.csv, contrasts.csv, profiles.json, scores.npz, ofpc.json.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, f1_score, log_loss, roc_auc_score

from riboloop_sae.bio_sfd.data import Task, one_hot

C_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
RIDGE_GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)  # ridge penalty per train row (alpha = value × n_train)
MAX_ITER = 5000
SAE_MAX_ITER = 1000  # all-SAE probe: ~0.8 s per L-BFGS iteration on 28k × 12k sparse rows
SAE_BUDGET = 300_000_000  # train nonzeros above which the all-SAE probe is skipped
TOP = 5
SEED = 20261105
WINDOW = 8
CONTRASTS = (
    ("feature_direct", "dense_probe"),
    ("feature_probe", "dense_probe"),
    ("sae_probe", "dense_probe"),
    ("feature_direct", "neuron_direct"),
)
CODES = np.full(256, 4, np.int64)
for _i, _b in enumerate(b"ACGU"):
    CODES[_b] = _i


@dataclass
class Readout:
    """Scores ([n_rows, n_concepts]) of one readout on validation and every test set."""

    method: str
    site: str
    scores: dict[str, np.ndarray]
    probabilistic: bool
    fitted: bool
    params: list[dict] = field(default_factory=list)  # one dict per concept
    fit: dict = field(default_factory=dict)


@dataclass
class Context:
    """Labels and split bookkeeping shared by every readout of one task."""

    kind: str
    classes: list[int]
    eval_splits: list[str]  # validation, headline test, other tests
    target: dict[str, np.ndarray]  # per split: class ids (classification) or train-standardized values
    y: dict[str, np.ndarray]  # per split: [n, n_concepts] 0/1 (classification) or [n, 1] values

    @property
    def multiclass(self) -> bool:
        return self.kind == "classification" and len(self.classes) > 2


# Column scores -------------------------------------------------------------------------------------


def sparse_ranks(x: sp.csc_matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tie-aware ranks (1-based, among all n rows) of the non-zeros of a non-negative CSC block.

    Zeros tie at the bottom with rank (zeros + 1) / 2. Returns (column, row, rank, zeros per column).
    """
    n, d = x.shape
    nnz = np.diff(x.indptr)
    zeros = n - nnz
    col = np.repeat(np.arange(d), nnz)
    order = np.lexsort((x.data, col))
    col, val, row = col[order], x.data[order], x.indices[order]
    within = np.arange(len(col)) - x.indptr[:-1][col] + 1
    new_run = np.r_[True, (np.diff(col) != 0) | (np.diff(val) != 0)]
    starts = np.flatnonzero(new_run)
    ends = np.r_[starts[1:], len(col)] - 1
    run = np.cumsum(new_run) - 1
    rank = zeros[col] + ((within[starts] + within[ends]) / 2)[run]
    return col, row, rank, zeros


def sparse_blocks(x: sp.spmatrix, chunk: int):
    """Column blocks of a non-negative sparse matrix as (start, column, row, rank, zeros)."""
    matrix = sp.csc_matrix(x)
    matrix.eliminate_zeros()
    if matrix.nnz and matrix.data.min() < 0:
        raise ValueError("sparse input must be non-negative")
    for start in range(0, matrix.shape[1], chunk):
        yield (start, *sparse_ranks(matrix[:, start : start + chunk]))


def column_auroc(x: np.ndarray | sp.spmatrix, y: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """[d, n_targets] tie-aware AUROC of every column of `x` ([n, d]) against every 0/1 column of `y`.

    Sparse input must be non-negative; its zeros are ranked without densifying.
    """
    y = np.asarray(y, np.float64)
    n1 = y.sum(0)
    n0 = len(y) - n1
    if (n1 == 0).any() or (n0 == 0).any():
        raise ValueError("every target column needs positives and negatives")
    out = np.empty((x.shape[1], y.shape[1]))
    if sp.issparse(x):
        for start, col, row, rank, zeros in sparse_blocks(x, chunk):
            width = len(zeros)
            for c in range(y.shape[1]):
                pos = y[row, c]
                rank_sum = np.bincount(col, pos * rank, width)
                rank_sum += (n1[c] - np.bincount(col, pos, width)) * (zeros + 1) / 2
                out[start : start + width, c] = (rank_sum - n1[c] * (n1[c] + 1) / 2) / (n1[c] * n0[c])
        return out
    dense = np.asarray(x)
    step = max(1, min(chunk, 2**28 // max(len(dense), 1)))  # cap the rank block at ~2 GB
    for start in range(0, dense.shape[1], step):
        ranks = rankdata(dense[:, start : start + step], axis=0)
        out[start : start + step] = (ranks.T @ y - n1 * (n1 + 1) / 2) / (n1 * n0)
    return out


def column_spearman(x: np.ndarray | sp.spmatrix, y: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """[d] Spearman correlation of every column of `x` with `y` (nan for constant columns)."""
    n = len(y)
    ry = rankdata(y) - (n + 1) / 2
    norm_y = np.linalg.norm(ry)
    out = np.full(x.shape[1], np.nan)
    if sp.issparse(x):
        for start, col, row, rank, zeros in sparse_blocks(x, chunk):
            width = len(zeros)
            cov = np.bincount(col, (rank - ((zeros + 1) / 2)[col]) * ry[row], width)
            sq = zeros * ((zeros + 1) / 2) ** 2 + np.bincount(col, rank**2, width) - n * ((n + 1) / 2) ** 2
            denom = np.sqrt(np.maximum(sq, 0)) * norm_y
            out[start : start + width] = np.divide(cov, denom, out=np.full(width, np.nan), where=denom > 1e-9)
        return out
    dense = np.asarray(x)
    step = max(1, min(chunk, 2**28 // max(n, 1)))
    for start in range(0, dense.shape[1], step):
        rx = rankdata(dense[:, start : start + step], axis=0) - (n + 1) / 2
        denom = np.linalg.norm(rx, axis=0) * norm_y
        out[start : start + rx.shape[1]] = np.divide(
            rx.T @ ry, denom, out=np.full(rx.shape[1], np.nan), where=denom > 1e-9
        )
    return out


def best_threshold(score: np.ndarray, y: np.ndarray) -> float:
    """Score cut (predict positive when score >= cut) with the highest F1 on these rows."""
    order = np.argsort(-score, kind="stable")
    s, lab = score[order], y[order]
    tp = np.cumsum(lab)
    f1 = 2 * tp / (np.arange(1, len(s) + 1) + lab.sum())
    ends = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]  # last row of each tied run
    return float(s[ends[np.argmax(f1[ends])]])


# Inputs ----------------------------------------------------------------------------------------------


def kmer_profile(sequence: str) -> np.ndarray:
    """1-, 2- and 3-mer frequencies (each k sums to 1 over windows) and log length."""
    code = CODES[np.frombuffer(sequence.encode(), np.uint8)]
    out = []
    for k in (1, 2, 3):
        windows = len(code) - k + 1
        counts = np.zeros(4**k)
        if windows > 0:
            parts = np.stack([code[j : j + windows] for j in range(k)])
            ok = (parts < 4).all(0)
            index = (parts * (4 ** np.arange(k - 1, -1, -1))[:, None]).sum(0)
            counts = np.bincount(index[ok], minlength=4**k) / windows
        out.append(counts)
    return np.concatenate([*out, [np.log(len(sequence))]]).astype(np.float32)


def window_onehot(sequences: list[str], seq: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """One-hot (A, C, G, U, other or outside) at offsets −WINDOW..+WINDOW around each nucleotide."""
    lengths = np.array([len(s) for s in sequences])
    offset = np.r_[0, np.cumsum(lengths)[:-1]]
    codes = CODES[np.frombuffer("".join(sequences).encode(), np.uint8)]
    at = pos[:, None] + np.arange(-WINDOW, WINDOW + 1)[None, :]
    inside = (at >= 0) & (at < lengths[seq][:, None])
    flat = np.clip(offset[seq][:, None] + at, 0, len(codes) - 1)
    window = np.where(inside, codes[flat], 4)
    return np.eye(5, dtype=np.float32)[window].reshape(len(seq), -1)


def standardize(xs: dict) -> dict:
    """Scale every split by the train mean and standard deviation."""
    mean, std = xs["train"].mean(0), xs["train"].std(0)
    std = np.where(std > 1e-8, std, 1.0)
    return {split: (x - mean) / std for split, x in xs.items()}


def max_abs(xs: dict) -> dict:
    """Scale sparse non-negative columns by their train maximum (keeps sparsity)."""
    top = np.asarray(xs["train"].max(0).todense()).ravel()
    scale = sp.diags(1.0 / np.where(top > 0, top, 1.0))
    return {split: sp.csr_matrix(x @ scale) for split, x in xs.items()}


# Fitted readouts --------------------------------------------------------------------------------------


def fit_logistic(xs: dict, y: dict, jobs: int, max_iter: int = MAX_ITER) -> tuple[LogisticRegression, dict]:
    """Logistic regression on train for each C in C_GRID; keep the lowest validation log-loss."""

    def one(c: float):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model = LogisticRegression(C=c, max_iter=max_iter).fit(xs["train"], y["train"])
        loss = log_loss(y["validation"], model.predict_proba(xs["validation"]), labels=model.classes_)
        return model, loss, any(issubclass(w.category, ConvergenceWarning) for w in caught)

    fits = Parallel(n_jobs=min(jobs, len(C_GRID)))(delayed(one)(c) for c in C_GRID)
    best = int(np.argmin([loss for _, loss, _ in fits]))
    record = {
        "C": C_GRID[best],
        "max_iter": max_iter,
        "val_log_loss": {str(c): round(float(loss), 6) for c, (_, loss, _) in zip(C_GRID, fits, strict=True)},
        "not_converged": [str(c) for c, (_, _, flag) in zip(C_GRID, fits, strict=True) if flag],
    }
    return fits[best][0], record


def fit_ridge(xs: dict, y: dict, jobs: int) -> tuple[Ridge, dict]:
    """Ridge regression on train for each penalty in RIDGE_GRID; keep the lowest validation MSE."""
    n = xs["train"].shape[0]

    def one(lam: float):
        model = Ridge(alpha=lam * n).fit(xs["train"], y["train"])
        return model, float(np.mean((model.predict(xs["validation"]) - y["validation"]) ** 2))

    fits = Parallel(n_jobs=min(jobs, len(RIDGE_GRID)))(delayed(one)(lam) for lam in RIDGE_GRID)
    best = int(np.argmin([mse for _, mse in fits]))
    record = {
        "penalty_per_row": RIDGE_GRID[best],
        "val_mse": {str(lam): round(mse, 6) for lam, (_, mse) in zip(RIDGE_GRID, fits, strict=True)},
    }
    return fits[best][0], record


def probe(method: str, site: str, xs: dict, ctx: Context, jobs: int, max_iter: int = MAX_ITER) -> Readout:
    """Dense, all-SAE or control probe: one model, scores for every concept."""
    if ctx.kind == "regression":
        ridge, record = fit_ridge(xs, ctx.target, jobs)
        return Readout(
            method, site, {s: ridge.predict(xs[s])[:, None] for s in ctx.eval_splits}, False, True, fit=record
        )
    model, record = fit_logistic(xs, ctx.target, jobs, max_iter)
    column = [int(np.flatnonzero(model.classes_ == c)[0]) for c in ctx.classes]
    scores = {s: model.predict_proba(xs[s])[:, column] for s in ctx.eval_splits}
    return Readout(method, site, scores, True, True, fit=record)


def single_feature(
    site: str, sae: dict, ctx: Context, names: list[str], jobs: int
) -> tuple[list[Readout], list[dict], dict]:
    """Select one feature per concept on train; return its direct and one-feature fitted readouts."""
    if ctx.kind == "classification":
        train_score = column_auroc(sae["train"], ctx.y["train"])
        order = np.argsort(-train_score, axis=0, kind="stable")[:TOP]
        sign = np.ones(len(names))
    else:
        train_score = column_spearman(sae["train"], ctx.y["train"][:, 0])[:, None]
        order = np.argsort(-np.nan_to_num(np.abs(train_score), nan=-1), axis=0, kind="stable")[:TOP]
        sign = np.where(train_score[order[0], np.arange(len(names))] < 0, -1.0, 1.0)
    candidates = np.unique(order)
    val_x = sae["validation"][:, candidates]
    if ctx.kind == "classification":
        val = column_auroc(val_x, ctx.y["validation"])
    else:
        val = column_spearman(val_x, ctx.y["validation"][:, 0])[:, None]
    fires = (sae["train"].tocsc()[:, candidates] > 0).toarray()
    selection = []
    for c, name in enumerate(names):
        for rank, f in enumerate(order[:, c], 1):
            i = int(np.flatnonzero(candidates == f)[0])
            row = {"site": site, "concept": name, "rank": rank, "feature": int(f)}
            row |= {"train_score": float(train_score[f, c]), "val_score": float(val[i, c])}
            if ctx.kind == "classification":
                pos = ctx.y["train"][:, c] == 1
                row |= {"train_fire_pos": float(fires[pos, i].mean()), "train_fire_neg": float(fires[~pos, i].mean())}
            else:
                row |= {"train_fire": float(fires[:, i].mean())}
            selection.append(row)
    chosen = order[0]
    column = {s: np.asarray(x.tocsc()[:, chosen].todense(), np.float64) for s, x in sae.items()}
    params = [
        {"feature": int(f), "sign": int(sign[c]), "train_score": float(train_score[f, c])} for c, f in enumerate(chosen)
    ]
    direct = Readout("feature_direct", site, {s: column[s] * sign for s in ctx.eval_splits}, False, False, params)

    def one(c: int):
        xs = standardize({s: column[s][:, [c]] for s in column})
        if ctx.kind == "classification":
            model, record = fit_logistic(xs, {s: ctx.y[s][:, c] for s in ("train", "validation")}, 1)
            scores = {s: model.predict_proba(xs[s])[:, 1] for s in ctx.eval_splits}
            return scores, record | {"coef": float(model.coef_[0, 0])}
        linear = LinearRegression().fit(xs["train"], ctx.y["train"][:, 0])
        return {s: linear.predict(xs[s]) for s in ctx.eval_splits}, {"coef": float(linear.coef_[0])}

    fits = Parallel(n_jobs=min(jobs, len(names)))(delayed(one)(c) for c in range(len(names)))
    scores = {s: np.stack([f[0][s] for f in fits], 1) for s in ctx.eval_splits}
    records = [p | rec for p, (_, rec) in zip(params, fits, strict=True)]
    fitted = Readout("feature_probe", site, scores, ctx.kind == "classification", True, records)
    return [direct, fitted], selection, feature_profiles(column, chosen, sign, ctx, names)


def signed_direct(method: str, site: str, xs: dict, ctx: Context, sources: list[str]) -> Readout:
    """Best single column per concept by train AUROC / Spearman in either direction; score = sign × value."""
    if ctx.kind == "classification":
        a = column_auroc(xs["train"], ctx.y["train"])
        strength, direction = np.maximum(a, 1 - a), np.where(a >= 0.5, 1.0, -1.0)
    else:
        rho = column_spearman(xs["train"], ctx.y["train"][:, 0])[:, None]
        strength, direction = np.nan_to_num(np.abs(rho), nan=-1), np.where(rho >= 0, 1.0, -1.0)
    pick = np.argmax(strength, axis=0)
    sign = direction[pick, np.arange(strength.shape[1])]
    params = [
        {"source": sources[p], "sign": int(s), "train_score": float(strength[p, c])}
        for c, (p, s) in enumerate(zip(pick, sign, strict=True))
    ]
    return Readout(method, site, {s: xs[s][:, pick] * sign for s in ctx.eval_splits}, False, False, params)


def feature_profiles(column: dict, chosen: np.ndarray, sign: np.ndarray, ctx: Context, names: list[str]) -> dict:
    """Activation summaries of each selected feature on the headline test set (for figures).

    Bins: exact zero, then 24 equal bins up to the 99.5th percentile of the non-zero activations.
    Classification: share of positives / negatives per bin. Regression: rows and mean target per bin.
    """
    split = ctx.eval_splits[1]
    out = {}
    for c, name in enumerate(names):
        a = column[split][:, c]
        top = float(np.percentile(a[a > 0], 99.5)) if (a > 0).any() else 1.0
        edges = np.linspace(0, top, 25)
        entry: dict[str, Any] = {"feature": int(chosen[c]), "sign": int(sign[c]), "edges": edges.round(5).tolist()}
        clipped = np.minimum(a, top)
        if ctx.kind == "classification":
            for label, keep in (("pos", ctx.y[split][:, c] == 1), ("neg", ctx.y[split][:, c] == 0)):
                v = clipped[keep]
                counts = [int((v == 0).sum()), *np.histogram(v[v > 0], edges)[0].tolist()]
                entry[label] = (np.asarray(counts) / max(len(v), 1)).round(5).tolist()
        else:
            target = ctx.y[split][:, 0]
            bins = np.where(a == 0, 0, np.clip(np.searchsorted(edges, clipped, side="left"), 1, 24))
            entry["count"] = np.bincount(bins, minlength=25).tolist()
            sums = np.bincount(bins, target, minlength=25)
            entry["mean_target"] = [float(s / n) if n else None for s, n in zip(sums, entry["count"], strict=True)]
        out[name] = entry
    return out


# Evaluation -------------------------------------------------------------------------------------------


def metrics(
    scores: np.ndarray, rows: np.ndarray, ctx: Context, split: str, thresholds: np.ndarray | None, readout: Readout
) -> dict[str, Any]:
    """Per-concept metric arrays ([n_concepts]) and task-level metrics on the given rows of one test set."""
    s, y = scores[rows], ctx.y[split][rows]
    out: dict[str, Any] = {}
    if ctx.kind == "classification":
        assert thresholds is not None
        per = {k: np.full(y.shape[1], np.nan) for k in ("auroc", "auprc", "f1", "precision", "recall")}
        for c in range(y.shape[1]):
            if not 0 < y[:, c].sum() < len(y):
                continue
            hit = s[:, c] >= thresholds[c]
            tp = float((hit & (y[:, c] == 1)).sum())
            precision, recall = tp / max(float(hit.sum()), 1.0), tp / float(y[:, c].sum())
            per["auroc"][c] = roc_auc_score(y[:, c], s[:, c])
            per["auprc"][c] = average_precision_score(y[:, c], s[:, c])
            per["f1"][c] = 2 * precision * recall / max(precision + recall, 1e-12)
            per["precision"][c], per["recall"][c] = precision, recall
        out |= per
        if ctx.multiclass and readout.probabilistic:
            pred, truth = np.asarray(ctx.classes)[s.argmax(1)], ctx.target[split][rows]
            out["accuracy"] = float((pred == truth).mean())
            out["multiclass_f1"] = float(f1_score(truth, pred, average="macro", labels=ctx.classes))
        return out
    t, p = y[:, 0], s[:, 0]
    varies = np.ptp(p) > 0 and np.ptp(t) > 0
    out["spearman"] = np.array([spearmanr(p, t).statistic if varies else np.nan])
    out["pearson"] = np.array([pearsonr(p, t).statistic if varies else np.nan])
    out["r2"] = np.array([1 - np.sum((t - p) ** 2) / np.sum((t - t.mean()) ** 2) if readout.fitted else np.nan])
    return out


def group_draws(groups: np.ndarray, n_boot: int, seed: int) -> list[np.ndarray]:
    """Row indices of `n_boot` resamples of whole groups (sequences), with replacement."""
    codes, inverse = np.unique(groups, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    counts = np.bincount(inverse, minlength=len(codes))
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(codes), len(codes))
        if (counts == 1).all():
            draws.append(order[pick])
            continue
        size = counts[pick]
        offset = np.arange(size.sum()) - np.repeat(np.cumsum(size) - size, size)
        draws.append(order[np.repeat(starts[pick], size) + offset])
    return draws


def bootstrap(readout: Readout, ctx: Context, split: str, thresholds, draws: list[np.ndarray]) -> dict[str, np.ndarray]:
    runs = [metrics(readout.scores[split], d, ctx, split, thresholds, readout) for d in draws]
    return {key: np.stack([np.asarray(r[key]) for r in runs]) for key in runs[0]}


def nanmean(values: np.ndarray, axis: int | None = None) -> Any:
    """Mean ignoring undefined values; all-undefined gives nan without a warning (e.g. R² of a direct readout)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(values, axis=axis)


def interval(values: np.ndarray) -> tuple[Any, Any]:
    """Percentile 95% bootstrap interval (per column for 2-D input), ignoring undefined resamples."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanpercentile(values, [2.5, 97.5], axis=0)
    return lo, hi


# Driver -------------------------------------------------------------------------------------------------


def context(task: Task, index: dict[str, np.ndarray]) -> Context:
    raw = task.rows["target"].to_numpy()
    eval_splits = ["validation", *task.test_sets]
    if task.kind == "classification":
        classes = [int(c["class"]) for c in task.concepts]
        target = {s: raw[i].astype(int) for s, i in index.items()}
        return Context(task.kind, classes, eval_splits, target, {s: one_hot(target[s], classes) for s in index})
    train = raw[index["train"]].astype(float)
    mean, std = train.mean(), train.std() or 1.0
    values = {s: (raw[i].astype(float) - mean) / std for s, i in index.items()}
    return Context(task.kind, [], eval_splits, values, {s: v[:, None] for s, v in values.items()})


def site_readouts(features: Path, task: Task, site: str, index: dict, ctx: Context, jobs: int, sae_budget: int):
    """All readouts of one SAE site, the selection rows, the feature profiles and any skipped probe."""
    base = task.level == "base"
    names = [c["name"] for c in task.concepts]
    sae_all = sp.load_npz(features / (f"{site}_sae.npz" if base else f"{site}_sae_max.npz")).tocsr()
    sae = {s: sae_all[i] for s, i in index.items()}
    del sae_all
    readouts, selection, profiles = single_feature(site, sae, ctx, names, jobs)
    kinds = ["state"] if base else ["mean", "max"]
    dense = {k: np.load(features / f"{site}_{k}.npy", mmap_mode="r") for k in kinds}
    first = {s: np.asarray(dense[kinds[0]][i], np.float64) for s, i in index.items()}
    readouts.append(probe("dense_probe", site, standardize(first), ctx, jobs))
    del first
    both = {s: np.hstack([np.asarray(dense[k][i]) for k in kinds]) for s, i in index.items()}
    sources = [f"{k}:{d}" for k in kinds for d in range(dense[kinds[0]].shape[1])]
    readouts.append(signed_direct("neuron_direct", site, both, ctx, sources))
    del both
    skipped = None
    if sae["train"].nnz <= sae_budget:
        readouts.append(probe("sae_probe", site, max_abs(sae), ctx, jobs, SAE_MAX_ITER))
    else:
        skipped = f"{sae['train'].nnz} train nonzeros > budget {sae_budget}"
    return readouts, selection, profiles, skipped


def run(features: Path, out: Path, sites: list[str], n_boot: int, jobs: int, sae_budget: int = SAE_BUDGET) -> None:
    start = time.time()
    task = Task.load(features)
    rows = task.rows
    names = [c["name"] for c in task.concepts]
    index = {s: np.flatnonzero(rows["split"].to_numpy() == s) for s in task.splits()}
    ctx = context(task, index)
    readouts: list[Readout] = []
    selection: list[dict] = []
    profiles: dict[str, dict] = {}
    skipped: dict[str, str] = {}
    for site in sites:
        found, chosen, prof, skip = site_readouts(features, task, site, index, ctx, jobs, sae_budget)
        readouts += found
        selection += chosen
        profiles[site] = prof
        if skip:
            skipped[f"sae_probe/{site}"] = skip
        print(f"{site}: readouts fitted, {time.time() - start:.0f}s", flush=True)
    sequences = task.sequences["sequence"].tolist()
    seq, pos = rows["seq"].to_numpy(), rows["pos"].to_numpy()
    if task.level == "base":
        control = window_onehot(sequences, seq, pos)
    else:
        control = np.stack([kmer_profile(s) for s in sequences])[seq]
    readouts.append(probe("control_probe", "-", standardize({s: control[i] for s, i in index.items()}), ctx, jobs))
    del control
    length = np.log(task.sequences["length"].to_numpy(np.float64))[seq][:, None]
    if task.level == "sequence" and np.ptp(length[index["train"]]) > 0:
        xs = {s: length[i] for s, i in index.items()}
        readouts.append(signed_direct("length_direct", "-", xs, ctx, ["log_length"]))

    # Every choice above used train or validation only; the test rows are scored from here on.
    thresholds: dict[tuple[str, str], np.ndarray | None] = {}
    for r in readouts:
        v, yv = r.scores["validation"], ctx.y["validation"]
        cuts = [best_threshold(v[:, c], yv[:, c]) for c in range(len(names))] if ctx.kind == "classification" else None
        thresholds[(r.method, r.site)] = None if cuts is None else np.array(cuts)
    draws = {s: group_draws(seq[index[s]], n_boot, SEED) for s in task.test_sets}
    work = [(r, s) for r in readouts for s in task.test_sets]
    boots = Parallel(n_jobs=jobs)(
        delayed(bootstrap)(r, ctx, s, thresholds[(r.method, r.site)], draws[s]) for r, s in work
    )
    tables = summarize(task, ctx, index, work, boots, thresholds, sites)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(selection).to_csv(out / "selection.csv", index=False)
    for name, frame in tables.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    (out / "profiles.json").write_text(json.dumps(profiles))
    arrays: dict[str, Any] = {f"{r.method}__{r.site}__{s}": r.scores[s] for r in readouts for s in task.test_sets}
    arrays |= {f"target__{s}": ctx.target[s] for s in task.test_sets}
    np.savez_compressed(out / "scores.npz", **arrays)
    record = {
        "task": task.name,
        "family": task.family,
        "level": task.level,
        "kind": task.kind,
        "concepts": task.concepts,
        "test_sets": task.test_sets,
        "split_rows": {s: int(len(i)) for s, i in index.items()},
        "split_sequences": {s: int(len(np.unique(seq[i]))) for s, i in index.items()},
        "sites": sites,
        "C_grid": list(C_GRID),
        "ridge_grid": list(RIDGE_GRID),
        "n_boot": n_boot,
        "seed": SEED,
        "skipped": skipped,
        "readouts": {
            f"{r.method}/{r.site}": {
                "fit": r.fit,
                "params": r.params,
                "thresholds": None if (cut := thresholds[(r.method, r.site)]) is None else cut.tolist(),
            }
            for r in readouts
        },
        "seconds": round(time.time() - start, 1),
    }
    (out / "ofpc.json").write_text(json.dumps(record, indent=2, default=float))
    headline = tables["summary"][tables["summary"]["test_set"] == task.test_sets[0]]
    print(headline.round(4).to_string(index=False), flush=True)


def summarize(task: Task, ctx: Context, index: dict, work: list, boots: list, thresholds: dict, sites: list[str]):
    """per_concept, summary and contrasts tables from point estimates and bootstrap draws."""
    names = [c["name"] for c in task.concepts]
    classification = ctx.kind == "classification"
    keys = ("auroc", "auprc", "f1", "precision", "recall") if classification else ("spearman", "pearson", "r2")
    with_ci = keys[:3]
    per_concept, summary = [], []
    macro_boot: dict[tuple, dict[str, np.ndarray]] = {}
    for (r, split), boot in zip(work, boots, strict=True):
        cut = thresholds[(r.method, r.site)]
        point = metrics(r.scores[split], np.arange(len(index[split])), ctx, split, cut, r)
        for c, name in enumerate(names):
            entry: dict[str, Any] = {"method": r.method, "site": r.site, "concept": name, "test_set": split}
            entry["n"] = len(index[split])
            if classification:
                entry["n_pos"] = int(ctx.y[split][:, c].sum())
            entry |= {k: point[k][c] for k in keys}
            for k in with_ci:
                entry[f"{k}_lo"], entry[f"{k}_hi"] = interval(boot[k][:, c])
            if cut is not None:
                entry["threshold"] = cut[c]
            if r.params:
                entry |= {k: v for k, v in r.params[c].items() if k in ("feature", "source", "sign", "C", "coef")}
            per_concept.append(entry)
        key = (r.method, r.site, split)
        macro_boot[key] = {k: nanmean(boot[k], 1) for k in with_ci}
        overall: dict[str, Any] = {"method": r.method, "site": r.site, "test_set": split}
        for k in with_ci:
            overall[f"macro_{k}"] = float(nanmean(point[k]))
            overall[f"macro_{k}_lo"], overall[f"macro_{k}_hi"] = interval(macro_boot[key][k])
        for k in ("accuracy", "multiclass_f1"):
            if k in point:
                overall[k] = point[k]
                overall[f"{k}_lo"], overall[f"{k}_hi"] = interval(boot[k])
        summary.append(overall)
    macro = {(s["method"], s["site"], s["test_set"]): s for s in summary}
    contrasts = []
    for site in sites:
        for split in task.test_sets:
            for a, b in CONTRASTS:
                if (a, site, split) not in macro or (b, site, split) not in macro:
                    continue
                for k in with_ci:
                    lo, hi = interval(macro_boot[(a, site, split)][k] - macro_boot[(b, site, split)][k])
                    diff = macro[(a, site, split)][f"macro_{k}"] - macro[(b, site, split)][f"macro_{k}"]
                    contrasts.append(
                        {"site": site, "test_set": split, "readout": a, "baseline": b, "metric": f"macro_{k}"}
                        | {"difference": diff, "lo": lo, "hi": hi}
                    )
    return {
        "per_concept": pd.DataFrame(per_concept),
        "summary": pd.DataFrame(summary),
        "contrasts": pd.DataFrame(contrasts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, required=True, help="One task directory written by bio_sfd.extract")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sites", nargs="+", help="SAE sites to read (default: every site extract wrote)")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--sae-budget", type=int, default=SAE_BUDGET, help="Skip the all-SAE probe above this nnz")
    args = parser.parse_args()
    sites = args.sites or list(json.loads((args.features / "extract.json").read_text())["sae"])
    run(args.features, args.out, sites, args.n_boot, args.jobs, args.sae_budget)


if __name__ == "__main__":
    main()
