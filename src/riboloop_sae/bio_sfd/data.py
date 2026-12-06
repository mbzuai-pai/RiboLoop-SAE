"""Concept tasks from RNA-Scope files, with their released train/validation/test splits.

A task has sequences (what the model reads) and rows (what is labelled): one row per sequence at the
sequence level, one row per labelled nucleotide at the base level. Classification rows carry an integer
class and each concept is one class (one-vs-rest); regression rows carry a float target.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

FIT_SPLITS = ("train", "validation")
MAX_LENGTH = 1022  # backbone context minus <cls> and <eos>


@dataclass
class Task:
    name: str
    family: str
    level: str  # "sequence" or "base"
    kind: str  # "classification" or "regression"
    concepts: list[dict]  # {"name", "class"} (classification) or {"name"} (regression)
    test_sets: list[str]  # headline first
    sequences: pd.DataFrame  # id, sequence, length
    rows: pd.DataFrame  # seq (row of `sequences`), pos (-1 at the sequence level), split, target

    def save(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        self.sequences.to_parquet(out / "sequences.parquet", index=False)
        self.rows.to_parquet(out / "rows.parquet", index=False)
        fields = ("name", "family", "level", "kind", "concepts", "test_sets")
        (out / "task.json").write_text(json.dumps({k: getattr(self, k) for k in fields}, indent=2))

    @classmethod
    def load(cls, path: Path) -> Task:
        meta = json.loads((path / "task.json").read_text())
        return cls(
            **meta, sequences=pd.read_parquet(path / "sequences.parquet"), rows=pd.read_parquet(path / "rows.parquet")
        )

    def splits(self) -> list[str]:
        return [*FIT_SPLITS, *self.test_sets]


def load_config(path: Path) -> tuple[dict, dict[str, dict]]:
    """Global settings and one entry per task; a `glob` entry expands to one task per matching file."""
    config = yaml.safe_load(path.read_text())
    return config, config["tasks"]


def expand(name: str, entry: dict, root: Path) -> dict[str, dict]:
    if "glob" not in entry:
        return {name: entry}
    out = {}
    for file in sorted(root.glob(entry["glob"])):
        short = file.stem.rsplit("-", 1)[-1]
        out[f"{name}_{short}"] = {
            **entry,
            "file": str(file.relative_to(root)),
            "concept": entry["concept"].format(name=short),
        }
    return out


def normalize(sequence: str) -> str:
    return sequence.strip().upper().replace("T", "U")


def build_task(name: str, entry: dict, root: Path, seed: int) -> Task:
    """Read one task file and turn it into sequences and labelled rows."""
    records = json.loads((root / entry["file"]).read_text())
    frame = pd.DataFrame(records)
    frame["sequence"] = frame["sequence"].map(normalize)
    if "split_by" in entry:
        test = frame["split"] == "test"
        frame.loc[test, "split"] = "test/" + frame.loc[test, entry["split_by"]].astype(str)
    if "max_sequences" in entry:
        rng = np.random.default_rng(seed)
        keep = np.ones(len(frame), bool)
        for split, cap in entry["max_sequences"].items():
            idx = np.flatnonzero(frame["split"].to_numpy() == split)
            if len(idx) > cap:
                keep[np.setdiff1d(idx, rng.choice(idx, cap, replace=False))] = False
        frame = frame[keep].reset_index(drop=True)
    if (frame["sequence"].str.len() > MAX_LENGTH).any():
        raise ValueError(f"{name}: sequences longer than {MAX_LENGTH} nt need a truncation policy")
    test_sets = sorted(set(frame["split"]) - set(FIT_SPLITS))
    headline = entry.get("headline", "test")
    if headline not in test_sets or not set(FIT_SPLITS) <= set(frame["split"]):
        raise ValueError(f"{name}: splits {sorted(set(frame['split']))} lack train/validation or headline {headline}")
    test_sets = [headline, *[t for t in test_sets if t != headline]]
    ids = frame["id"].astype(str) if "id" in frame else frame.index.astype(str)
    sequences = pd.DataFrame({"id": ids, "sequence": frame["sequence"], "length": frame["sequence"].str.len()})
    source = entry["source"]
    level, kind = "sequence", "classification"
    seq = np.arange(len(frame))
    if source == "category":
        pairs = frame[["label", "label_id"]].drop_duplicates().sort_values("label_id")
        if pairs["label_id"].tolist() != list(range(len(pairs))) or pairs["label"].duplicated().any():
            raise ValueError(f"{name}: label_id must be 0..K-1 and one-to-one with label")
        concepts = [{"name": str(n), "class": int(c)} for n, c in zip(pairs["label"], pairs["label_id"], strict=True)]
        rows = pd.DataFrame({"seq": seq, "pos": -1, "split": frame["split"], "target": frame["label_id"].astype(int)})
    elif source == "binary":
        target = frame[entry["label"]].astype(int)
        if set(target) != {0, 1}:
            raise ValueError(f"{name}: binary label {entry['label']} must be 0/1")
        concepts = [{"name": entry["concept"], "class": 1}]
        rows = pd.DataFrame({"seq": seq, "pos": -1, "split": frame["split"], "target": target})
    elif source == "regression":
        kind = "regression"
        concepts = [{"name": entry["concept"]}]
        rows = pd.DataFrame(
            {"seq": seq, "pos": -1, "split": frame["split"], "target": frame[entry["target"]].astype(float)}
        )
    elif source == "pairing":
        level = "base"
        concepts = [{"name": "paired nucleotide", "class": 1}, {"name": "unpaired nucleotide", "class": 0}]
        rows = base_rows(frame, [paired(p) for p in frame["pairs"]])
    elif source == "reactivity":
        level, kind = "base", "regression"
        concepts = [{"name": entry["concept"]}]
        values = [
            np.array([np.nan if v is None else v for v in r[:n]], float)
            for r, n in zip(frame["reactivity"], sequences["length"], strict=True)
        ]
        rows = base_rows(frame, values)
    else:
        raise ValueError(f"{name}: unknown source {source}")
    return Task(name, entry["family"], level, kind, concepts, test_sets, sequences, rows.reset_index(drop=True))


def paired(pairs: list[int]) -> np.ndarray:
    """1 where position i pairs with another position, 0 where pairs[i] == i (unpaired)."""
    partner = np.asarray(pairs)
    i = np.arange(len(partner))
    if not ((partner == i) | (partner[partner] == i)).all():
        raise ValueError("pair list is not symmetric")
    return (partner != i).astype(int)


def base_rows(frame: pd.DataFrame, values: list[np.ndarray]) -> pd.DataFrame:
    """One row per nucleotide with a defined value (NaN values are dropped)."""
    parts = []
    for s, (split, value) in enumerate(zip(frame["split"], values, strict=True)):
        if len(value) != len(frame["sequence"].iloc[s]):
            raise ValueError(f"row {s}: {len(value)} values for {len(frame['sequence'].iloc[s])} nucleotides")
        pos = np.flatnonzero(~np.isnan(value.astype(float)))
        parts.append(pd.DataFrame({"seq": s, "pos": pos, "split": split, "target": value[pos]}))
    return pd.concat(parts, ignore_index=True)


def one_hot(target: np.ndarray, classes: list[int]) -> np.ndarray:
    """[n, n_concepts] 0/1 matrix: column j is target == classes[j]."""
    return (np.asarray(target)[:, None] == np.asarray(classes)[None, :]).astype(np.int8)
