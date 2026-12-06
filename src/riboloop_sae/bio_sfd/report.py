"""Collect OFPC results of many tasks into one concept atlas.

Reads every <results>/<task>/ofpc.json and writes, in <results>/:

  atlas.csv           one row per concept and site: the selected feature, its train / validation scores and
                      headline-test score with interval, next to the dense probe and the controls
  per_concept_all.csv every task's per_concept.csv with task and family columns (all test sets)
  atlas.json          atlas rows plus the feature activation profiles, for figures
  report.md           comparison and concept-to-feature tables

The headline metric is AUROC (classification) or Spearman (regression) on the task's first test set.
With --labels, rows carry each feature's label: a Parquet or CSV table with `site`, `feature` and `name`,
and optionally `tier`, `f1_test` (held-out rule F1) and `description`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LABEL_COLUMNS = {
    "name": "label_name",
    "tier": "label_tier",
    "f1_test": "label_rule_f1",
    "description": "label_description",
}
METHODS = (
    "dense_probe",
    "sae_probe",
    "feature_probe",
    "feature_direct",
    "neuron_direct",
    "control_probe",
    "length_direct",
)


def collect(results: Path, labels: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rows, frames, profiles = [], [], {}
    for record_path in sorted(results.glob("*/ofpc.json")):
        record = json.loads(record_path.read_text())
        task_dir = record_path.parent
        per = pd.read_csv(task_dir / "per_concept.csv")
        per.insert(0, "family", record["family"])
        per.insert(0, "task", record["task"])
        frames.append(per)
        selection = pd.read_csv(task_dir / "selection.csv")
        profiles[record["task"]] = json.loads((task_dir / "profiles.json").read_text())
        metric = "auroc" if record["kind"] == "classification" else "spearman"
        headline = per[per["test_set"] == record["test_sets"][0]].set_index(["method", "site", "concept"])
        for concept in record["concepts"]:
            name = concept["name"]
            for site in record["sites"]:
                pick = selection[(selection["site"] == site) & (selection["concept"] == name)].set_index("rank")
                row: dict[str, Any] = {
                    "task": record["task"],
                    "family": record["family"],
                    "level": record["level"],
                    "kind": record["kind"],
                    "concept": name,
                    "site": site,
                    "metric": metric,
                    "test_set": record["test_sets"][0],
                    "feature": int(pick.loc[1, "feature"]),
                    "train_score": pick.loc[1, "train_score"],
                    "val_score": pick.loc[1, "val_score"],
                    "runner_up": int(pick.loc[2, "feature"]) if 2 in pick.index else None,
                    "runner_up_train_score": pick.loc[2, "train_score"] if 2 in pick.index else np.nan,
                }
                for key in ("train_fire_pos", "train_fire_neg", "train_fire"):
                    if key in pick.columns:
                        row[key] = pick.loc[1, key]
                for method in METHODS:
                    where = (method, site if method in METHODS[:5] else "-", name)
                    if where not in headline.index:
                        continue
                    value = headline.loc[where]
                    row[method] = value[metric]
                    row[f"{method}_lo"], row[f"{method}_hi"] = value[f"{metric}_lo"], value[f"{metric}_hi"]
                    if metric == "auroc":
                        row[f"{method}_auprc"] = value["auprc"]
                    if method == "feature_direct" and "sign" in value:
                        row["sign"] = int(value["sign"])
                    if method == "neuron_direct":
                        row["neuron_source"] = value.get("source")
                rows.append(row)
    atlas = pd.DataFrame(rows)
    if labels is not None and not atlas.empty:
        missing = {"site", "feature", "name"} - set(labels.columns)
        if missing:
            raise ValueError(f"The label table needs the columns site, feature and name; missing {sorted(missing)}")
        optional = [column for column in LABEL_COLUMNS if column in labels.columns]
        keep = labels[["site", "feature", *optional]].rename(columns=LABEL_COLUMNS)
        atlas = atlas.merge(keep, on=["site", "feature"], how="left")
    return atlas, pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(), profiles


def fmt(value: Any, lo: Any = None, hi: Any = None) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "–"
    text = f"{value:.3f}"
    return text if lo is None or pd.isna(lo) else f"{text} [{lo:.3f}, {hi:.3f}]"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def label_detail(row: pd.Series) -> str:
    """The optional tier and held-out rule F1 of a label, where the table has them."""
    parts = []
    if isinstance(row.get("label_tier"), str):
        parts.append(row["label_tier"])
    if pd.notna(row.get("label_rule_f1")):
        parts.append(f"F1 {row['label_rule_f1']:.2f}")
    return ", ".join(parts) or "–"


def read_labels(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)


def write(results: Path, labels_path: Path | None) -> pd.DataFrame:
    labels = read_labels(labels_path) if labels_path else None
    atlas, per_all, profiles = collect(results, labels)
    atlas.to_csv(results / "atlas.csv", index=False)
    per_all.to_csv(results / "per_concept_all.csv", index=False)
    payload = {"rows": json.loads(atlas.to_json(orient="records")), "profiles": profiles}
    (results / "atlas.json").write_text(json.dumps(payload))
    sites = list(dict.fromkeys(atlas["site"]))
    family_rows = []
    for family, group in atlas.groupby("family", sort=False):
        cells = [family, str(group["concept"].nunique()), group["metric"].iloc[0]]
        for site in sites:
            part = group[group["site"] == site]
            cells += [
                fmt(part["dense_probe"].median()),
                fmt(part["feature_direct"].median()),
                fmt(part["neuron_direct"].median()),
            ]
        family_rows.append(cells)
    header = ["Family", "Concepts", "Metric"]
    for site in sites:
        header += [f"{site} dense (median)", f"{site} 1 feature", f"{site} 1 neuron"]
    concept_rows = []
    for (family, concept), group in atlas.groupby(["family", "concept"], sort=False):
        by_site = group.set_index("site")
        cells = [family, concept, by_site["metric"].iloc[0], fmt(by_site["control_probe"].iloc[0])]
        for site in sites:
            r = by_site.loc[site]
            sign = "−" if r.get("sign", 1) == -1 else ""
            cells += [
                fmt(r["dense_probe"]),
                f"{sign}{r['feature']}",
                fmt(r["feature_direct"], r["feature_direct_lo"], r["feature_direct_hi"]),
            ]
        concept_rows.append(cells)
    concept_header = ["Family", "Concept", "Metric", "Control"]
    for site in sites:
        concept_header += [f"{site} dense", f"{site} feature", f"{site} 1 feature [95% CI]"]
    parts = [
        "# Bio-SFD concept atlas",
        "Headline test set per task (in-distribution), scored once. Metric: AUROC (classification) or Spearman "
        "(regression). Features were chosen on train only; a leading − marks a feature read with negative sign.",
        "## By family (median over concepts)",
        table(header, family_rows),
        "## Concept to feature",
        table(concept_header, concept_rows),
    ]
    if "label_name" in atlas:
        detail = "label_tier" in atlas or "label_rule_f1" in atlas
        label_rows = [
            [r["concept"], r["site"], str(r["feature"]), str(r["label_name"])] + ([label_detail(r)] if detail else [])
            for _, r in atlas.iterrows()
            if isinstance(r["label_name"], str)
        ]
        parts += [
            "## Labels of the selected features",
            table(["Concept", "Site", "Feature", "Label"] + (["Tier"] if detail else []), label_rows),
        ]
    (results / "report.md").write_text("\n\n".join(parts) + "\n")
    return atlas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True, help="Directory with one bio_sfd.ofpc output per task")
    parser.add_argument(
        "--labels",
        type=Path,
        help="Feature labels (Parquet or CSV): site, feature, name; optional tier, f1_test, description",
    )
    args = parser.parse_args()
    write(args.results, args.labels)


if __name__ == "__main__":
    main()
