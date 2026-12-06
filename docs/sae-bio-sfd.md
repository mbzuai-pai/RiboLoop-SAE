# Biology-Guided Sparse Feature Discovery (Bio-SFD)

Bio-SFD starts from known biology and asks two questions for each concept: can a linear probe on the frozen
backbone decode it, and does a single SAE feature already track it? It covers 44 concepts from
[RNA-Scope](https://huggingface.co/datasets/mbzuai-pai-lab/RiboLoop-FM-Benchmark-RNA-Scope), configured in
[`configs/bio_sfd_rnascope.yaml`](../configs/bio_sfd_rnascope.yaml).

## Quick start

After [installation](../README.md#installation), download the backbone, its SAEs and RNA-Scope, then extract,
probe and report one task:

```bash
hf download mbzuai-pai-lab/RiboLoop-FM-33M-Beta-Base --revision deab503e40b9d25edbffbed26d83d354f5cc3a7d \
  --local-dir RiboLoop-FM-33M-Beta-Base
hf download mbzuai-pai-lab/RiboLoop-SAE-33M16X-T5 --local-dir RiboLoop-SAE-33M16X-T5
hf download mbzuai-pai-lab/RiboLoop-SAE-33M16X-Coda --local-dir RiboLoop-SAE-33M16X-Coda
hf download mbzuai-pai-lab/RiboLoop-FM-Benchmark-RNA-Scope --repo-type dataset \
  --revision 19149faf4ae48beaeefbbfa357733d51c248f002 --include 'data/ncrna_category_classification/*' \
  --local-dir RNA-Scope
python -m riboloop_sae.bio_sfd.extract --config configs/bio_sfd_rnascope.yaml --data RNA-Scope/data \
  --backbone RiboLoop-FM-33M-Beta-Base --sae RiboLoop-SAE-33M16X-T5 RiboLoop-SAE-33M16X-Coda \
  --out features --tasks ncrna_category
python -m riboloop_sae.bio_sfd.ofpc --features features/ncrna_category --out results/ncrna_category --jobs 16
python -m riboloop_sae.bio_sfd.report --results results
```

- Omit `--tasks` (and `--include` in the download) to extract all 31 tasks; add `--list` to print their names.
- Any SAEs of one backbone work, for example the 160M T5 and Coda SAEs with `RiboLoop-FM-160M-Beta-Base`.
  Download the backbone at the revision in the SAE's `config.json` (`backbone.revision`): `extract` checks only
  its width. For an Alpha SAE, `--loop-depth K` sets the loop depth (default: the backbone's). The recorded Alpha
  revisions run correctly only on transformers 4.57; on transformers 5, download the Alpha backbone's latest
  revision instead (same activations).
- `extract` runs on CUDA if available, else on Apple silicon (MPS), else on the CPU (`--device` overrides). On
  Apple silicon, add `--batch-tokens 16384`.
- `report --labels LABELS` adds each feature's label to the atlas. The table (Parquet or CSV) needs the columns
  `site`, `feature` and `name`; `tier`, `f1_test` and `description` are optional. T5 SAEs appear as site
  `core`.

## Concepts

| Level | Concepts | Metric |
|---|---|---|
| Sequence | 13 ncRNA classes (one versus the rest); 22 RBP binding sets; splice acceptor and donor; polyadenylation signal | AUROC |
| Sequence | GFP and NELF binding affinity; mean ribosome load | Spearman |
| Nucleotide | paired and unpaired nucleotides (bpRNA), one concept each | AUROC |
| Nucleotide | chemical reactivity | Spearman |

For a sequence-level concept, the backbone states are averaged over the RNA and each SAE feature takes its
maximum. A nucleotide-level concept uses each labelled nucleotide; reactivity uses a sample of 20,000 training and
4,000 validation sequences.

## What is compared

| Readout | What it uses |
|---|---|
| Dense probe | All backbone dimensions (logistic or ridge regression) |
| All-SAE probe | All SAE features (logistic or ridge regression) |
| One-feature probe and direct readout | The single SAE feature chosen for the concept, fitted, or used directly (sign-flipped for a negative regression concept) |
| Controls | The best single backbone dimension; a k-mer profile (sequences) or the ±8-nt neighbourhood (nucleotides); length |

The feature is chosen on the training split, the regularization and decision thresholds on validation, and
each test set is scored once after that. Intervals come from a bootstrap over test sequences. Tasks with
several test sets (by species, family split or length) report all of them; the in-distribution set is the
headline. The all-SAE probe is skipped when its training matrix has more than `--sae-budget` non-zeros (default
300M); `ofpc.json` records the skip.

## Outputs

| File | Contents |
|---|---|
| `features/<task>/` | Task tables, backbone and SAE arrays, `extract.json` (weight checksums, each SAE's L0 and explained variance on these RNAs) |
| `results/<task>/per_concept.csv` | Test metrics with 95% intervals per readout, concept and test set |
| `results/<task>/summary.csv`, `contrasts.csv` | Averages over concepts and paired differences between readouts |
| `results/<task>/selection.csv`, `profiles.json` | The top five features per concept and the chosen feature's activation profile |
| `results/<task>/scores.npz`, `ofpc.json` | Test scores of every readout; settings and fitted coefficients |
| `results/atlas.csv`, `atlas.json`, `report.md`, `per_concept_all.csv` | One row per concept and site over all tasks |
