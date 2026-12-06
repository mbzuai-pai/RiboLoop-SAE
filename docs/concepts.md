# RNA concept dataset

[RiboLoop-SAE-Concepts](https://huggingface.co/datasets/mbzuai-pai-lab/RiboLoop-SAE-Concepts) tests whether a single
SAE feature corresponds to known RNA biology. It contains 72 binary and 11 scalar concepts with separate
train, validation and test partitions. It is distinct from the 44-concept RNA-Scope Bio-SFD analysis.

## Load

```bash
python -m pip install datasets
hf auth login
```

```python
from datasets import load_dataset

repo = "mbzuai-pai-lab/RiboLoop-SAE-Concepts"
catalog = load_dataset(repo, "catalog", split="train")
gnra = load_dataset(repo, "structure_motif_GNRA_tetraloop")
shape = load_dataset(repo, "structure_scalar_shape_reactivity")
print(len(catalog), gnra.keys())  # 83, train / validation / test
```

Each row holds an RNA sequence and its labels or values. Read `site_length`, `unit`, `direction` and source
references from the catalog. Nucleotide arrays use zero-based sequence positions.

## Evaluate

Extract SAE activations with `riboloop_sae.infer_sae.site_activations` and `encode`. For each concept unit,
use the maximum feature activation over its nucleotides. For a whole-RNA concept, take the maximum over
the RNA. Keep each SAE's feature indices separate.

1. Rank features on train and retain the top 20.
2. Choose one of those features on validation.
3. Score that fixed feature on test once.

For binary concepts, exclude labels equal to `-1` and report average precision (AUPRC) beside the test
prevalence. For scalar concepts, exclude NaN values and report Spearman correlation, negating it when the
catalog's direction is `lower`. Do not take the absolute correlation. Silent features score zero; missing
observations do not. A feature with constant scores has undefined Spearman correlation.

Compare scalar scores with the catalog's base-identity baseline and replicate agreement when available.
Do not treat the best feature found by searching test labels as the selected feature's performance.

## Splits and limitations

Use the supplied partitions and keep each `group_id` in its assigned split. For the 14 Motif Atlas concepts,
only the 655 chains with Atlas loops are evaluated; other chains have labels `-1`. Missing annotations are
not negative examples. DMS reactivity is evaluated at A only.

The data card documents source terms, grouping, measured support and overlap with a reference SAE corpus.
The split controls feature selection; it does not establish that a foundation model has never seen an RNA.
