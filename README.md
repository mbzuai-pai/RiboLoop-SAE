<!-- riboloop:header (made by the RiboLoop brand kit; change release/pieces.json there, not this block) -->
<p align="center">
  <a href="https://pa-interp.github.io/riboloop/"><img src="https://pa-interp.github.io/riboloop/brand/banners/sae.webp" alt="RiboLoop SAE" width="100%"></a>
</p>
<p align="center">
  <a href="https://pa-interp.github.io/riboloop/"><img src="https://pa-interp.github.io/riboloop/brand/badges/page.svg" alt="Project page: open" height="24"></a>
  <a href="https://riboloop-demo.hf.space"><img src="https://pa-interp.github.io/riboloop/brand/badges/demo.svg" alt="Demo: try it" height="24"></a>
  <a href="https://arxiv.org/abs/2612.12434"><img src="https://pa-interp.github.io/riboloop/brand/badges/paper.svg" alt="Paper: arXiv" height="24"></a>
  <a href="https://github.com/mbzuai-pai/RiboLoop"><img src="https://pa-interp.github.io/riboloop/brand/badges/code.svg" alt="Code: GitHub" height="24"></a>
  <a href="https://huggingface.co/collections/mbzuai-pai-lab/riboloop-foundation-models-6b0728d48b18b4207d600c42"><img src="https://pa-interp.github.io/riboloop/brand/badges/models.svg" alt="Models: Hugging Face" height="24"></a>
  <a href="https://huggingface.co/collections/mbzuai-pai-lab/riboloop-benchmark-datasets-6b0728d955f90e6d55059fa3"><img src="https://pa-interp.github.io/riboloop/brand/badges/datasets.svg" alt="Datasets: Hugging Face" height="24"></a>
</p>
<!-- /riboloop:header -->

# RiboLoop-SAE

Sparse autoencoders (SAEs) for the RiboLoop RNA language models. Each SAE rewrites a model's representation of
every nucleotide as a few active features from a learned dictionary, which makes the representation easier to
inspect. This repository runs and trains the SAEs and tests known RNA biology against single features
(Biology-Guided Sparse Feature Discovery, Bio-SFD).

The SAE weights are on Hugging Face under [the RiboLoop team](https://huggingface.co/mbzuai-pai-lab); the backbones come from
the [RiboLoop](https://github.com/mbzuai-pai/RiboLoop) repository.

[Models](#models) · [Installation](#installation) · [Quick start](#quick-start) · [Usage](#usage) · [License](#license) · [Citation](#citation)

## Models

| SAE | Backbone | Site | Dictionary size | k |
|---|---|---|---:|---:|
| `mbzuai-pai-lab/RiboLoop-SAE-10M16X-Final` | `mbzuai-pai-lab/RiboLoop-FM-10M-Alpha-Base` | Final, K = 4–20 | 10,240 | 64 |
| `mbzuai-pai-lab/RiboLoop-SAE-100M16X-Final` | `mbzuai-pai-lab/RiboLoop-FM-100M-Alpha-Base` | Final, K = 4–16 | 32,768 | 64 |
| `mbzuai-pai-lab/RiboLoop-SAE-33M16X-T5` | `mbzuai-pai-lab/RiboLoop-FM-33M-Beta-Base` | T5 | 12,288 | 64 |
| `mbzuai-pai-lab/RiboLoop-SAE-33M16X-Coda` | `mbzuai-pai-lab/RiboLoop-FM-33M-Beta-Base` | Coda | 12,288 | 64 |
| `mbzuai-pai-lab/RiboLoop-SAE-160M16X-Prelude` | `mbzuai-pai-lab/RiboLoop-FM-160M-Beta-Base` | Prelude | 20,480 | 64 |
| `mbzuai-pai-lab/RiboLoop-SAE-160M16X-T1` | `mbzuai-pai-lab/RiboLoop-FM-160M-Beta-Base` | T1 | 20,480 | 64 |
| `mbzuai-pai-lab/RiboLoop-SAE-160M16X-T2` | `mbzuai-pai-lab/RiboLoop-FM-160M-Beta-Base` | T2 | 20,480 | 64 |
| `mbzuai-pai-lab/RiboLoop-SAE-160M16X-T3` | `mbzuai-pai-lab/RiboLoop-FM-160M-Beta-Base` | T3 | 20,480 | 64 |
| `mbzuai-pai-lab/RiboLoop-SAE-160M16X-T4` | `mbzuai-pai-lab/RiboLoop-FM-160M-Beta-Base` | T4 | 20,480 | 64 |
| `mbzuai-pai-lab/RiboLoop-SAE-160M16X-T5` | `mbzuai-pai-lab/RiboLoop-FM-160M-Beta-Base` | T5 | 20,480 | 64 |
| `mbzuai-pai-lab/RiboLoop-SAE-160M16X-Coda` | `mbzuai-pai-lab/RiboLoop-FM-160M-Beta-Base` | Coda | 20,480 | 64 |

- **Site** is the activation the SAE reads. Final and Coda are the model's output (its final LayerNorm). T5 is
  Beta's last Core block on its fifth and last pass, before Coda; the T5 SAEs record this site as `core` in
  `config.json` and in their outputs. Prelude is the output before the first Core pass; T1–T4 are the
  outputs after each complete Core pass. An Alpha SAE serves every loop depth K in the range shown.
- **Dictionary size** is 16 features per backbone dimension. **k** features stay active at each nucleotide
  (TopK, then ReLU).

Each SAE's `config.json` records the backbone revision it was trained on, and its model card lists the
validation scores. The SAEs were trained on
[RiboLoop-SAE-Sequence](https://huggingface.co/datasets/mbzuai-pai-lab/RiboLoop-SAE-Sequence): 1.29M training and
6,387 validation windows of non-coding RNA (409.6M and 2.0M nucleotides).

## Installation

Python 3.10 or newer with PyTorch 2.6 or newer for your hardware, then:

```bash
python -m pip install git+https://github.com/mbzuai-pai/RiboLoop.git@main
git clone https://github.com/mbzuai-pai/RiboLoop-SAE.git
cd RiboLoop-SAE
python -m pip install -e .
```

## Quick start

```python
import torch
from transformers import AutoModel, AutoTokenizer

from riboloop_sae.infer_sae import activations, decode, encode, load_sae

config, weights = load_sae("mbzuai-pai-lab/RiboLoop-SAE-33M16X-T5", revision="main")
name, revision = config["backbone"]["model"], config["backbone"]["revision"]
tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, trust_remote_code=True)
model = AutoModel.from_pretrained(name, revision=revision, trust_remote_code=True, dtype=torch.bfloat16).eval()

x, _ = activations(model, tokenizer, config, "GGUUGGCGUAGGCUACAGAGAAGCCAACC")  # [29, 768], one row per nucleotide
features = encode(x, weights, config["sae"]["k"])  # [29, 12288], 64 active features per nucleotide
reconstruction = decode(features, weights)  # [29, 768]
print(features.shape, (reconstruction - x).square().mean().item())
```

The SAE reads the compatible backbone revision recorded in its configuration, in bfloat16. For an Alpha SAE,
`activations(..., loop_depth=K)` sets the loop depth (default: the backbone's). `revision=` selects the SAE
repository branch, tag or commit; omitting it loads `main`.

## Usage

### Command line

```bash
python -m riboloop_sae.infer_sae --sae mbzuai-pai-lab/RiboLoop-SAE-33M16X-T5 --revision main --sequence GGUUGGCGUAGGCUACAGAGAAGCCAACC
```

It prints the feature shape, the active features per nucleotide and the reconstruction error. Add
`--loop-depth K` for an Alpha SAE, `--device cuda` for a GPU and `--backbone DIR` for a local copy of the
backbone. The release packages work with transformers 4.57.6 and 5.x.

### Several SAEs and many RNAs

`load_saes` loads several SAEs of one backbone, and `site_activations` reads all their sites in one padded
forward pass; `length_batches` groups RNAs of similar length into batches. Bio-SFD uses them to extract
features at scale.

### Training

Train TopK SAEs on a frozen RiboLoop backbone, export them as model folders and check the exports against the
training run: see [SAE training](docs/sae-training.md). Training needs a CUDA GPU and
[SAEFlow](https://github.com/mbzuai-pai/saeflow), the SAE training library that
`python -m pip install -e '.[train]'` installs; it logs to W&B unless you pass `--wandb-mode disabled`.

### Concept dataset

[RiboLoop-SAE-Concepts](https://huggingface.co/datasets/mbzuai-pai-lab/RiboLoop-SAE-Concepts) provides 72 binary and
11 scalar RNA concepts, each with train, validation and test partitions. See [Concept data](docs/concepts.md)
for loading, missing-value rules and the feature-selection protocol.

### Bio-SFD

Bio-SFD asks, for 44 RNA concepts from
[RNA-Scope](https://huggingface.co/datasets/mbzuai-pai-lab/RiboLoop-FM-Benchmark-RNA-Scope) (RNA classes, protein
binding, splice sites, base pairing and more), whether a linear probe on the backbone decodes the concept and
whether a single SAE feature already tracks it. See [Bio-SFD](docs/sae-bio-sfd.md).

### Commands

| Stage | Command | Guide |
|---|---|---|
| Train | `python -m riboloop_sae.train_sae` | [Training](docs/sae-training.md) |
| Export and check | `python -m riboloop_sae.export_sae`, `python -m riboloop_sae.release` | [Export](docs/sae-training.md#export-check-and-run) |
| Run | `python -m riboloop_sae.infer_sae` | [Command line](#command-line) |
| Bio-SFD | `python -m riboloop_sae.bio_sfd.extract`, `.ofpc`, `.report` | [Bio-SFD](docs/sae-bio-sfd.md) |

### Tests

```bash
python -m pip install -e '.[dev]'
make lint typecheck test
```

`make test-gpu` needs a GPU and the `train` extra.

## License

The code is released under the [PolyForm Noncommercial License 1.0.0](LICENSE), for non-commercial use; copyright 2026 Jiahao Zhang and Shiyu Jiang.
[NOTICE](NOTICE) lists what it builds on. The SAEs are released under CC BY-NC 4.0 (see each Hugging Face card).

<!-- riboloop:citation (made by the RiboLoop brand kit; change release/pieces.json there, not this block) -->
## Citation

If you use RiboLoop in your work, please cite the paper ([arXiv:2612.12434](https://arxiv.org/abs/2612.12434)):

```bibtex
@misc{zhang2026riboloop,
  title         = {RiboLoop: A parameter-efficient and interpretable RNA foundation Model},
  author        = {Jiahao Zhang and Shiyu Jiang and Xinyue Xu and Jiayuan Ding and Hao Wang and Mohsen Guizani and Fakhreddine Karray and Le Song and Chenglong Li and Adrian Weller and Yanjun Li and Lijie Hu},
  year          = {2026},
  eprint        = {2612.12434},
  archivePrefix = {arXiv},
  primaryClass  = {q-bio.BM},
  url           = {https://arxiv.org/abs/2612.12434}
}
```

<!-- /riboloop:citation -->

<!-- riboloop:resources (made by the RiboLoop brand kit; change release/pieces.json there, not this block) -->
## Project resources

| Resource | Where |
|---|---|
| Project page | [pa-interp.github.io/riboloop](https://pa-interp.github.io/riboloop/) |
| Demo | [riboloop-demo.hf.space](https://riboloop-demo.hf.space) |
| Paper | [arXiv:2612.12434](https://arxiv.org/abs/2612.12434) |
| Code | [RiboLoop](https://github.com/mbzuai-pai/RiboLoop) (models and inference) · [RiboLoop-Bench](https://github.com/mbzuai-pai/RiboLoop-Bench) (benchmarks) · [RiboLoop-SAE](https://github.com/mbzuai-pai/RiboLoop-SAE) (sparse autoencoders) · [SAEFlow](https://github.com/mbzuai-pai/saeflow) (general SAE training) |
| Models | [Foundation models](https://huggingface.co/collections/mbzuai-pai-lab/riboloop-foundation-models-6b0728d48b18b4207d600c42) · [Sparse autoencoders](https://huggingface.co/collections/mbzuai-pai-lab/riboloop-sparse-autoencoders-6b0728d5ab380775445fd420) · [Trained heads](https://huggingface.co/mbzuai-pai-lab/RiboLoop-Heads) |
| Datasets | [Benchmark datasets](https://huggingface.co/collections/mbzuai-pai-lab/riboloop-benchmark-datasets-6b0728d955f90e6d55059fa3) · [SAE sequences and concepts](https://huggingface.co/collections/mbzuai-pai-lab/riboloop-sae-datasets-6b0728db37477c9c532573ce) |

<!-- /riboloop:resources -->
