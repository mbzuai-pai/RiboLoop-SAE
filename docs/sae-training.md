# SAE training

Train TopK sparse autoencoders on a frozen RiboLoop backbone, export them as standalone model folders and
check them before release. One run trains one SAE per site, all from the same backbone forward.

| Backbone | Sites | What each site reads |
|---|---|---|
| Beta 33M, Beta 160M | `core`, `coda` | `core`: the Core block's output on its fifth (last) pass, before Coda. `coda`: the final LayerNorm, the model's output |
| Alpha 10M, Alpha 100M | `final` | The final LayerNorm, at a loop depth K drawn per batch from the model's range (10M: 4–20, 100M: 4–16) |

Public Beta readout names use T5 for the fifth Core pass. The T5 SAEs record this site as `core`: in training
checkpoints, in `config.json` and in inference and Bio-SFD outputs.

## Train

You need a CUDA GPU and Git access to [SAEFlow](https://github.com/mbzuai-pai/saeflow), which the
training extra installs.

```bash
python -m pip install -e '.[train]'
FM=./data/fm-33m
SAE_SEQUENCE=./data/sae-sequence
RUN=./outputs/sae-training
FM_REVISION=027c95a26ab0c7f5b9433fb18f8b841288f2a1c5
DATA_REVISION=94d253583e50c039a54f1d5e349697fe59d79598
hf download mbzuai-pai-lab/RiboLoop-FM-33M-Beta-Base --revision "$FM_REVISION" --local-dir "$FM"
hf download mbzuai-pai-lab/RiboLoop-SAE-Sequence --type dataset \
  --revision "$DATA_REVISION" --local-dir "$SAE_SEQUENCE"
python -m riboloop_sae.train_sae \
  --model "$FM" --model-id mbzuai-pai-lab/RiboLoop-FM-33M-Beta-Base --model-revision "$FM_REVISION" \
  --data "$SAE_SEQUENCE" --dataset-revision "$DATA_REVISION" --output "$RUN"
```

- **Other backbones.** Change the model ID and both revisions (below: the ones the released SAEs record). For
  Alpha, also add `--buffer-batches 64`, so each SAE batch mixes many loop depths. The backbones below
  support transformers 4.57.6 and 5.x.

  | Backbone | `FM_REVISION` | `DATA_REVISION` |
  |---|---|---|
  | `mbzuai-pai-lab/RiboLoop-FM-33M-Beta-Base` | `027c95a26ab0c7f5b9433fb18f8b841288f2a1c5` | `94d253583e50c039a54f1d5e349697fe59d79598` |
  | `mbzuai-pai-lab/RiboLoop-FM-160M-Beta-Base` | `8f1f8d933296b04e9afc5404c5b99483b61fe2ec` | `94d253583e50c039a54f1d5e349697fe59d79598` |
  | `mbzuai-pai-lab/RiboLoop-FM-10M-Alpha-Base` | `34277cf309f7427a928a642f816e6e9367040cb6` | `94d253583e50c039a54f1d5e349697fe59d79598` |
  | `mbzuai-pai-lab/RiboLoop-FM-100M-Alpha-Base` | `a7371b39f444dce996940801c5fc9c5b0658c8ce` | `94d253583e50c039a54f1d5e349697fe59d79598` |
- **W&B.** Runs log to the `riboloop-sae` project of your default [W&B](https://wandb.ai) entity (`wandb login`
  first); `--wandb-project` and `--wandb-entity` change that. `--wandb-mode offline` keeps the logs local and
  `--wandb-mode disabled` turns logging off.
- **Interruptions.** A checkpoint is written every ten minutes. On SIGUSR1 or SIGTERM the job saves one more
  and exits with code 75; resume with the same command plus `--resume CHECKPOINT --wandb-id RUN_ID` (the ID is
  in `wandb.json`). On a scheduler, send the signal a few minutes before the deadline.
- **Smoke test.** `--smoke-sequences 512` with a separate output checks the hooks on the real backbone and
  trains on 512 RNAs.

## Intermediate Beta readouts

For the 160M Beta with five recurrent passes, choose the intermediate sites with
`--sites prelude t1 t2 t3 t4`. `prelude` is the last Prelude block output, and
`t1` through `t4` are the outputs of the sixth Core block on the corresponding
pass in the normal five-pass forward. The existing `core` dictionary reads
the same block on pass five. The existing `coda` reads the final LayerNorm.
When several sites are selected, one frozen backbone forward feeds separate
SAEs, shuffle buffers and optimizers. Each site has its own output directory.
With no explicit sites, Beta still trains `core` and `coda`.

## Recipe

Each SAE has 16 features per backbone dimension, keeps the 64 largest activations per nucleotide (ReLU) and
trains in FP32 with Adam at a constant learning rate of 1e-5. It makes one shuffled pass over the 409.6M
training nucleotides in batches of 4,096 (about 100,000 updates). The decoder bias starts at the mean of
65,536 training activations and is then learned; the rest are SAEFlow defaults (unit-norm decoder, AuxK loss
for dead features). The backbone runs frozen in BF16.

The full validation split (2.0M nucleotides) is scored at the start, about every 50M training nucleotides and
at the end. `best.pt` is the checkpoint with the lowest validation MSE. Alpha SAEs are scored at every fourth K
from `k_min`, at `k_max` and at the backbone's default K (`--validation-k` changes the grid); their mean
selects `best.pt`.

| File in `$RUN` | Contents |
|---|---|
| `<site>/best.pt`, `<site>/final.pt` | Lowest-validation-MSE and last weights of each site |
| `validation.jsonl`, `result.json`, `config.json` | Validation history, final result and run settings, read by the export |
| `hook_checks.json` | Hook checks on the real backbone |
| `wandb.json` | W&B run ID and URL |
| `checkpoints/` | Resume checkpoints |

## Export, check and run

Released SAEs are named `RiboLoop-SAE-{backbone scale}{expansion}X-{Site}`:

| Backbone | Released SAEs | Features each |
|---|---|---:|
| Beta 33M | `RiboLoop-SAE-33M16X-T5`, `-Coda` | 12,288 |
| Beta 160M | `RiboLoop-SAE-160M16X-Prelude`, `-T1`, `-T2`, `-T3`, `-T4`, `-T5`, `-Coda` | 20,480 |
| Alpha 10M | `RiboLoop-SAE-10M16X-Final` | 10,240 |
| Alpha 100M | `RiboLoop-SAE-100M16X-Final` | 32,768 |

`export_sae` writes one folder per site: the weights (`model.safetensors`), `config.json` (hook, backbone
revision, training settings and validation scores), a model card, `infer_sae.py` and the license. It exports
`best.pt` and stops unless that is also the final checkpoint. `release` then checks each folder on one GPU: the weights must equal
`best.pt`, and features and reconstructions must equal SAEFlow's on 64 validation RNAs (Alpha: at `k_min`, the
default K and `k_max`).

```bash
RELEASE=./outputs/sae-release
python -m riboloop_sae.export_sae --run "$RUN" --output "$RELEASE"
python -m riboloop_sae.release --run "$RUN" \
  --sae "$RELEASE/RiboLoop-SAE-33M16X-T5" "$RELEASE/RiboLoop-SAE-33M16X-Coda" \
  --backbone "$FM" --validation "$SAE_SEQUENCE/validation.parquet" --out release_check.json
python -m riboloop_sae.infer_sae --sae "$RELEASE/RiboLoop-SAE-33M16X-T5" --backbone "$FM" \
  --sequence GGUUGGCGUAGGCUACAGAGAAGCCAACC
```

`infer_sae` does not need SAEFlow. It takes a folder or a Hub ID and, without
`--backbone`, loads the backbone revision recorded in `config.json` from the Hub. For an Alpha SAE,
`--loop-depth K` sets the loop depth (default: the backbone's).
