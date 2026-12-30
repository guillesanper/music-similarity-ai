# Music similarity graphs from audio representations

Music similarity has no operational definition: no public corpus annotates
"sounds like", so the field substitutes proxies — genre labels chosen by the
artist, tags written by listeners, and a few small sets of human judgements.
This project studies **similarity-learning techniques** for music and the
**graphs of relations between songs** they induce.

The pipeline is one arrow:

```
audio -> features -> embedding -> similarity -> kNN graph -> evaluation
```

**The question:** do differences between music representations translate into
*significant* differences in the structure and the quality of the resulting
similarity graphs?

Around it:

- **Siamese networks** are the main focus, learning latent representations from
  spectrograms, from pretrained audio embeddings and from acoustic descriptors.
- They are compared against **classical classification and similarity
  techniques** (MFCC and acoustic descriptors, kNN, logistic regression, SVM,
  random forest, Mahalanobis and Gaussian-KL distances), a **CNN classifier** of
  our own and the pretrained **MERT** model.
- **Fuzzy** membership degrees model relations that are gradual or ambiguous,
  both on graph edges and on genre membership.
- Evaluation uses **FMA** and **MagnaTagATune** with **Recall@K, MAP and NDCG**,
  plus the human similarity judgements shipped with MagnaTagATune.

Everything an experiment needs is code plus one configuration file: no manual
steps, no constants to edit. Methodological detail lives in [`docs/`](docs/) and
in the report under [`report/`](report/), not in this file.

> **Status.** The current milestone is the comparison of MERT against the MFCC
> baseline. Both run end to end on FMA and on MagnaTagATune, and the results
> are in [MERT](#mert) and [Human triplets on MagnaTagATune](#human-triplets-on-magnatagatune).
> MERT is significantly better than MFCC on genre retrieval, and only slightly
> (not significantly) better on human judgements. See [Status](#status) for
> what runs today and what each stage still waits for.

## Contents

1. [Repository layout](#repository-layout)
2. [Installation](#installation)
3. [Quick start](#quick-start)
4. [Datasets](#datasets)
5. [Running experiments](#running-experiments)
6. [Tests](#tests)
7. [Status](#status)
8. [Licence](#licence)

## Repository layout

```
.
├── pyproject.toml          package metadata, dependencies, ruff and pytest config
├── requirements*.txt       thin wrappers over the pyproject extras
├── configs/
│   ├── base.yaml           global defaults: seed, audio, graph, bootstrap
│   ├── datasets/           one file per corpus
│   ├── extractors/         one file per representation
│   └── experiments/        one file per runnable experiment
├── datasets/               one directory per corpus, each with its own README
├── docs/                   annotated sources and the ground-truth study
├── musicsim/               the package (config, paths, registries, run log, CLI)
├── tests/                  pytest suite, synthetic data only
├── outputs/                gitignored: cache and one directory per run
└── report/                 the LaTeX report; see report/README.md
```

A configuration file appears when the phase that can run it does, so `configs/`
never lists an experiment that does not work.

## Installation

Requires **Python 3.12** (`numba`, a dependency of `librosa`, has no stable
wheels on 3.13+). Check with `python --version`.

```bash
python -m venv .venv
```

Activate it — this is the one command that differs per platform:

```bash
source .venv/bin/activate        # Linux, macOS
.venv\Scripts\activate           # Windows (cmd)
.venv\Scripts\Activate.ps1       # Windows (PowerShell)
```

Then install the package and its pinned dependencies:

```bash
python -m pip install --upgrade pip
pip install -e .
```

**`pyproject.toml` is the single source of dependencies.** Two extras are
installed only when needed:

```bash
pip install -e ".[dev]"    # pytest, ruff
pip install -e ".[dl]"     # torch, torchaudio, transformers (trained models, MERT)
```

The `requirements*.txt` files are kept for backwards compatibility and only
forward to those extras. Every version is pinned with `==`, and the numeric
stack is pinned to the exact versions the reference figures were produced with,
so the regression checks between phases mean something.

Verify the install:

```bash
musicsim --version
musicsim registries
```

`musicsim` and `python -m musicsim` are equivalent; the rest of this file uses
the shorter form.

<details>
<summary>If audio files fail to decode</summary>

`soundfile >= 0.12` bundles `libsndfile` with MP3 support, which is enough for
these corpora. Install FFmpeg only as a fallback if feature extraction reports
files it cannot decode (`winget install --id Gyan.FFmpeg -e` on Windows,
`apt install ffmpeg` or `brew install ffmpeg` elsewhere), then reopen the shell.
</details>

## Quick start

Reproducing the MFCC baseline of
[`configs/experiments/e01_mfcc_baseline.yaml`](configs/experiments/e01_mfcc_baseline.yaml)
takes three commands:

```bash
musicsim download --dataset fma_small     # ~7.5 GB, checksum-verified: minutes to hours, connection-bound
musicsim index    --dataset fma_small     # builds datasets/fma/index.csv: a few seconds
musicsim run configs/experiments/e01_mfcc_baseline.yaml
```

`run` extracts and embeds the 7994 tracks (a few minutes the first time, on
CPU; seconds afterwards, from cache), builds the graph (seconds), then
evaluates retrieval for `mfcc` and the `random` control (roughly 1-3 minutes,
depending on the cache). The run writes its metrics, figures and provenance
under `outputs/runs/e01_mfcc_baseline/<timestamp>_<hash>/`.

A stage that is not implemented yet stops with a clear message instead of
failing obscurely:

```
$ musicsim export --run outputs/runs/e01_mfcc_baseline/<dir>
musicsim export: error: stage 'export' is not implemented yet. See README.md for what runs today.
```

## Datasets

No corpus is redistributed here. Each directory holds the download commands,
the checksums, the licence and the expected layout.

| Corpus | Instructions | Size | Used for | State |
|---|---|---|---|---|
| FMA small | [`datasets/fma/README.md`](datasets/fma/README.md) | ~7.5 GB | Training and evaluation | **done** |
| MagnaTagATune | [`datasets/mtt/README.md`](datasets/mtt/README.md) | ~3 GB | External evaluation: human triplets, tags | **done** |

`musicsim index` asserts the counts every later number depends on: **7994**
usable FMA tracks across 8 genres, with no artist shared between splits. If an
assertion fails, stop — something in the download is wrong.

Two environment variables move the roots, so a server can read the corpora from
another disk without any change to code or configuration:
`MUSICSIM_DATA_DIR` (default `datasets/`) and `MUSICSIM_OUTPUT_DIR` (default
`outputs/`). Every command also accepts `--data-dir` and `--output-dir`, which
win over the environment.

## Running experiments

One experiment is one YAML file, and one command runs it:

```bash
musicsim run configs/experiments/e01_mfcc_baseline.yaml
```

Values can be overridden without editing the file, which keeps a quick check
from turning into a committed change:

```bash
musicsim run configs/experiments/e01_mfcc_baseline.yaml -o graph.k=20 -o seed=0
musicsim show configs/experiments/e01_mfcc_baseline.yaml     # resolve it, run nothing
```

A learned representation trains its model the first time a run needs it, and
later runs only read the checkpoint. `musicsim train` trains one ahead of its
run, chosen by its label in the experiment or as an extractor by name; its `-o`
overrides apply on top of that representation, and it prints the checkpoint
directory and the best validation score. A model already trained is reused, and
an extractor with nothing to train (`mfcc`, `mert`, `random`, `acoustic`) is
refused:

```bash
musicsim train configs/experiments/e12_genre_vs_human_mtt.yaml human_mlp_s0
musicsim train configs/experiments/e08_model_comparison.yaml siamese_mel_s0 \
    -o runtime.training_device=cuda
```

Models train on the CPU unless `runtime.training_device` says otherwise:
`auto` (the GPU when torch sees one), `cuda`, `cuda:N` or `cpu`. Asking for
CUDA without a GPU is an error, never a silent fallback to the CPU. The setting
lives under `runtime:` and enters no checkpoint or cache hash, so a model
trained on a GPU is the same checkpoint directory as on the CPU, its weights are
saved as CPU tensors and it loads on a machine without a GPU. CPU and GPU do not
agree bit for bit, only to float tolerance, so the device a model trained on is
recorded in its summary: `"device"` in `training.json` (the FMA-trained models),
`fold.json` and `final.json` (`human_siamese`). The feature caches do not
record it either: the vectors a run computed with a GPU-trained model are reused
as they are by a later run on the CPU, which would not reproduce them bit for
bit. On CUDA, training switches on deterministic algorithms and needs
`CUBLAS_WORKSPACE_CONFIG=:4096:8` before anything uses CUDA. `musicsim train`
sets it as it starts; `musicsim run` sets it only when the first training
starts, which is too late if MERT already ran on the GPU in the same process (a
warning says so). There, train ahead with `musicsim train`, or export the
variable in the shell before the run.

Paired differences between representations are declared in the experiment,
under `evaluation.retrieval.comparisons`: a list of groups, each a `reference`
label and the `candidates` compared against it. With it, the run writes
`metrics/retrieval_deltas.csv`, one row per candidate and headline metric (R@10,
MAP, nDCG@10) for every gallery, variant and query mode: the paired difference
`candidate − reference` on the same queries, its 95 % interval and bootstrap
p-value with whole artists resampled (`musicsim.evaluation.deltas.paired_deltas`,
with the experiment's `seed`, `bootstrap.n_resamples` and
`bootstrap.confidence`). Holm's correction appears twice: `p_holm`/`reject`
within one group, and `p_holm_family`/`reject_family` over every row of the
same gallery, variant and query mode, which is the declared family and the one
the significance rule reads. Without `comparisons` the file is not written.
`random` is a control and is refused in `comparisons`: in the family it would
make the correction stricter for every real comparison.

```yaml
evaluation:
  retrieval:
    comparisons:
      - reference: mert
        candidates: [siamese_emb_s0, siamese_emb_s1, siamese_emb_s2]
```

| Experiment | Question | Outputs |
|---|---|---|
| **e01** MFCC baseline | Does the MFCC embedding retrieve same-genre neighbours better than chance? | `metrics/per_query.csv`, `metrics/retrieval.csv`, `metrics/retrieval_per_genre.csv`, `graphs/mfcc/{neighbors.npz, edges.csv, duplicates.csv}` |
| **e01 (MERT)** MERT baseline | Does MERT's titular layer retrieve same-genre neighbours better than MFCC and chance? | same `metrics/` files, with `mert` as the main representation and `mfcc`/`random` as baselines |
| **e02** PCA ablation | Does reducing MFCC's 80 dimensions cost retrieval quality? | same `metrics/` files, one run per `-o embedding.pca.n_components=` override (16, 32, 48) |
| **e03** Graph structure | Do different representations induce kNN graphs with different structure? | `metrics/structure.csv` (k-occurrence skewness, antihub and hub fractions, reciprocity, clustering, components, genre homophily, Louvain NMI against genre, modularity and stability, neighbour-vote accuracy; 95 % intervals on `fma_test`), `metrics/structure_replicates.csv`, `metrics/structure_deltas.csv` (each representation against `mfcc`, paired by artist), `metrics/graph_pairs.csv` (Jaccard@10, edge overlap, k-occurrence Spearman, partition ARI between graphs), `metrics/hubness.csv` (k-occurrence per item), figures in `figures/` (k-occurrence distribution, community sizes, community × genre matrix), and every kNN graph under `graphs/<representation>/<gallery>/knn<k>/` as `neighbors.npz`, `nodes.csv`, `edges.csv` and `graph.graphml`; `mfcc`, its PCA reductions (16–64) and three `random` seeds on `fma_test` with 200 paired 80 %-of-artists subsamples (about 10 min), or on `fma_all` with `-o evaluation.structure.galleries=[fma_all] -o evaluation.structure.subsample.galleries=[]` for point estimates only (about 3 min); near-duplicates collapsed |
| **e04** Human triplets | Do the representations agree with people's odd-one-out judgements on MagnaTagATune? | `metrics/triplets.csv` (share of the 860 similarity constraints satisfied, unweighted, vote-weighted and with margin ≥ 2, 95 % intervals clustered by triplet), `metrics/triplets_per_constraint.csv` (hit of every constraint), `metrics/triplets_deltas.csv` (paired differences, provisional Holm on the unweighted variant); `mert` (layer 6, chosen on FMA validation), `mfcc` and three `random` seeds |
| **e06** Graph variants | Do the conclusions about representations survive a change of graph? | `metrics/variants_per_query.csv`, `metrics/variants_summary.csv` (P, R and nDCG at the configured ks, completed and isolated fractions) and `metrics/variants_deltas.csv` (each representation against `mfcc`, paired by artist, with the sign of each interval), figure `figures/sign_matrix_fma_test`; seven graph variants (kNN with k = 5, 10, 20 and 50, mutual kNN, an ε graph with the kNN-10 edge count, mutual proximity) over `mfcc`, its PCA reductions (16–64) and three `random` seeds on `fma_test`, with and without near-duplicates and with an artist filter; about 20 s of evaluation with the MFCC cache warm. Sensitivity analysis: read by sign, no p-values and in no significance family. Similarity by genre labels |
| **e07** Robustness | Do a clip's neighbours change when its audio is degraded? | `metrics/robustness.csv` (Jaccard@10 against the neighbours of the unperturbed query, deltas of R@10, MAP and nDCG@10 with artist-clustered intervals, position of the original clip in the ranking) and `metrics/robustness_per_query.csv`; 14 conditions (identity, noise at 30, 20 and 10 dB, gain ±6 dB, pitch ±1 and ±2 semitones, tempo ×0.9 and ×1.1, crop to 15 and 10 s) on `mfcc` and `mfcc_pca32`, gallery of the original `fma_test` clips; about 5 s of evaluation with the MFCC cache warm. `identity` must give Jaccard@10 = 1 and deltas of 0. Sensitivity analysis: read by sign, in no significance family. Similarity by genre labels |
| **e08** Model comparison | Do models trained for genre retrieval beat the untrained representations on `fma_test`, and which training does best? | `metrics/per_query.csv`, `retrieval.csv` and `retrieval_per_genre.csv` on `fma_test`, and `retrieval_deltas.csv` (every trained model and seed against `mert`, 15 pairs, Holm over the 45 rows; `e08_model_comparison_vs_cnn.yaml` adds `siamese_emb` and `siamese_desc` against `cnn`, 6 pairs, Holm over 18 rows); seeds 0–2 of `siamese_emb`, `siamese_desc`, `siamese_mel`, `triplet_mel` and `cnn` against `mert` (main), `mfcc`, `acoustic` and three `random` seeds ([Model comparison](#model-comparison)) |
| **e12** Genre vs. human judgements | Does a head trained for genre retrieval (`siamese_emb`, FMA) also agree with human similarity, or must it learn from the human judgements (`human_siamese`, MagnaTagATune)? | Two runs over the same representations: `e12_genre_vs_human_mtt.yaml` writes e04's three `triplets*.csv` files (family B, out-of-fold vectors for `human_siamese`, 15 paired differences with Holm, 10 000 resamples), and `e12_genre_vs_human_fma.yaml` writes `metrics/per_query.csv`, `retrieval.csv` and `retrieval_per_genre.csv` on `fma_test` (family A, `human_siamese` as its final model) and `retrieval_deltas.csv` (the same 15 pairs against `mert` and against `siamese_emb` of the same seed, Holm over the 45 rows). Representations: `mert`, `mfcc`, and seeds 0–2 of `random`, `siamese_emb`, `human_siamese` (MLP head) and `human_siamese` with `extractor.hidden: []` (linear map) |

e12 trains `human_siamese` the first time it runs, in the same process as the
rest of the run: MERT switches gradients off only for its own forward passes, so
a training that follows the extraction gets them as usual. Each learned
representation can also be trained ahead of the two runs, one label at a time,
with `musicsim train`: on MTT it trains the folds, on FMA the final model as
well. Once the MERT layer cache and the checkpoints are in place, both runs only
read them:

```bash
# optional: once per label human_{mlp,linear}_s{0,1,2}, first on MTT, then on FMA
musicsim train configs/experiments/e12_genre_vs_human_mtt.yaml human_mlp_s0
musicsim train configs/experiments/e12_genre_vs_human_fma.yaml human_mlp_s0
musicsim run configs/experiments/e12_genre_vs_human_mtt.yaml
musicsim run configs/experiments/e12_genre_vs_human_fma.yaml
```

The overfitting of the `human_siamese` heads is read from their checkpoints
after the MTT run, in a run of its own (`outputs/runs/e12_overfitting/`) that
leaves the e12 run untouched. It writes `metrics/overfitting_gap.csv`, with the
agreement on the training constraints, on the inner validation fold and out of
fold, for every fold, seed and variant. It also writes
`metrics/overfitting_summary.csv` and `metrics/validation_curves.csv`, and draws
the validation curves of every fold, MLP head against linear map, in
`figures/validation_curves.png` and `report/figures/generated/validation_curves.pdf`:

```bash
python -m musicsim.evaluation.overfitting --run outputs/runs/e12_genre_vs_human_mtt/<timestamp>_<hash>
```

Later phases add one row each: classical
classification, graph variants, robustness, fuzzy modelling and graph neural
link prediction.

Retrieval evaluates two galleries, both restricted to the items every
representation being compared has in common (`retrieval.gallery` in
[`configs/base.yaml`](configs/base.yaml), a `gallery` column in every
`metrics/*.csv`): **`fma_test`** (default) restricts both queries and
candidates to the ~800 test-split items — artists no representation has been
fitted on — and is the main evaluation everywhere a model was actually
trained on `training`. **`fma_all`** lifts the restriction to all 7994 items;
an experiment opts into it explicitly, as a secondary analysis and to stay
comparable with the archived pipeline (whose regression figures, `P@10` dedup
0.327 and 0.306 for `queries=all`/`test`, are reproduced on `fma_all`;
`configs/experiments/e02_pca_ablation.yaml` reproduces its PCA ablation,
ΔP@10 −0.026/−0.012/−0.003 at 16/32/48 components).

`fma_test` new reference figures for e01 (`mfcc` vs. `random`, dedup, headline
metrics): R@10 0.035 vs. 0.013, MAP 0.240 vs. 0.132, nDCG@10 0.363 vs. 0.129 —
checked in [`tests/test_retrieval_regression.py`](tests/test_retrieval_regression.py)
(`slow`, needs the real FMA download).

### MERT

[`configs/extractors/mert.yaml`](configs/extractors/mert.yaml) runs
[MERT-v1-95M](https://huggingface.co/m-a-p/MERT-v1-95M) (Li et al. 2023, a
frozen 12-layer transformer pre-trained on 24 kHz music audio), needs
`pip install -e ".[dl]"`, and downloads its weights from Hugging Face into
the user's own cache the first time it runs — never into this repository —
under **CC-BY-NC-4.0** (non-commercial research use, which this thesis is).
Because the model was pre-trained on 5 s crops, every 30 s clip is processed
as six non-overlapping 5 s windows rather than one 30 s forward pass, and all
13 hidden states (the convolutional feature extractor's output plus the 12
transformer layers) are cached per track; the "titular" layer the rest of the
pipeline actually uses is chosen once, by Recall@10 on FMA **validation**,
never test (`musicsim.extractors.mert.select_titular_layer`), and is baked
into `configs/extractors/mert.yaml`'s `extractor.mert_layer`. Measured on the
800-item FMA validation gallery: layer **6** (of 0–12) gives the highest
Recall@10, **0.0548**, over a roughly unimodal curve across the 13 layers
(0.0411–0.0548, lowest at the edges of the stack, highest around the middle).

Extraction is CPU-viable but slow: **~4.0 s/track** measured on an 8-core CPU
(six 5 s forward passes per track, single process — see
`MertExtractor.extract_all`'s docstring for why), so a full `fma_small` run
(`configs/experiments/e01_mert_baseline.yaml`, 7994 tracks) costs on the order
of **9 hours of CPU time** — plan accordingly, or run it once and let the
cache absorb the cost for every later experiment that reuses the same titular
layer.

With a CUDA GPU the extraction is much faster, and nothing needs to be
switched on: `extractor.device: auto` (the default in
`configs/extractors/mert.yaml`) uses the GPU when torch sees one and the CPU
otherwise, `cpu` / `cuda` / `cuda:N` force a choice, and an explicit `cuda`
without a GPU is an error rather than a silent fallback. The CPU path is
unchanged. On a GPU, still one process, the windows of several consecutive
tracks are grouped into one forward pass (`extractor.batch_windows`, 24 by
default, about 5 GB of VRAM; it halves itself if a forward runs out of
memory), and the audio of the next tracks is decoded and resampled on
`extractor.decode_workers` threads while the GPU works, because decoding 30 s
of mp3 costs about as much as the forward pass itself. The 13-layer cache is
written per track as soon as its batch is done, so an interrupted run resumes
from where it stopped, and none of these settings is part of the cache key: a
cache filled on the CPU is valid on a GPU and the other way round (the values
agree to float tolerance, not bit for bit), and the cache directory
(`outputs/cache/fma/mert-layers-*`, about 160 MB for `fma_small`) can simply be
copied to another machine. `extractor.precision: float16` (autocast, off by
default) is available but should only be switched on after checking that it
agrees with `float32`. On a single CUDA GPU the full `fma_small` extraction
(7994 tracks) took **27 minutes**, against roughly 9 hours on the CPU; the
`gpu`-marked tests (`pytest -m gpu`) check the device path on a machine that
has one and skip themselves otherwise. The MagnaTagATune cache
(`outputs/cache/mtt/mert-layers-*`, 25 860 clips; the three mp3 files that are
empty in the MagnaTagATune archive fail, as they do with `mfcc`) is extracted
the same way on a GPU and copied over; e04 then reads it on any machine. On an
NVIDIA GeForce RTX 2070 (8 GB) the 25 863 clips took **54 minutes** (about 8
clips/s), against roughly 49 hours estimated on the CPU (6.8 s per clip).

e01 (MERT) on `fma_test` (dedup, headline metrics, 95 % intervals by
bootstrap over artists), from the run of
`configs/experiments/e01_mert_baseline.yaml` at commit `63f2ae1`:

| Representation | R@10 | MAP | nDCG@10 |
|---|---|---|---|
| `mert` (layer 6) | 0.059 [0.049, 0.066] | 0.361 [0.297, 0.415] | 0.609 [0.526, 0.672] |
| `mfcc` | 0.035 [0.029, 0.040] | 0.240 [0.209, 0.271] | 0.364 [0.299, 0.419] |
| `random` | 0.013 [0.012, 0.014] | 0.132 [0.130, 0.133] | 0.129 [0.120, 0.137] |

The intervals above belong to each representation separately. The paired
difference `mert` − `mfcc` on the same queries, with the same resampled
artists for both (10 000 resamples, 202 artists) and Holm correction over the
three metrics:

| Metric | Δ [95 % CI] | p | p (Holm) |
|---|---|---|---|
| R@10 | +0.023 [0.019, 0.028] | 0.0002 | 0.0006 |
| MAP | +0.121 [0.084, 0.153] | 0.0002 | 0.0006 |
| nDCG@10 | +0.245 [0.198, 0.288] | 0.0002 | 0.0006 |

All three are significant (0.0002 is the smallest p-value 10 000 resamples can
give); on `fma_all` they keep the sign and stay significant. The Holm family is
provisional until every representation of the report is in it. The e01 run
does not write these differences: its configuration keeps 1000 resamples for
the intervals above and declares no `comparisons`. They come from
`musicsim.evaluation.deltas.paired_deltas` applied to the run's
`metrics/per_query.csv`, `candidates=["mert"]`, `reference="mfcc"`,
`gallery="fma_test"` and every other argument at its default (`dedup`, all
queries, seed 42, 10 000 resamples), which is the call
`evaluation.retrieval.comparisons` makes with `seed: 42` and
`bootstrap.n_resamples: 10000`.

Relevance is `genre_top`, so these tables measure similarity by genre labels
only; the evaluation against human judgements is in
[Human triplets on MagnaTagATune](#human-triplets-on-magnatagatune).
`mfcc`'s nDCG@10 differs from the reference in
[Running experiments](#running-experiments) in the third decimal because
near-duplicates are detected on the experiment's main representation, here
`mert`.

#### Human triplets on MagnaTagATune

e04 on the 860 similarity constraints of MagnaTagATune (share satisfied, 95 %
intervals by bootstrap over the 337 triplets), from the run of
`configs/experiments/e04_human_triplets.yaml` at commit `9a455f4`. `mert` keeps
the layer chosen on FMA validation; nothing is re-selected on the constraints.

| Representation | Unweighted (headline) | Vote-weighted | Margin ≥ 2 |
|---|---|---|---|
| `mert` (layer 6) | 0.679 [0.645, 0.714] | 0.771 [0.716, 0.821] | 0.731 [0.691, 0.766] |
| `mfcc` | 0.656 [0.625, 0.689] | 0.702 [0.635, 0.765] | 0.684 [0.649, 0.724] |
| `random` (seed 0) | 0.494 [0.454, 0.529] | 0.460 [0.395, 0.525] | 0.497 [0.449, 0.542] |

`mfcc` matches the published figure for an untrained MFCC bag of audio words
(63.6–64.6 %, Karamanolakis 2016) and beats chance: paired difference over
`random` seed 0 +0.162 [0.111, 0.215], significant after Holm. `mert` is ahead
of `mfcc` but **not significantly**: +0.023 [−0.016, 0.062], p = 0.258, the
same after Holm. On genre (the tables above) the difference is significant on
every headline metric; on human judgements it is small and not established. The Holm family is provisional (two pairs, 1000
resamples). Seeds 1 and 2 of `random` also stay at chance; their intervals are
in `metrics/triplets.csv` and in the report, section 6.6, which also discusses the limits of this
evaluation (8 kHz bandwidth, domain, ±3–5 points of power).

#### Genre vs. human judgements

e12 trains the same head over MERT's layer 6 (768 → 512 → 128, 459 904
parameters) on two signals: FMA genres (`siamese_emb`) and MagnaTagATune's 860
human similarity constraints (`human_siamese`), the latter also as a linear
768 → 128 map (98 432 parameters). On MagnaTagATune, `human_siamese` is scored
**out of fold**. The constraints are split into 10 folds of whole connected
components of clips (85–87 constraints each), so every constraint is judged by
a model that saw none of its clips, and model selection is nested on an inner
fold. On FMA it is a final model trained on the constraints. Seeds 0–2
everywhere. Runs at commit `93fea77`, clean tree, each executed twice with
identical metrics: `e12_genre_vs_human_mtt` `20261228-193457_2dc6dd6a`,
`e12_genre_vs_human_fma` `20261228-193457_4b045ef3` and `e12_overfitting`
`20261228-193650_f0cb32da`. `human_siamese` was trained on a CPU (about 4
minutes per seed and variant); `siamese_emb` uses the GPU checkpoints of
[e08](#model-comparison).

The folds also group by song (`group_by: song` in `configs/datasets/mtt.yaml`:
210 components), so no test clip shares a song with the training side of its
fold. Artists are not grouped: all 993 constrained clips would form a single
component. 93.7–95.2 % of the test clips still share an artist with training,
and every constraint has such a clip.

Family B, share of the 860 constraints satisfied (unweighted, 95 % intervals
by bootstrap over the 337 triplets, 10 000 resamples). `mert` scores
0.679 [0.643, 0.714] and `mfcc` 0.656 [0.622, 0.689]:

| Representation | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| `human_siamese` (MLP head) | 0.714 [0.681, 0.745] | 0.702 [0.667, 0.736] | 0.721 [0.686, 0.754] |
| `human_siamese` (linear map) | 0.709 [0.675, 0.743] | 0.691 [0.656, 0.724] | 0.702 [0.668, 0.735] |
| `siamese_emb` (genre) | 0.691 [0.657, 0.723] | 0.685 [0.651, 0.718] | 0.666 [0.631, 0.701] |

The MLP head trained on human judgements is ahead of `mert` by +2.3 to +4.2
points and of `siamese_emb` by +1.7 to +5.5. The sign is the same for the three
seeds, but only three of those six intervals exclude zero before correction,
and **none of the 15 declared differences survives Holm**: the smallest
corrected p is 0.195, and the effect is about the size of the ±4 points this
corpus can resolve. The genre head ties with `mert` (−1.3 to +1.2 points). The
MLP head falls inside the 69.5–75.6 % that Wolff et al. (2012) report for
metrics learned on these constraints, and the linear map sits at the edge of
that range.

Family A on `fma_test` (dedup, 95 % intervals by bootstrap over artists). This
family is **circular for `siamese_emb`**, which is trained with the genre
labels it is scored against. `mert` scores R@10 0.059 [0.050, 0.065], MAP
0.361 [0.297, 0.414] and nDCG@10 0.609 [0.522, 0.674]:

| Representation | Seed | R@10 | MAP | nDCG@10 |
|---|---|---|---|---|
| `siamese_emb` | 0 | 0.058 [0.051, 0.065] | 0.445 [0.385, 0.516] | 0.592 [0.522, 0.657] |
| | 1 | 0.058 [0.051, 0.065] | 0.439 [0.378, 0.512] | 0.595 [0.523, 0.663] |
| | 2 | 0.057 [0.050, 0.064] | 0.434 [0.371, 0.516] | 0.575 [0.510, 0.644] |
| `human_siamese` (MLP) | 0 | 0.038 [0.033, 0.042] | 0.243 [0.223, 0.262] | 0.393 [0.342, 0.438] |
| | 1 | 0.047 [0.040, 0.054] | 0.288 [0.251, 0.317] | 0.493 [0.419, 0.556] |
| | 2 | 0.036 [0.031, 0.041] | 0.226 [0.207, 0.245] | 0.377 [0.326, 0.425] |
| `human_siamese` (linear) | 0 | 0.045 [0.039, 0.050] | 0.271 [0.243, 0.292] | 0.472 [0.408, 0.519] |
| | 1 | 0.055 [0.046, 0.062] | 0.337 [0.279, 0.388] | 0.576 [0.490, 0.642] |
| | 2 | 0.048 [0.041, 0.054] | 0.283 [0.249, 0.313] | 0.498 [0.434, 0.557] |

The paired differences are that run's `metrics/retrieval_deltas.csv`, with
10 000 resamples and Holm over all 45 rows (`p_holm_family`). `siamese_emb`
ties with `mert` on R@10 and nDCG@10 and is ahead of it on MAP by +0.073 to
+0.084, significant for seeds 0 and 1 but not for seed 2 (corrected p 0.124; an
earlier CPU training of that seed gave +0.075 and 0.034, so that verdict is
fragile). Both human-trained variants fall below `mert` on every metric and
seed, all significant. They also fall below `siamese_emb`, all significant
except the linear map with seed 1 on R@10 and nDCG@10. Each head helps,
at most, on the criterion it was trained for. This evaluation cannot separate
how much of either cross result comes from the training signal and how much
from the change of corpus (other music, nothing above 8 kHz in MagnaTagATune).

Overfitting (`metrics/overfitting_summary.csv` of the `e12_overfitting` run),
mean over 10 folds × 3 seeds, with the range over folds:

| Variant | Training | Inner fold | Out of fold | Gap (training − out of fold) |
|---|---|---|---|---|
| MLP head | 0.938 [0.792, 1.000] | 0.764 [0.698, 0.826] | 0.712 [0.605, 0.826] | 0.225 [0.036, 0.392] |
| Linear map | 0.939 [0.722, 1.000] | 0.747 [0.674, 0.826] | 0.701 [0.605, 0.779] | 0.238 [0.052, 0.395] |

Both variants memorise their training constraints, and the agreement on the
inner validation fold is already at its level after the first epoch. The
linear map does not avoid overfitting. It is about 1 point below the MLP head
out of fold, well within the ±4 points this corpus can resolve. The
validation curves are in `report/figures/generated/validation_curves.pdf`; the
report discusses the limits of this comparison in its evaluation protocol and
results chapters.

#### Model comparison

e08 (`configs/experiments/e08_model_comparison.yaml`) scores five trained
models on `fma_test`, seeds 0–2 each, against `mert`, `mfcc`, `acoustic` and
three `random` seeds. Two of them are heads over cached vectors: `siamese_emb`
(MERT's layer 6) and `siamese_desc` (the 141 acoustic descriptors). The other
three, `siamese_mel` (contrastive), `triplet_mel` (triplet) and `cnn` (genre
classifier, embedding taken below the classifier), are the same convolutional
backbone over log-mel spectrograms and differ only in the loss. Every trained
model is fitted on the genre labels it is then scored against, so this family
is circular for all of them.

Every trained model of e08 is selected the same way: its hyperparameters are
chosen on Recall@10 over `fma_validation` with seed 42, which no run evaluates,
and seeds 0, 1 and 2 are then trained at the winning point. Nothing is selected
on test, and no evaluated seed is the one that won the grid. The two heads were
selected this way when they were added, over margin {0.25, 0.5, 1.0} × lr
{1e-3, 1e-4} (see their configuration files). The spectrogram models were
selected the same way, on a GPU, over a 2 × 2 grid each. The validation Recall@10
of every grid point is in each model's configuration file:

| Model | Grid | Chosen | Validation R@10 of the grid |
|---|---|---|---|
| `siamese_mel` | margin {0.25, 0.5} × lr {1e-3, 1e-4} | margin 0.5, lr 1e-4 | 0.0505–0.0576 |
| `triplet_mel` | margin {0.1, 0.2} × lr {1e-3, 1e-4} | margin 0.1, lr 1e-4 | 0.0551–0.0590 |
| `cnn` | weight decay {1e-4, 1e-3} × lr {1e-3, 1e-4} | weight decay 1e-4, lr 1e-4 | 0.0557–0.0568 |

Every grid point stopped early, by epoch 60 of 100. Two `siamese_mel`
points with lr 1e-3 collapsed on validation (effective rank 5.9 and 9.1, below
the threshold of 10); the chosen points did not.

The grids are not the same size: six points for the heads, four for each
spectrogram model. This is a declared deviation from an equal tuning budget,
made because of cost (a spectrogram model trains for up to 100 epochs of about
15 minutes each on a CPU). The `cnn` has no margin, so its first axis is the
weight decay.

Each grid point is one training, in a process of its own. Recall@10 on
`fma_validation` at the best epoch is `best_recall_at_10` in
`outputs/checkpoints/<model>-<hash8>/training.json`, and `musicsim train`
prints it when the training ends. The winning values go into
`configs/extractors/<model>.yaml`. The grid's seed-42 checkpoints are not part
of e08, whose models are trained afterwards with seeds 0–2. Values on the
command line are parsed as YAML, so write `1.0e-4`, not `1e-4`, which YAML
reads as a string:

```bash
# one grid point: the model's configuration file, with the grid values as overrides
musicsim train configs/experiments/e08_model_comparison.yaml --extractor siamese_mel \
    -o seed=42 -o extractor.training.margin=0.25 -o extractor.training.lr=1.0e-4 \
    -o runtime.training_device=cuda
```

Training needs a GPU in practice: one full training of a spectrogram model
takes about 25 hours on a CPU (about 15 minutes per epoch, at most 100 epochs),
hence `-o runtime.training_device=cuda` (see
[Running experiments](#running-experiments)). Once the winning values are in
the configuration files, every trained label of e08 (`<model>_s{0,1,2}`) is
trained the same way as in e12, by its label, and then e08 runs:

```bash
musicsim train configs/experiments/e08_model_comparison.yaml siamese_mel_s1 \
    -o runtime.training_device=cuda
musicsim run configs/experiments/e08_model_comparison.yaml
musicsim run configs/experiments/e08_model_comparison_vs_cnn.yaml
```

Seeds 0–2 at the chosen points, on an RTX 2070, up to three trainings at a
time. Validation Recall@10 is `best_recall_at_10`; no seed collapsed, and every
one stopped early:

| Model | Validation R@10, mean over seeds 0–2 (range) | Time per seed |
|---|---|---|
| `siamese_emb` | 0.0613 (0.0612–0.0613) | about 1 minute |
| `triplet_mel` | 0.0586 (0.0574–0.0597) | 25–44 minutes |
| `siamese_mel` | 0.0572 (0.0568–0.0575) | 23–40 minutes |
| `cnn` | 0.0564 (0.0560–0.0567) | 18–23 minutes |
| `siamese_desc` | 0.0476 (0.0473–0.0480) | 75–81 minutes, almost all of it extracting the `acoustic` input on 4 CPU workers |

The `acoustic` input is extracted once per seed because the seed enters every
feature cache key (`musicsim.embeddings`), even for an extractor that does not
use it.

The best siamese model was declared on these validation figures, before any
run on test: the metric-learning model with the highest mean, `siamese_emb`
(`cnn` is the classifier and not a candidate). A second family of paired
differences, in `configs/experiments/e08_model_comparison_vs_cnn.yaml`, compares
it and `siamese_desc` against `cnn`, each seed against the same seed: 6 pairs,
Holm over their 18 rows. Both siamese models are heads over cached vectors and
`cnn` reads spectrograms, so that comparison mixes the training signal with the
input; `siamese_mel` and `triplet_mel` share `cnn`'s input.

Results on `fma_test`, runs at commit `93fea77`, clean tree, 10 000 resamples:
`e08_model_comparison` `20261228-105845_dbbdf7ae` and
`e08_model_comparison_vs_cnn` `20261228-110206_beb588c6`. Neither run trained
anything: every checkpoint was read. Dedup variant, mean over seeds 0–2 with
the standard deviation across seeds (`seed_variability_table`). Every
trained model's interval for a single seed (bootstrap over artists) is about as
wide as `mert`'s: R@10 0.059 [0.050, 0.065], MAP 0.361 [0.297, 0.414],
nDCG@10 0.609 [0.522, 0.674]. Like every trained model, `siamese_emb` is
scored against the genre labels it was trained on, so this family is circular
for all of them:

| Representation | R@10 | MAP | nDCG@10 |
|---|---|---|---|
| `mert` | 0.0585 | 0.361 | 0.609 |
| `siamese_emb` | 0.0576 ± 0.0009 | 0.440 ± 0.006 | 0.588 ± 0.011 |
| `triplet_mel` | 0.0517 ± 0.0013 | 0.378 ± 0.008 | 0.532 ± 0.013 |
| `siamese_mel` | 0.0517 ± 0.0011 | 0.362 ± 0.010 | 0.535 ± 0.011 |
| `cnn` | 0.0515 ± 0.0003 | 0.365 ± 0.006 | 0.529 ± 0.005 |
| `siamese_desc` | 0.0413 ± 0.0005 | 0.297 ± 0.002 | 0.425 ± 0.006 |
| `acoustic` | 0.0404 | 0.271 | 0.423 |
| `mfcc` | 0.0350 | 0.240 | 0.364 |
| `random` | 0.0128 ± 0.0005 | 0.131 ± 0.0004 | 0.125 ± 0.004 |

No model collapsed on `fma_test`. The effective rank is 26.8 at the lowest
(`cnn`), and the mean cosine is 0.864 at the highest (`siamese_emb`).

Against `mert` (45 rows, Holm in `p_holm_family`), dedup variant:

- **No trained model beats `mert` on R@10 or nDCG@10.**
- `siamese_emb` ties on R@10 and nDCG@10 and is ahead on MAP by +0.073 to
  +0.084. That difference survives Holm only for seed 0, though the uncorrected
  intervals of all three seeds exclude zero.
  In [e12](#genre-vs-human-judgements) the same differences survive for seeds 0
  and 1: the uncorrected p-values are identical, but Holm runs over a different
  family.
- The three spectrogram models fall behind on R@10 (−0.006 to −0.008) and on
  nDCG@10 (−0.064 to −0.090), and tie on MAP. 12 of their 18 R@10 and nDCG@10
  rows survive Holm, all six of `cnn`'s among them.
- `siamese_desc` falls behind `mert` on all 9 of its rows. It stays close to
  its own untrained input, `acoustic` (R@10 0.041 against 0.040, MAP 0.297
  against 0.271), a pair that is not in the family.

With the artist filter, every item of the query's artist is left out of the
ranking. Under it, `siamese_emb` is ahead of `mert` on all three metrics for
every seed, all significant after Holm: R@10 +0.010 to +0.015, MAP +0.105 to
+0.112, nDCG@10 +0.060 to +0.075. The spectrogram models then tie with `mert`
on R@10 and nDCG@10 and gain only on MAP: `triplet_mel` for every seed,
`siamese_mel` for seed 0. So part of `mert`'s lead in the dedup variant comes
from retrieving the query's own artist.

Against `cnn`, each seed against the same seed (18 rows, Holm), every
difference is significant in every variant:

- `siamese_emb` is ahead: R@10 +0.005 to +0.007, MAP +0.069 to +0.080,
  nDCG@10 +0.051 to +0.062.
- `siamese_desc` is behind: R@10 −0.010, MAP −0.060 to −0.073, nDCG@10 about
  −0.10.

Both comparisons mix the training signal with the input (cached vectors
against spectrograms). On the same input, the three losses give the same R@10
to within 0.0002, and MAP within 0.016, with `triplet_mel` highest. No family
tests those pairs.

Overfitting review: no hyperparameter was revisited after test. The same
scores were computed with each split as its own gallery (raw variant). Recall
depends on the gallery size, so the comparison is the ratio to `mert` within a
split:

- **The spectrogram models were already behind `mert` on validation.** Their
  R@10 ratio is 0.93–0.97 on validation and 0.88–0.89 on test, so the loss on
  test is not a selection effect.
- They fit the training split much better than `mert` does: the MAP ratio is
  1.48–1.92 on training, 1.09–1.21 on validation and 1.00–1.05 on test. That
  gap is overfitting to the training artists, which early stopping on
  validation limits but does not remove.
- `siamese_emb` keeps more of its gain: its MAP ratio is 1.90 on training,
  1.29 on validation and 1.22 on test.
- In every training curve, validation R@10 at the last epoch is at most 0.0018
  below the best epoch.


#### The MERT cache is not distributed

The 13-layer caches are not published, neither in this repository nor as a
separate download: anyone reproducing the results extracts them. About a third
of the FMA tracks are under licences that forbid derivatives, and whether a
vector of averaged MERT activations counts as a derivative is an open legal
question; MagnaTagATune publishes no licence at all. Against that, the cost of
extracting is small: 27 minutes for `fma_small` and 54 minutes for
MagnaTagATune on a GPU, or about 9 hours for `fma_small` on a CPU. The decision
was taken with the supervisor; [`docs/redistribution.md`](docs/redistribution.md)
records the licence counts behind it.

`22171214` is the cache key: the hash of the `audio` settings and of the model
settings that determine the arrays (name, revision, window length, number of
layers, hidden size). Running `configs/experiments/e01_mert_baseline.yaml`, or
any experiment that composes the same FMA audio settings and `mert` extractor,
the extractor finds an existing cache directory with that key and skips the
extraction, which is what makes copying the directory between one's own
machines enough. If any of those settings changes, the key changes, the cache
is ignored and MERT is extracted again. The titular layer, the device and the
batch settings are not part of the key.

Expensive artefacts are cached under the hash of the configuration that produced
them, so re-running with unchanged parameters reuses the result. Every run also
records the git commit, whether the tree was dirty, dependency versions, the
seed, the platform and stage timings in `run.json`, which is what lets a number
in the report be traced back to the code that produced it.

Individual stages (`extract`, `embed`, `graph`, `evaluate`) exist for
development and read the same configuration files, never a different code path.

## Tests

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

The suite runs on synthetic data and needs no corpus, so it finishes in seconds
on a clean clone. Tests that need real audio are marked `slow`
(`pytest -m "not slow"` skips them).

## Status

The framework is built incrementally; each milestone ends green with its own
acceptance criterion and adds its draft of the corresponding report section.

| Stage | Deliverable | State |
|---|---|---|
| Scaffold | Configuration, paths, registries, run log, CLI, tests, report skeleton | **done** |
| **S1 Baselines** | FMA download with checksums and item index | **done** |
| **S1 Baselines** | Audio, log-mel cache, `mfcc` and `random` extractors, embeddings | **done** |
| **S1 Baselines** | kNN graph, near-duplicate detection, retrieval metrics (Recall@K, MAP, nDCG@10, P@10) over the `fma_test`/`fma_all` galleries, clustered bootstrap with Holm correction; e01, e02 | **done** |
| **S1 Baselines** | `mert` extractor (13 layers) and titular layer selection on real FMA validation data | **done** |
| **S1 Baselines** | e01 (MERT): full `fma_test`/`fma_all` comparison against `mfcc`/`random` | **done** — extracted on a GPU in 27 minutes; results in [MERT](#mert) |
| **S1 Baselines** | Paired MERT–MFCC difference with Holm correction | **done** — `musicsim/evaluation/deltas.py`; significant on R@10, MAP and nDCG@10 ([MERT](#mert)). `musicsim run` writes `metrics/retrieval_deltas.csv` for the families declared in `evaluation.retrieval.comparisons` (e08, e12) |
| **S2 Graphs** | Structure and hubness of the kNN graph (`structure` evaluator, e03) | **done** — hubness, reciprocity, homophily, clustering, components, Louvain communities, paired subsampling intervals, comparison between graphs, neighbour-vote accuracy, graph export and figures. `fma_test` (795 nodes after collapsing 5 near-duplicates, k = 10, 95 % interval over artist subsamples): k-occurrence skewness 2.37 [1.96, 2.62] for `mfcc` vs. 0.18 for `random_s0`, label homophily 0.35 [0.33, 0.39] vs. 0.12, Louvain–genre NMI 0.19 [0.15, 0.22] vs. 0.03. `fma_all` (7978 nodes, point estimates): NMI 0.133 for `mfcc` (below the 0.15–0.30 range expected by the plan; Louvain resolution left at 1.0), giant component 100 %, skewness 4.70 vs. 0.29–0.32 for `random`, homophily 0.327 vs. 0.122–0.127 (the P@10 of `random` without deduplication is 0.124). Everything is similarity by genre labels |
| **S2 Graphs** | Graph variants and robustness, similarity measures, fuzzy graphs and memberships | **in progress** — graph variants (e06) and audio robustness (e07) run and reproducible (two runs give identical CSV files); results are read by sign and enter no significance family. Pending: similarity measures, fuzzy graphs and memberships, and the learned representations (`mert`, `siamese_emb`) in the graph experiments |
| **S2 Graphs** | MagnaTagATune ground truth and human-triplet evaluation | **done** — download and index of the 25 863 clips, the 860 constraints reproducing Wolff et al. 2012 exactly, agreement evaluator and e04 with `mert`, `mfcc` and `random`; results in [Human triplets on MagnaTagATune](#human-triplets-on-magnatagatune). Tag-based relevance on MTT is still pending |
| **S2 Graphs** | Classical classification and probing | pending |
| **S3 Siamese** | Siamese head over MERT trained on genre (`siamese_emb`) and on MagnaTagATune's human judgements (`human_siamese`, out of fold), e12 in both families, overfitting gap and validation curves | **done** — results in [Genre vs. human judgements](#genre-vs-human-judgements) |
| **S3 Siamese** | Siamese over spectrograms and descriptors, triplet and CNN | **done** — `siamese_desc`, `siamese_mel`, `triplet_mel` and `cnn`, the validation grids of the spectrogram models (seed 42), seeds 0–2 of the five trained models on a GPU, and both e08 runs on test; results in [Model comparison](#model-comparison) |
| **S4 Comparison** | Paired model comparison, export, final writing | pending |
| **S5 Extension** | Graph neural network for link prediction | deferred until S4 is reproducible |

## Licence

The code is under the **MIT** licence: see [`LICENSE`](LICENSE). The corpora are
not redistributed and keep their own terms, documented in each
`datasets/*/README.md`; third-party libraries keep theirs. The LaTeX template
under `report/texis/` is TFGTeXiS, distributed by the Facultad de Informática of
the Universidad Complutense de Madrid.

[`docs/sources.md`](docs/sources.md) records every external source, what it
contributes and whether it has been verified.

---

Bachelor's thesis (*Trabajo de Fin de Grado*), Facultad de Informática,
Universidad Complutense de Madrid.
