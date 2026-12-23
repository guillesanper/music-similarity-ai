# Sources

Annotated list of every external source the project relies on. The BibTeX keys
are the ones in [`report/bibliography.bib`](../report/bibliography.bib); keep the
two files in step, so that a citation in the report can always be traced to a
line here.

**Status**
- `[verified]` — read, or checked against the primary source, and the claim
  attributed to it here is the claim it actually makes.
- `[to read]` — located and cited from a secondary source, not yet read in full.
  Anything the report states on its authority has to be promoted to `[verified]`
  before submission (V.11).

---

## Datasets

### `Defferrard2017` — FMA: A Dataset for Music Analysis `[verified]`
<https://github.com/mdeff/fma> · <https://arxiv.org/abs/1612.01840>

The primary corpus. `fma_small` is 8000 excerpts of 30 s, 8 genres, 1000 each.

*What it gives.* The audio, the metadata (`tracks.csv`, `genres.csv`), the
official training/validation/test split, and the genre hierarchy.

*Where it is used.* Every FMA experiment: `musicsim/datasets/fma.py`,
`configs/datasets/fma_small.yaml`, report section 3.1, and the download
instructions in `datasets/fma/README.md`.

*Licence.* Code MIT, metadata CC BY 4.0, audio under the licence each artist
chose. The audio is not redistributed here.

*Caveats that the code encodes.* `tracks.csv` has a two-row header. Six excerpts
are unusable and are excluded: `99134`, `108925`, `133297` are about 1 KB with no
decodable audio, and `98565`, `98567`, `98569` decode but last far less than 30 s.

---

### `Law2009` — Evaluation of Algorithms Using Games: The Case of Music Tagging `[verified]`
<https://archives.ismir.net/ismir2009/paper/000019.pdf> ·
dataset: <https://mirg.city.ac.uk/codeapps/the-magnatagatune-dataset>

MagnaTagATune: 25 863 clips of about 29 s from 5405 Magnatune songs, 188 tags,
270 artists, collected through the TagATune game. The second corpus, used for
evaluation only.

*What it gives.* `clip_info_final.csv`, `annotations_final.csv` and, decisively,
`comparisons_final.csv`, the odd-one-out votes that are the only human
similarity judgements in the project.

*Where it is used.* `musicsim/datasets/mtt.py`, `configs/datasets/mtt.yaml`,
experiment `e04`, report sections 3.2, 3.3, 5.4 (the triplet protocol and its
limitations) and 6.6 (the family B results).

*Licence.* **None is published.** MARBLE lists MTT as not commercially
available. Academic use is well established; the report says exactly this rather
than claiming a licence that does not exist.

*Caveats.* The audio is 16 kHz mono MP3, so it carries nothing above 8 kHz, and
the catalogue leans towards classical, new age and electronic music. Three clips
of the archive, `35644`, `55753` and `57881`, are MP3 files of 0 bytes: every
extractor fails on them, so the feature caches hold 25 860 clips. None of them
appears in a similarity constraint.

---

### `Bogdanov2019` — The MTG-Jamendo Dataset `[verified]`
<https://github.com/MTG/mtg-jamendo-dataset>

*What it gives.* 55 525 full tracks with genre, instrument and mood/theme tags.

*Where it is used.* **Rejected**, and the report says why: covering the standard
split-0 test set means downloading about 166 GB, the items are whole tracks
rather than excerpts, and the tags are written by whoever uploaded the music, so
the result would be another metadata proxy at a disproportionate cost.

---

## Similarity ground truth and evaluation

### `Wolff2012` — A Systematic Comparison of Music Similarity Adaptation Approaches `[verified]`
<https://openaccess.city.ac.uk/id/eprint/2963/1/ismir2012.pdf>

The source of the protocol this project reproduces.

*What it gives.* The derivation of similarity constraints from the odd-one-out
votes: a vote for the outlier *k* of a triplet *(i, j, k)* yields d(i,j) < d(i,k)
and d(j,i) < d(j,k), and two-cycles are removed by subtracting opposing votes.
It also gives the reference numbers: 15 300 edges, 1598 unique, **860 consistent
constraints of weight 6898, over 337 triplets and 993 clips**, and the accuracy
of learned metrics, 69.5–75.6 %.

*Where it is used.* `musicsim/datasets/mtt.py` asserts every one of those counts;
`musicsim/evaluation/triplets.py`; experiment `e04`; report sections 3.3, 5.4 and
6.6.

---

### `Karamanolakis2016` — Audio-Based Distributional Semantic Models `[verified]`
<https://arxiv.org/abs/1612.08391>

*What it gives.* The reference figure for an untrained audio descriptor on those
same constraints: a bag of audio words over MFCC + Δ + ΔΔ satisfies
**63.6–64.6 %** of them, and fusing audio with tags reaches 73.1 %. This is the
number the MFCC baseline of this project is read against.

*Where it is used.* Report section 5.4 (reference points) and section 6.6, where
the MFCC baseline of experiment `e04` (0.656 [0.625, 0.689]) is read against
it.

---

### `Lee2020` — Disentangled Multidimensional Metric Learning for Music Similarity `[verified]`
<https://arxiv.org/abs/2008.03720>

Jongpil Lee, Nicholas J. Bryan, Justin Salamon, Zeyu Jin and Juhan Nam, IEEE
International Conference on Acoustics, Speech and Signal Processing (ICASSP
2020), pp. 6–10, DOI 10.1109/ICASSP40776.2020.9053442 (authors, pages and DOI
checked against the Crossref record).

*What it gives.* Similarity is multidimensional, and a set of 879 high-agreement
human triplets over the Million Song Dataset. That set is **dim-sim**, the
dataset of user similarity ratings released with the paper
(<https://jongpillee.github.io/multi-dim-music-sim/>): 4000 triplets sampled
from the test split, each judged by 5 to 12 listeners, who chose which of two
tracks sounded more similar to the anchor (39 440 annotations); a triplet is
kept when at least 90 % of its annotators agree. A spot check of section 3.1 of
the arXiv version confirms the name and these counts.

*Where it is used.* Related work (report section 2.4) and the future-work
section (8.2), where multidimensional similarity is a candidate. Not used as
data: the MSD audio is not freely available. For the discussion of the ground
truth, dim-sim is a public set of listener triplets to set beside the
MagnaTagATune constraints (`Wolff2012`): a choice between two tracks against an
anchor rather than an odd-one-out vote, and filtered by agreement rather than
turned into weighted constraints.

---

### `Cleveland2020` — Content-Based Music Similarity with Triplet Networks `[to read]`
<https://arxiv.org/abs/2008.04938>

Joseph Cleveland, Derek Cheng, Michael Zhou, Thorsten Joachims and Douglas
Turnbull, arXiv:2008.04938, 2020 (v1 of 11 August 2020, v2 of 7 December 2022).
A preprint: the arXiv page gives no journal reference and OpenAlex lists no
published version. The PDF is set in the ICML template, whose footer names
ICML 2020; that is not taken as a publication record.

*What it gives.* Artist identity as a relevance signal on FMA: triplet networks
trained so that two songs by the same artist end up closer than a song by
another artist, the third song drawn at random or by shared genre. Each of the
2529 artists of the evaluation set gives one random query, the whole set
(25 290 songs) is ranked by Euclidean distance, the other songs of the query's
artist are the relevant ones, and the retrieval AUC is averaged. A spot check of
the PDF (the experiments section and table 1, not a reading) confirms the
reference figure: the Euclidean distance over the 518 dimensions of
`features.csv`, z-scored, reaches 0.825 (0.800 on the raw vectors; 0.900 and
0.883 for the triplet networks with random and genre triplets).

*Where it is used.* Justifies the `artist_filter` variant of the retrieval
evaluation, which drops every track by the query's artist
(`musicsim/evaluation/retrieval.py`, `musicsim/evaluation/graph_retrieval.py`,
`musicsim/evaluation/variants.py`; listed in `configs/base.yaml`), and the
`same_artist` relevance function (planned: the only relevance function today is
`label_match`, `musicsim/relevance/label_match.py`). Report section 2.4 cites
it inside a `\todo`; section 5.2 describes `artist_filter` without citing it.
Read it in full before the report leans on the 0.825.

---

### `Vohra2026` — Interpretable and Perceptually-Aligned Music Similarity with Pretrained Embeddings `[to read]`
<https://arxiv.org/abs/2601.19109>

Arhan Vohra and Taketo Akama, arXiv:2601.19109, 2026 (v1 of 27 January 2026).
A preprint: the arXiv page gives no journal reference and OpenAlex lists no
published version. Licence of the paper: CC BY-SA 4.0 (arXiv page); only
cited. Not yet read: everything below comes from the abstract, except the
name of the ABX data set, taken from a spot check of the paper's arXiv HTML
version (its reference list cites `Hashizume2025`) on 2026-12-23.

*What it gives.* According to the abstract: pretrained text-audio embeddings
(CLAP and MuQ-MuLan), with no fine-tuning, reach a perceptual alignment on
similarity tasks comparable to that of metric learning trained for the task;
and a method that goes beyond that baseline by aligning pretrained embeddings
with source separation and a linear optimisation on ABX preference data from
listening tests, which gives interpretable instrument-wise weights.

*Where it is used.* Nowhere yet: not in the code and not cited in the report.
Candidate for related work (report section 2.4) and for the discussion of
experiment `e12` (`configs/experiments/e12_genre_vs_human_mtt.yaml` and
`e12_genre_vs_human_fma.yaml`).

*Warnings.* Close to `e12`, but only the abstract was checked. In common: frozen
pretrained audio embeddings scored against human similarity judgements, and a
linear map fitted on such judgements (as the linear variant of `human_siamese`
over MERT's titular layer). Differences, as far as the abstract goes: other
embeddings (CLAP and MuQ-MuLan, trained with text, where `e12` uses MERT); other
judgements (ABX preferences from listening tests, Inst-Sim-ABX,
`Hashizume2025`, where `e12` uses the 860
odd-one-out constraints of MagnaTagATune, `Wolff2012`); source separation and
per-instrument weights, which `e12` does not have; and the abstract reports no
head trained on genre, which is what `e12` sets against the human-trained
heads. A 2026 preprint, not peer reviewed as far as the arXiv page shows.

---

### `Ellis2002` — The Quest for Ground Truth in Musical Artist Similarity `[to read]`
<https://doi.org/10.5281/zenodo.1415602>

Daniel P. W. Ellis, Brian Whitman, Adam Berenzweig and Steve Lawrence,
Proceedings of the 3rd International Conference on Music Information Retrieval
(ISMIR), Paris, France, pp. 170–177, 2002. Authors, title, venue and year
checked against the Zenodo record of the ISMIR proceedings; the pages come from
OpenAlex and match the eight pages of the PDF, which prints no page numbers.
The URL given here before (`archives.ismir.net/ismir2002/paper/000060.pdf`)
returned 404 on 2026-12-23. Not yet read.

*What it gives.* The canonical statement of the problem: there is no ground truth
for musical similarity, and every substitute distorts it. According to the
abstract: several attempts to build a full similarity matrix for some 400
popular artists by regularizing limited subjective judgement data, evaluated
against direct judgements collected in a web survey in April 2002; subjective
artist similarities vary a lot between users, "casting doubt on the concept of
a single 'ground truth'", but the best measure agrees reasonably with the
survey and is a usable stand-in. The introduction lists the problems behind
this: individual variation, multiple dimensions, asymmetry, and the variability
and span of an artist's output.

*Where it is used.* Report section 1.1: the `\todo` of `01_introduction.tex`
asks to cite it for the ground-truth problem. Located through
`Karamanolakis2016`.

*Warnings.* It is about artist similarity, whereas this project's ground truth
is at track or clip level (genre labels on FMA, the MagnaTagATune constraints
of `Wolff2012`). Licence of the paper: the Zenodo record gives "other,
non-commercial"; only cited.

---

### `Logan2003` — Toward Evaluation Techniques for Music Similarity `[to read]`
<https://doi.org/10.7916/D8H99FK6>

Beth Logan, Daniel P. W. Ellis and Adam Berenzweig, SIGIR 2003 Workshop on the
Evaluation of Music Information Retrieval Systems, Toronto, Canada, 1 August
2003. Authors, title, workshop and date checked against the record in Columbia
Academic Commons, which holds the PDF. No page numbers: the five-page PDF
prints none, and neither that record nor OpenAlex gives any. OpenAlex also
lists an HP Labs technical report of the paper (HPL-2003-159), whose PDF did
not download on 2026-12-23. Not yet read.

*What it gives.* Early evaluation methodology for similarity measures. According
to the abstract: a database of acoustic and web-mined data for 400 popular
artists, shared as features rather than audio to avoid copyright problems; an
evaluation methodology that lets any data source act as the ground truth and
shows which one forms the best collective ground truth; and a methodology for
similarity judgements collected from people through a survey.

*Where it is used.* Report section 1.1, alongside `Ellis2002`. Located through
`Karamanolakis2016`.

*Warnings.* Like `Ellis2002`, it works with artist similarity; the introduction
says the techniques extend to song similarity given a suitable database.

---

### `Downie2008` — The Music Information Retrieval Evaluation Exchange (2005–2007): A Window into Music Information Retrieval Research `[to read]`
<https://doi.org/10.1250/ast.29.247>

J. Stephen Downie, Acoustical Science and Technology 29(4), pp. 247–255, 2008.
Checked against Crossref; open access on J-STAGE. Not yet read.

*What it gives.* An overview of MIREX, the community evaluation campaign of MIR
systems, from 2005 to 2007, including the Audio Music Similarity and Retrieval
task (AMS, run in 2006 and 2007). A spot check of the PDF (not a reading): in
AMS the systems are evaluated post hoc by volunteers, who judge the similarity
between a query "seed" and each retrieved "candidate" on a broad scale (Not
Similar, Somewhat Similar, Very Similar) and on a fine, continuous, 10-point
scale. The abstract adds the "glass ceiling" that spectral approaches seem to
reach, which the MIREX results support, and that the test collections cannot
be used outside the annual MIREX cycle because of intellectual property issues.

*Where it is used.* Nowhere yet: not in the code and not cited in the report.
Candidate for report sections 1.1 (what is used instead of a ground truth) and
2.4 (`sec:similarity-ground-truth`), as the community evaluation of audio
similarity against human graders.

*Warnings.* AMS judgements are graded scores on seed–candidate pairs, whereas
the MagnaTagATune constraints used in `e12` (`Wolff2012`) are relative choices
within a triplet; and the MIREX collections are not distributed, so the
project cannot evaluate against them. The paper does not name the tool the
graders used; that it was Evalutron 6000 (`Gruzd2007`) is not confirmed by any
source checked here. Its analysis of human similarity judgements is cited as
M. C. Jones, J. S. Downie and A. F. Ehmann, "Understanding human judgments of
similarity in music information retrieval", ISMIR 2007, pp. 101–106 (as
`Downie2008` cites it; not checked: the same pages are given there for another
ISMIR paper).

---

### `Gruzd2007` — Evalutron 6000: Collecting Music Relevance Judgments `[to read]`
<https://doi.org/10.1145/1255175.1255307>

Anatoliy A. Gruzd, J. Stephen Downie, M. Cameron Jones and Jin Ha Lee,
Proceedings of the 7th ACM/IEEE-CS Joint Conference on Digital Libraries
(JCDL), Vancouver, Canada, p. 507, 2007: a one-page paper. Checked against
Crossref (title "Evalutron 6000", subtitle "collecting music relevance
judgments"). Closed access: OpenAlex has no abstract and no open copy, and the
MIREX wiki (`music-ir.org`) did not respond on 2026-12-23. Not yet read:
nothing below comes from the paper.

*What it gives.* By its title, a system for collecting music relevance
judgements, from the same group that runs MIREX (`Downie2008`). That it is the
tool through which the AMS graders gave their broad and fine scores is
expected but not confirmed here.

*Where it is used.* Nowhere yet. Candidate for report section 2.4, next to
`Downie2008`, only if the report describes how the AMS judgements were
collected.

---

### `Hashizume2025` — Investigation of Perceptual Music Similarity Focusing on Each Instrumental Part (Inst-Sim-ABX) `[to read]`
<https://doi.org/10.1109/ICASSP49660.2025.10887810>

Yuka Hashizume and Tomoki Toda, IEEE International Conference on Acoustics,
Speech and Signal Processing (ICASSP), Hyderabad, India, pp. 1–5, 2025.
Checked against Crossref and the arXiv page (arXiv:2502.02138, v1 of
4 February 2025, comment "Accepted ICASSP 2025"). Dataset, the "Instrumental
Similarity ABX Dataset": <https://github.com/zume06/Inst-Sim-ABX-Dataset>.
Not yet read.

*What it gives.* The Inst-Sim-ABX dataset of human similarity judgements.
According to the abstract: a large-scale ABX listening test on the tracks and
stems of the test set of Slakh2100 (synthesized multitrack songs), judged from
four perspectives (timbre, rhythm, melody and overall); perceptual similarity
varies with the instrumental part attended to, rhythm and melody weigh more
than timbre (except the melody of drums), and earlier similarity features
mainly capture timbre. According to the dataset README: 5-second segments of
stems (drums, bass, piano, guitar, residuals) and of the mix; two
configurations, XYC (Y another segment of X's track, C from another track) and
XAB (three different tracks); each answer is A+, A−, B+ or B− per perspective;
dummy questions remove inattentive subjects; 26 898 valid answers.

*Where it is used.* Nowhere yet. Candidate for report section 2.4, as a recent
set of human judgements, and for the discussion of `e12`, together with
`Vohra2026`, which evaluates on it.

*Warnings.* The number of subjects differs between sources: the ICASSP
abstract says 586, the README corrects it to 632 (and those in the additional
experiments from 328 to 347), and `Vohra2026` reports 281 unique subjects; the
README says the number of unique subjects did not change, without giving it.
The README also points to a later paper in APSIPA Transactions on Signal and
Information Processing (2026,
<https://www.emerald.com/atsip/article/15/1/249/1359544>) as the one with the
correct figures; not checked. Licence: the repository has no licence file, and
the README allows research use only on condition of citing the paper. The
audio is not in the repository: segments are given as indices into Slakh2100.
Not used by the project: its judgements are ABX choices on synthesized audio,
whereas `e12` uses odd-one-out constraints on real recordings
(`Wolff2012`).

---

### `Jarvelin2002` — Cumulated Gain-Based Evaluation of IR Techniques `[to read]`
<https://doi.org/10.1145/582415.582418>

Kalervo Järvelin and Jaana Kekäläinen. *ACM Transactions on Information
Systems* 20(4), 2002, pp. 422–446 (authors, volume, issue, pages and DOI checked
against the Crossref record; the paper itself is not yet read).

*What it gives.* Discounted cumulated gain (DCG) and its normalised form (nDCG):
the gain of each retrieved item is discounted by its rank, and the sum is divided
by that of the ideal ranking, so that 1 means every relevant item is at the top.

*Where it is used.* `musicsim/evaluation/retrieval.py` (`metrics_from_order`):
nDCG@k with binary relevance (same `genre_top`), discount `1 / log2(rank + 1)`
and an ideal DCG with `min(k, n_relevant)` relevant items at the top. Reported by
every experiment that runs the retrieval evaluator: `e01_mfcc_baseline`,
`e01_mert_baseline`, `e02_pca_ablation`, `e08_model_comparison` and
`e12_genre_vs_human_fma`. Report section 5.2 lists nDCG@10 among the headline
metrics; its formulas are still a `\todo` there. To check when reading: whether
the paper's discount is the `1 / log2(rank + 1)` of the code or another form, in
which case the report should present the code's as a variant. Section 5.2 also
announces a graded nDCG; the code has only binary relevance today (graded
relevance functions are future work in `musicsim/relevance/base.py`).

---

### `Manning2008` — Introduction to Information Retrieval `[to read]`
<https://doi.org/10.1017/CBO9780511809071>

Christopher D. Manning, Prabhakar Raghavan and Hinrich Schütze. Cambridge
University Press, 2008, ISBN 978-0-521-86571-5 (authors, publisher, year, ISBN
and DOI checked against the Crossref record; the book is not yet read). The
chapter and section that define MAP are to be noted when reading: the authors'
online edition did not answer the automated check.

*What it gives.* A textbook definition of the average precision of one ranked
list (the mean, over the relevant items, of the precision at the rank of each)
and of mean average precision (MAP), its mean over queries.

*Where it is used.* `musicsim/evaluation/retrieval.py` (`metrics_from_order`):
MAP over the whole gallery ranking, not truncated at `k`; the module docstring
explains why pushing the exclusion group to the bottom of the ranking gives the
exact full-ranking AP. Same experiments as `Jarvelin2002`. Report section 5.2
lists MAP among the headline metrics, with its formula still a `\todo`. A
textbook stands here for a standard metric; if the report prefers a primary
source, it can be swapped at the writing stage.

---

### `Mauch2013` — The Audio Degradation Toolbox and its Application to Robustness Evaluation `[to read]`
<https://doi.org/10.5281/zenodo.1415862>

Matthias Mauch and Sebastian Ewert, Proceedings of the 14th International
Society for Music Information Retrieval Conference (ISMIR), Curitiba, Brazil,
pp. 83–88, 2013. Authors, title, venue and year checked against the Zenodo
record of the ISMIR proceedings; the pages come from OpenAlex and match the
six pages of the PDF, which prints no page numbers. Not yet read.

*What it gives.* The idea of evaluating how robust an audio method is by
degrading its input in a controlled way: a Matlab toolbox of 14 degradation
units, which can be chained into "real-world" degradations, and experiments on
four music informatics tasks. A spot check of the PDF (not a reading) shows
that *Add Noise* adds noise at a specified signal-to-noise ratio and that
*Speed-up* resamples the audio, which changes pitch and tempo together.

*Where it is used.* Experiment `e07` (`configs/experiments/e07_robustness.yaml`):
`musicsim/perturbations.py` degrades the decoded waveform,
`musicsim/evaluation/robustness.py` and
`musicsim/evaluation/robustness_evaluator.py` measure how much the neighbourhood
of a clip changes. Report sections 5.7 (the robustness paragraph of
`05_evaluation_protocol.tex`) and 6.7 (the robustness subsection of
`06_results.tex`), and chapter 9; none cites it yet. Only the approach is
taken: the toolbox is not used, the conditions are this project's (noise at 30,
20 and 10 dB SNR, gain of ±6 dB, pitch shift and time stretch done separately
with `librosa.effects.pitch_shift` and `time_stretch`, and a central crop, each
keeping the clip's length), and so is the measure (Jaccard@10 of the neighbour
sets against the `identity` condition). Licence: the Zenodo record gives an
"other, non-commercial" licence for the PDF; only cited, not redistributed.

---

## Representations and benchmarks

### `Castellon2021` — Codified Audio Language Modeling (JukeMIR) `[verified]`
<https://arxiv.org/abs/2107.05677> · <https://github.com/p-lambda/jukemir>

*What it gives.* The probing protocol, and the **MFCC reference figures** that
MARBLE itself does not provide: on MagnaTagATune, ROC-AUC 85.8 and AP 30.2 for a
120-dimensional MFCC descriptor (mean and standard deviation of MFCCs, Δ and ΔΔ),
probed with a linear model and a 512-unit MLP.

*Where it is used.* `musicsim/datasets/mtt.py`, whose MagnaTagATune split
(directories `0`-`b` / `c` / `d`-`f`) follows this paper's protocol; report
sections 1, 2 and 7. Planned: the probing classifiers
(`musicsim/evaluation/probes.py` (planned), experiment `e05` (planned)) and the
acceptance criterion of the classical-classification and probing milestone
(stage S2, pending).

*Caveat.* The descriptor here is 80-dimensional, not 120, and the
hyper-parameter grids differ. The comparison is indicative, and the report says
so.

---

### `Yuan2023` — MARBLE: Music Audio Representation Benchmark `[verified]`
<https://arxiv.org/abs/2306.10548> ·
<https://github.com/a43992899/MARBLE>

*What it gives.* The two-level framing this project borrows, and the probing
protocol with a frozen backbone and a 512-unit MLP head.

*Where it is used.* Report sections 1 and 2.2; experiment `e05` (planned).

*Three corrections the report must make, because they are commonly assumed
otherwise.* MARBLE contains **no similarity or retrieval task at all** (cover
song detection is explicitly excluded in v1 and is `[Planning]` in v2); it ships
**no MFCC baseline**, which is why the MFCC numbers come from `Castellon2021`;
and the MTT **triplets are not part of MARBLE**, which uses only the top-50 tags.
The v2 code has no LICENSE file, so there is no explicit permission to reuse it;
none is reused here. Full argument in
[`ground-truth-study.md`](ground-truth-study.md).

---

### `Li2023` — MERT `[to read]`
<https://openreview.net/forum?id=w3YZ9MSlBu> ·
<https://arxiv.org/abs/2306.00107> ·
<https://huggingface.co/m-a-p/MERT-v1-95M>

Yizhi Li, Ruibin Yuan, Ge Zhang, Yinghao Ma and 16 others, "MERT: Acoustic
Music Understanding Model with Large-Scale Self-supervised Training",
International Conference on Learning Representations (ICLR) 2024, poster
(venue on OpenReview; the arXiv preprint is from 2023 and its comment reads
"accepted by ICLR 2024"). The key keeps the preprint's year, under which the
report already cites it.

*What it gives.* A self-supervised music representation model, and the strongest
published probing figures among the models considered here. MERT-v1-95M is a
12-layer HuBERT-style transformer (768-dimensional, 95M parameters), trained on
5 s crops of 24 kHz music audio with masked-language-model pre-training; a
forward pass exposes 13 hidden states (the convolutional feature extractor's
output plus the 12 transformer layers).

*Where it is used.* `musicsim/extractors/mert.py`: 13 layers are pooled and
cached per item, and the titular layer is the one with the highest Recall@10
on FMA validation (`select_titular_layer`), never test. Experiment `e04` reuses
that layer on MagnaTagATune without choosing it again (report sections 5.4 and
6.6). The same layer is the frozen input of the `siamese_emb` and
`human_siamese` heads (`musicsim/extractors/vector_siamese.py`,
`musicsim/extractors/human_siamese.py`, `configs/extractors/siamese_emb.yaml`,
`configs/extractors/human_siamese.yaml`). Report chapter 2, section 4.8 and
chapter 9.

*Licence `[verified]` against the model card.* CC-BY-NC-4.0 — non-commercial
research use, which this thesis is. The weights are downloaded from Hugging
Face at run time into the user's own cache, never committed to this
repository (consistent with every other cache under `.gitignore`), and pinned
to revision `12af15fef9d0ac838c3f475bfbbf26d2060dd4f5` for reproducibility.

*Open item.* The paper itself (methodology, pre-training data, reported
probing figures) is still `[to read]` in full before the report leans on
anything beyond the architecture and licence facts above.

---

## Metric learning

### `Hadsell2006` — Dimensionality Reduction by Learning an Invariant Mapping `[to read]`
<https://doi.org/10.1109/CVPR.2006.100>

Raia Hadsell, Sumit Chopra and Yann LeCun, IEEE Computer Society Conference on
Computer Vision and Pattern Recognition (CVPR 2006), vol. 2, pp. 1735–1742.

*What it gives.* The contrastive loss: positive pairs are pulled together,
negative pairs are pushed apart only while closer than a margin.

*Where it is used.* `musicsim/training/losses.py` (`contrastive_loss`), trained
by `musicsim/extractors/metric_learning.py` (`siamese_mel`) and
`musicsim/extractors/vector_siamese.py` (`siamese_emb`, `siamese_desc`), with
`configs/extractors/siamese_mel.yaml`, `siamese_emb.yaml` and
`siamese_desc.yaml`. Report chapter 2 and section 4.7.

*To check when reading.* The code applies the loss to the cosine distance
`d = 1 - cos(u, v)`; whether the paper states it on another distance, and so
whether the cosine version is this project's adaptation, is still to be
confirmed (report section 4.7 cites the paper right after that formula).

### `Schroff2015` — FaceNet `[to read]`
<https://doi.org/10.1109/CVPR.2015.7298682> ·
<https://arxiv.org/abs/1503.03832>

Florian Schroff, Dmitry Kalenichenko and James Philbin, IEEE Conference on
Computer Vision and Pattern Recognition (CVPR 2015), pp. 815–823.

*What it gives.* The triplet loss with a margin, and semi-hard negative mining
inside the batch.

*Where it is used.* `musicsim/training/losses.py` (`triplet_semihard_loss`,
FaceNet's loss on the cosine distance with the margin halved), trained by
`musicsim/extractors/metric_learning.py` (`triplet_mel`,
`configs/extractors/triplet_mel.yaml`); `musicsim/training/constraints.py`
(`constraint_triplet_loss`, the same loss on MagnaTagATune's human constraints,
with no mining) for `musicsim/extractors/human_siamese.py`
(`configs/extractors/human_siamese.yaml`). Report chapter 2 and section 4.7.

*Caveat.* When no negative is farther than the positive, the code takes the
farthest negative, the convention of TensorFlow Addons' `triplet_semihard_loss`;
`losses.py` says the paper leaves that case open.

### `Hermans2017` — In Defense of the Triplet Loss for Person Re-Identification `[to read]`
<https://arxiv.org/abs/1703.07737>

Alexander Hermans, Lucas Beyer and Bastian Leibe, arXiv:1703.07737, 2017
(preprint; the arXiv page gives no journal reference).

*What it gives.* The P×K batch: *P* classes and *K* items of each, the layout
of the paper's batch-hard triplet setting.

*Where it is used.* `musicsim/training/data.py` (`PKSampler`), the batch layout
of `musicsim/extractors/cnn.py`, `musicsim/extractors/metric_learning.py` and
`musicsim/extractors/vector_siamese.py` (*P* and *K* in
`configs/extractors/cnn.yaml`, `siamese_mel.yaml`, `triplet_mel.yaml`,
`siamese_emb.yaml` and `siamese_desc.yaml`). Only the layout is taken: the
triplet extractor mines semi-hard negatives (`Schroff2015`), not batch-hard
ones. Report section 4.7 describes the batches ("8 genres by 8 tracks") but
does not cite the paper.

---

## Network training

### `Ioffe2015` — Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift `[to read]`
<https://proceedings.mlr.press/v37/ioffe15.html>

Sergey Ioffe and Christian Szegedy, Proceedings of the 32nd International
Conference on Machine Learning (ICML 2015), PMLR 37, pp. 448–456.

*What it gives.* Batch normalisation: each unit is standardised with the batch
mean and variance, then scaled and shifted by a learned γ and β.

*Where it is used.* `musicsim/training/models.py`: every hidden layer of
`MlpHead` (`BatchNorm1d`) and every block of `CnnBackbone` (`BatchNorm2d`), so
the `Linear` or `Conv2d` before it carries no bias. The networks are built by
`musicsim/extractors/cnn.py`, `musicsim/extractors/metric_learning.py`,
`musicsim/extractors/vector_siamese.py` and
`musicsim/extractors/human_siamese.py`. Not cited in the report.

### `Kingma2015` — Adam: A Method for Stochastic Optimization `[to read]`
<https://arxiv.org/abs/1412.6980>

Diederik P. Kingma and Jimmy Ba, 3rd International Conference on Learning
Representations (ICLR 2015), San Diego. Authors, title and venue checked
against the arXiv record, whose comment reads «Published as a conference paper
at the 3rd International Conference for Learning Representations, San Diego,
2015»; it gives no pages or DOI. Not yet read.

*What it gives.* Adam, the first-order stochastic optimiser that scales the step
of each parameter by running estimates of the first and second moments of its
gradient.

*Where it is used.* `musicsim/training/train.py`: `train` builds
`torch.optim.Adam` with the caller's learning rate and weight decay, and every
learned model is trained through it: the CNNs of `musicsim/extractors/cnn.py`
and `musicsim/extractors/metric_learning.py`, the heads of
`musicsim/extractors/vector_siamese.py` (`siamese_emb`, `siamese_desc`) and
`musicsim/extractors/human_siamese.py`, the latter through the cross-validation
of `musicsim/training/constraints.py`. Report section 4.7.1 names Adam
(`04_methods.tex`, the grids of `siamese_emb` and of the human-trained heads)
without citing it. The weight decay is not part of the article: it is the L2
term that `torch.optim.Adam` adds to the gradient (not the decoupled variant of
`torch.optim.AdamW`), and its values (`1e-4`, the grid `{1e-4, 1e-2}`) are this
project's choice (`musicsim/training/train.py`, module docstring).

### `Srivastava2014` — Dropout: A Simple Way to Prevent Neural Networks from Overfitting `[to read]`
<https://jmlr.org/papers/v15/srivastava14a.html>

Nitish Srivastava, Geoffrey Hinton, Alex Krizhevsky, Ilya Sutskever and Ruslan
Salakhutdinov, Journal of Machine Learning Research 15(56), pp. 1929–1958,
2014. Checked against the citation metadata of the JMLR page. Not yet read.

*What it gives.* Dropout: during training each unit's output is set to zero at
random with probability `p`, and the whole network is used at evaluation, which
regularises it.

*Where it is used.* `musicsim/training/models.py`: `MlpHead` puts
`Dropout(DROPOUT)` (0.2) after every hidden layer, not after the output layer;
`CnnBackbone` has none. The probability is the `dropout` key of
`configs/extractors/siamese_emb.yaml`, `siamese_desc.yaml` and
`human_siamese.yaml` (0.2 in all three), read by
`musicsim/extractors/vector_siamese.py`, `musicsim/extractors/human_siamese.py`
and `musicsim/training/constraints.py`; the linear variant of the human-trained
head has no hidden layer and so no dropout. Report section 4.7.1
(`04_methods.tex`, the shared head) names it without citing it. To check when
reading: PyTorch's `nn.Dropout` cites the earlier preprint of Hinton et al.
(2012, «Improving neural networks by preventing co-adaptation of feature
detectors», not recorded here) and scales the kept outputs by `1/(1-p)` during
training, so nothing is rescaled at evaluation; check where the article puts
that scaling.

### `Choi2016` — Automatic Tagging Using Deep Convolutional Neural Networks `[to read]`
<https://doi.org/10.5281/zenodo.1416254>

Keunwoo Choi, György Fazekas and Mark Sandler, Proceedings of the 17th
International Society for Music Information Retrieval Conference (ISMIR), New
York, pp. 805–811, 2016. Checked against the Zenodo record of the ISMIR
proceedings and the PDF of the ISMIR archive (first page 805, seven pages).
Licence of the article: CC BY 4.0. Not yet read.

*What it gives.* A precedent for the layer pattern of the CNN on log-mel
spectrograms: fully convolutional networks of 2D convolutional and subsampling
layers only, evaluated for music tagging on MagnaTagATune and the Million Song
Dataset, with the mel-spectrogram as an effective input. A spot check of its
architecture paragraph (not a reading) shows homogeneous 3x3 kernels, batch
normalisation after every convolution and before the ReLU, and max-pooling
between layers.

*Where it is used.* `musicsim/training/models.py` (`CnnBackbone`), trained by
`musicsim/extractors/cnn.py` (`cnn`) and
`musicsim/extractors/metric_learning.py` (`siamese_mel`, `triplet_mel`);
`configs/extractors/cnn.yaml`, `siamese_mel.yaml` and `triplet_mel.yaml`.
Report section 4.8 (`04_methods.tex`, where the CNN is still a `\todo`). Only
the general pattern is taken: the widths (32, 64, 128, 256, 256), the five
blocks, the global average over the frequency-time grid and the
`Linear(256 -> 128)` are this project's choice, as the docstring of
`models.py` says; the article's own layer counts, widths and pooling sizes are
to be compared when reading.

---

## Classical techniques and similarity measures

### `Tzanetakis2002` — Musical Genre Classification of Audio Signals `[to read]`
<https://doi.org/10.1109/TSA.2002.800560>

G. Tzanetakis and P. Cook, IEEE Transactions on Speech and Audio Processing
10(5), pp. 293–302, 2002. Checked against the Crossref record, which gives the
authors' initials only. Not yet read.

*What it gives.* According to its abstract (OpenAlex record), three feature
sets for timbral texture, rhythmic content and pitch content, evaluated on
genre classification of whole files and of frames. It is the classical
reference for summarising an audio clip as a fixed vector of hand-crafted
descriptors, the idea behind the `acoustic` extractor. Two descriptors of that
extractor have sources of their own, the ones librosa gives for its functions:
spectral contrast (`Jiang2002`) and tonnetz (`Harte2006`, later than this
article). Chroma has none recorded here (librosa's `chroma_stft` refers to
D. Ellis's 2007 chroma code). To check when reading: which of the extractor's
descriptors (chroma, contrast, centroid, bandwidth, rolloff, zero-crossing
rate, RMS, tempo) the article defines, and whether it summarises frames by mean
and standard deviation, as the extractor does.

*Where it is used.* `musicsim/extractors/acoustic.py` (configured in
`configs/extractors/acoustic.yaml`; an untrained reference in experiment `e08`;
the input of `siamese_desc`, `configs/extractors/siamese_desc.yaml`). Report
section 2.1 (`\todo{cite: Tzanetakis2002}` in `02_related_work.tex`) and
section 4.5 (inside a `\todo`). Both list chroma and spectral contrast among
the descriptors of Tzanetakis and Cook; if the article does not define them,
those sentences should cite `Jiang2002` for spectral contrast and leave chroma
to its own source.

---

### `Jiang2002` — Music Type Classification by Spectral Contrast Feature `[to read]`
<https://doi.org/10.1109/ICME.2002.1035731>

Dan-Ning Jiang, Lie Lu, Hong-Jiang Zhang, Jian-Hua Tao and Lian-Hong Cai,
Proceedings of the IEEE International Conference on Multimedia and Expo
(ICME 2002, Lausanne), pp. 113–116. Authors, title, pages and conference checked
against the Crossref record, which gives neither a publication year nor a
volume; OpenAlex dates the record 2003. The year 2002 is the conference's; the
volume (1) appears only in librosa's reference and is left out of the .bib.
Not yet read.

*What it gives.* Spectral contrast, as librosa's `spectral_contrast` describes
it: each frame of the spectrogram is divided into sub-bands, and in each the
mean energy of the top quantile (peak) is compared with that of the bottom
quantile (valley); high contrast means clear, narrow-band sound and low contrast
broad-band noise.

*Where it is used.* `musicsim/extractors/acoustic.py`:
`librosa.feature.spectral_contrast` on the magnitude STFT with
`N_CONTRAST_BANDS` (6) bands, pooled as mean and standard deviation; hence also
`configs/extractors/acoustic.yaml`, `e08` and `siamese_desc`. Report sections
2.1 and 4.5 name spectral contrast, under `Tzanetakis2002`, without this
citation.

---

### `Harte2006` — Detecting Harmonic Change in Musical Audio `[to read]`
<https://doi.org/10.1145/1178723.1178727>

Christopher Harte, Mark Sandler and Martin Gasser, Proceedings of the 1st ACM
Workshop on Audio and Music Computing Multimedia (held with ACM Multimedia
2006), pp. 21–26, 2006. Checked against the Crossref record. Not yet read.

*What it gives.* The tonal centroid (tonnetz), as librosa's `tonnetz` describes
it: the chroma vector projected onto a 6-dimensional basis that represents the
perfect fifth, the minor third and the major third, each as two-dimensional
coordinates. The article uses it to detect harmonic change.

*Where it is used.* `musicsim/extractors/acoustic.py`:
`librosa.feature.tonnetz` on the harmonic component of the clip
(`librosa.effects.harmonic`, this project's choice, as the module docstring
says), pooled as mean and standard deviation; hence also
`configs/extractors/acoustic.yaml`, `e08` and `siamese_desc`. The report does
not mention tonnetz: the descriptor lists of sections 2.1 and 4.5 leave it out.

---

### `Mandel2005` — Song-Level Features and Support Vector Machines for Music Classification `[to read]`
<https://doi.org/10.5281/zenodo.1415024>

Michael I. Mandel and Daniel P. W. Ellis, Proceedings of the 6th
International Conference on Music Information Retrieval (ISMIR 2005), London,
11–15 September 2005, pp. 594–599. Venue, place and date checked against the
Zenodo record of the ISMIR proceedings (which gives the second author as "Dan
Ellis"; the `.bib` entry follows the PDF and OpenAlex, "Daniel P. W. Ellis",
as `Ellis2002` and `Logan2003` do); the pages are the ones printed on the
paper's PDF in that record (neither Zenodo nor OpenAlex gives them). Not yet
read.

*What it gives.* The single-Gaussian-per-song model over MFCC frames (mean
plus full covariance), the basis of `gauss_mfcc`, and its comparison via
symmetric KL divergence. To check when reading: the paper credits the
single full-covariance Gaussian with symmetric KL to Moreno et al. (2004)
and also compares songs by the Mahalanobis distance between "MFCC
statistics" vectors (seen in a word search of the PDF, not a reading), so
decide whether `Mandel2005` is the right attribution for both, and whether
the KL it uses is the closed form between Gaussians that `gauss_mfcc` needs.

*Where it is used.* `musicsim/extractors/gauss_mfcc.py` (planned) and
`musicsim/similarity.py` (planned), neither of which exists yet. Report
section 2.1 (`\todo{cite: Mandel2005}` in `02_related_work.tex`); sections
4.5 (classical techniques), 4.10 (similarity measures) and 5.8 (similarity
measures and classical classifiers) describe `gauss_mfcc` and the symmetric
KL divergence inside `\todo`s, without a citation.

---

### `LedoitWolf2004` — A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices `[to read]`
<https://doi.org/10.1016/S0047-259X(03)00096-4>

Olivier Ledoit and Michael Wolf, Journal of Multivariate Analysis 88(2),
pp. 365–411, February 2004. Checked against the Crossref record. Not yet
read.

*What it gives.* The shrinkage estimator used to regularise the covariance
matrix for the Mahalanobis similarity measure on `mfcc` and `acoustic`. To
check when reading: that the shrinkage target is the scaled identity and the
intensity is estimated from the data in closed form, which is what
`sklearn.covariance.LedoitWolf` (`Pedregosa2011`) computes, if the measure is
implemented with it.

*Where it is used.* `musicsim/similarity.py` (planned; it does not exist yet).
Report sections 2.2, 4.10 (similarity measures) and 5.8 (similarity measures
and classical classifiers) name "Ledoit-Wolf" inside `\todo`s, without a
citation.

---

## Fuzzy modelling

All entries in this section are `[to read]`: they must be read in full and
verified before the report cites them (V.11).

### `Zadeh1965` — Fuzzy Sets `[to read]`
<https://doi.org/10.1016/S0019-9958(65)90241-X>

L. A. Zadeh, Information and Control 8(3), pp. 338–353, June 1965. Checked
against the Crossref and OpenAlex records (Crossref gives the initials only;
OpenAlex gives the full name, Lotfi Asker Zadeh). Neither record has an
abstract. Not yet read.

*What it gives.* The foundational definition of graded set membership that
the whole fuzzy block (F1–F4) builds on. To check when reading: that it
defines the union and intersection of two fuzzy sets as the pointwise maximum
and minimum, and the complement as `1 - a`, which are the `maximum` t-conorm,
the `minimum` t-norm and the standard complement of
`musicsim/fuzzy/operators.py`. The other operators of that module (the product
and Łukasiewicz t-norms, the probabilistic sum and Łukasiewicz t-conorms) are
not attributed to this article: their source is `Klement2000`. Neither is the
alpha-cut, until the reading confirms it; it has no source recorded here yet.

*Where it is used.* `musicsim/fuzzy/operators.py` (tested in
`tests/test_fuzzy_operators.py`), the only module of the fuzzy block in the
repository so far, and through it every planned component: F1 (fuzzy
similarity graph), F3a (fuzzy kNN), F3b (fuzzy c-means) and F4
(model-versus-human ambiguity), evaluated in experiment `e11` (planned).
Report section 2.6 (`\todo{cite: Zadeh1965}` in `02_related_work.tex`).
Section 4.11 (fuzzy block) describes the t-conorms and alpha-cuts of F1 inside
a `\todo`, without a citation.

---

### `Klement2000` — Triangular Norms `[to read]`
<https://doi.org/10.1007/978-94-015-9540-7>

Erich Peter Klement, Radko Mesiar and Endre Pap, *Triangular Norms*, Trends
in Logic 8, Kluwer Academic Publishers, Dordrecht, 2000. Authors, title and
year checked against the Crossref record (which gives the digital edition's
publisher, Springer Netherlands); the series volume against the book's
Springer page; the original publisher and place against the Open Library
record of the print edition (ISBN 0-7923-6416-3). Not yet read; closed
access.

*What it gives.* The reference monograph on t-norms and t-conorms, for the
operators of `musicsim/fuzzy/operators.py` that `Zadeh1965` does not give:
the product and Łukasiewicz t-norms, the probabilistic sum and Łukasiewicz
t-conorms, and their duality under the standard complement `1 - a`, on which
the module's choice of exactly three dual pairs and its ordering
`maximum <= probabilistic_sum <= lukasiewicz` rest. To check when reading:
where it defines the four basic t-norms and their dual t-conorms, and that
the ordering holds as the module states it. It is not the source of the
alpha-cut, which stays unattributed until the reading of `Zadeh1965`
settles it.

*Where it is used.* `musicsim/fuzzy/operators.py` (tested in
`tests/test_fuzzy_operators.py`), and through it the symmetrisation of F1 in
`musicsim/fuzzy/graph.py` (planned). Report section 4.11 lists the three
t-conorms inside a `\todo`, without a citation.

---

### `Rosenfeld1975` — Fuzzy Graphs `[to read]`
<https://doi.org/10.1016/B978-0-12-775260-0.50008-6>

Azriel Rosenfeld, "Fuzzy Graphs", in L. A. Zadeh et al. (eds.), *Fuzzy Sets
and Their Applications to Cognitive and Decision Processes*, Academic Press,
New York, 1975, pp. 77–95. Chapter, pages and book title checked against the
Crossref record of the chapter (whose title field has the article's
acknowledgement footnote attached to it); publisher, place and editor against
the Open Library record of the book (ISBN 0-12-775260-9), which names only the
first editor ("edited by Lotfi A. Zadeh ... [et al.]"), so the `.bib` entry
lists him and "others". The book collects the papers of the U.S.–Japan
Seminar on Fuzzy Sets and Their Applications (Berkeley, 1974), per the same
record. Neither record has an abstract. Not yet read; closed access.

*What it gives.* Fuzzy graphs, i.e. graphs with graded edge membership instead
of a crisp 0/1 edge, the formal object F1 constructs. To check when reading:
whether the definition also grades the vertices (F1 gives every track full
membership) and what condition it puts on the edge degrees.

*Where it is used.* `musicsim/fuzzy/graph.py` (planned; F1, fuzzy similarity
graph, report section 4.11), which symmetrises and cuts the graph with the
t-conorms and alpha-cuts of `musicsim/fuzzy/operators.py`; evaluated in
experiment `e11` (planned; report sections 5.9 and 6.5). Report section 2.6
(`\todo{cite: Rosenfeld1975}` in `02_related_work.tex`).

---

### `McInnes2018` — UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction `[to read]`
<https://arxiv.org/abs/1802.03426>

Leland McInnes, John Healy and James Melville, arXiv:1802.03426, 2018
(v1 9 February 2018, v3 18 September 2020). Checked against the arXiv
listing and the OpenAlex record, which give no journal reference and no
published version; the arXiv licence is the default non-exclusive one. The
full title has "for Dimension Reduction", which the old heading left out; the
key does not change. Not yet read.

*What it gives.* Fuzzy simplicial sets as a related construction for local,
calibrated membership from a distance, cited as related work for the F1
membership function ($\rho_i$, $\sigma_i$ calibration). To check when
reading: the F1 membership of report section 4.11,
$\mu_{ij} = \exp(-(d_{ij} - \rho_i)/\sigma_i)$ with $\rho_i$ the distance to
the nearest neighbour and $\sigma_i$ set so that $\sum \mu = \log_2 k$,
looks like UMAP's own local construction, and UMAP symmetrises it with the
fuzzy union $a + b - ab$, the probabilistic sum of
`musicsim/fuzzy/operators.py`. If the reading confirms both, F1 takes them
from this paper and the report should say so, instead of calling it only a
related construction.

*Where it is used.* Report section 2.6 (`\todo{cite: McInnes2018}` in
`02_related_work.tex`), as related work. Through the F1 membership above it
may also be the source of `musicsim/fuzzy/graph.py` (planned; report section
4.11), which does not exist yet.

---

### `Mamdani1975` — An Experiment in Linguistic Synthesis with a Fuzzy Logic Controller `[to read]`

*What it gives.* Mamdani-style fuzzy inference (min/max composition,
centroid defuzzification), one of the two inference schemes F2 may use.

*Where it is used.* `musicsim/fuzzy/inference.py` (planned; F2, optional
extension after stage S4: the supervisor did not endorse the rule-based
route), report sections 2.6 and 4.11.

*Status.* Pending supervisor confirmation (F2). Its metadata are unchecked
and it has no `.bib` entry; both wait for the supervisor to confirm F2 (Open
item 5).

---

### `Takagi1985` — Fuzzy Identification of Systems and Its Applications to Modeling and Control `[to read]`

*What it gives.* Takagi-Sugeno (zero-order) fuzzy inference, the second
inference scheme F2 may use.

*Where it is used.* `musicsim/fuzzy/inference.py` (planned; F2, optional
extension after stage S4), report sections 2.6 and 4.11.

*Status.* Pending supervisor confirmation (F2). Its metadata are unchecked
and it has no `.bib` entry; both wait for the supervisor to confirm F2 (Open
item 5).

---

### `Keller1985` — A Fuzzy K-Nearest Neighbor Algorithm `[to read]`
<https://doi.org/10.1109/TSMC.1985.6313426>

James M. Keller, Michael R. Gray and James A. Givens, IEEE Transactions on
Systems, Man, and Cybernetics SMC-15(4), pp. 580–585, July 1985. Checked
against the Crossref and OpenAlex records. Not yet read; closed access.

*What it gives.* According to its abstract (OpenAlex record), a fuzzy version
of the K-nearest-neighbour rule, so that the labelled neighbours are not all
given equal weight whatever their typicalness, with three methods of assigning
fuzzy memberships to the labelled samples. It is the basis of F3a: graded
genre membership from the neighbours in the similarity graph. To check when
reading: which of the three labelling methods F3a should take, and how the
neighbours' memberships are weighted by distance.

*Where it is used.* `musicsim/fuzzy/knn.py` (planned; F3a, the fuzzy kNN half
of F3, named "Keller et al. 1985" inside the `\todo` of report section 4.11),
compared with the crisp kNN and the classical classifiers in experiment `e11`
(planned; report section 5.9). Report section 2.6 (`\todo{cite: Keller1985}`
in `02_related_work.tex`).

---

### `Bezdek1981` — Pattern Recognition with Fuzzy Objective Function Algorithms `[to read]`
<https://doi.org/10.1007/978-1-4757-0450-1>

James C. Bezdek, *Pattern Recognition with Fuzzy Objective Function
Algorithms*, Plenum Press, New York, 1981. Checked against the Crossref record
of the DOI (which gives the current publisher of the digital edition,
Springer US) and the Open Library record of the first printing (Plenum Press,
New York, 1981, ISBN 0-306-40671-3). Neither record has an abstract. Not yet
read; closed access.

*What it gives.* Fuzzy c-means clustering, the basis of F3b: overlapping
genre communities over the embeddings. To check when reading: the chapter
and section that define the objective and the membership update the planned
module follows, so the report can cite them and not the whole book.

*Where it is used.* `musicsim/fuzzy/cmeans.py` (planned; F3b, the fuzzy
c-means half of F3, named "Bezdek 1981" inside the `\todo` of report section
4.11), evaluated in experiment `e11` (planned; report sections 5.9 and 6.5).
Report section 2.6 (`\todo{cite: Bezdek1981}` in `02_related_work.tex`).

---

### `Hullermeier2012` — Comparing Fuzzy Partitions: A Generalization of the Rand Index and Related Measures `[to read]`
<https://doi.org/10.1109/TFUZZ.2011.2179303>

Eyke Hüllermeier, Maria Rifqi, Sascha Henzgen and Robin Senge, IEEE
Transactions on Fuzzy Systems 20(3), pp. 546–556, June 2012. Checked against
the Crossref and OpenAlex records and the HAL record (hal-00734389, with the
author's proof in open access), which gives the umlaut that Crossref drops.
OpenAlex dates it 2011, the year it appeared online. The title this entry
carried before ("The Rand Index and Beyond") was written from memory and was
wrong. Not yet read.

*What it gives.* According to its abstract (HAL record), a fuzzy extension of
the measures that compare two clusterings by counting concordant and
discordant pairs of points, the Rand index and the Jaccard measure among them,
with metric properties that earlier extensions lack. In this project, the
fuzzy Rand index that scores F3 (fuzzy kNN and fuzzy c-means) against
multi-label ground truth (FMA sub-genres, MTT tags), as the fuzzy counterpart
of the ARI of the Louvain communities (`Hubert1985`).

*Where it is used.* `musicsim/evaluation/fuzzy_metrics.py` (planned; scoring
of F3), experiment `e11` (planned). Report section 2.6
(`\todo{cite: Hullermeier2012}` in `02_related_work.tex`, as the "fuzzy Rand
index"), and sections 5.9 and 6.5 (as "fuzzy ARI", inside `\todo`).

*Warnings.* The article generalises the Rand index, not the *adjusted* Rand
index: a word search of the HAL proof (a spot check, not a reading) finds
"adjusted" only in the title of its reference [9], R. Brouwer, "Extending the
Rand, adjusted Rand and Jaccard indices to fuzzy partitions", Journal of
Intelligent Information Systems 32, pp. 213–235, 2009 (secondary citation,
unchecked). If sections 5.9 and 6.5 keep "fuzzy ARI", they need a source for
the adjustment for chance, possibly that one; otherwise they should say
"fuzzy Rand index", as section 2.6 does. Also to check when reading: whether
the measure assumes fuzzy partitions (memberships of each item summing to
one), which raw multi-label tags are not.

---

## Representation comparison

### `Kornblith2019` — Similarity of Neural Network Representations Revisited `[to read]`
<https://proceedings.mlr.press/v97/kornblith19a.html>

Simon Kornblith, Mohammad Norouzi, Honglak Lee and Geoffrey Hinton, Proceedings
of the 36th International Conference on Machine Learning (ICML), PMLR 97,
pp. 3519–3529, 2019. Checked against the citation metadata of the PMLR page.
Not yet read.

*What it gives.* Centred kernel alignment (CKA) as a measure of similarity
between two representations of the same items; its linear form is used here to
relate the distance between representations to the distance between the
graphs they induce (SQ3, the noise-floor and dose-response analysis). The
article also defines CKA with an RBF kernel; the repository does not implement
it (no `rbf` anywhere in `musicsim/`), so nothing here relies on it.

*Where it is used.* `musicsim/evaluation/representation.py` (`linear_cka`, in
the feature-space form `||Y^T X||_F^2 / (||X^T X||_F ||Y^T Y||_F)` with centred
columns; no experiment calls it yet), report sections 2 (a `\todo{cite}` in
`02_related_work.tex`) and 6 (representation gap and graph gap). Planned: the
noise-floor and dose-response analysis of experiment `e09` (planned), in
`musicsim/evaluation/link.py` (planned, stage S4). To check when reading: that
the feature-space form is the article's linear CKA.

*Open item.* In `report/bibliography.bib` since the entry was completed, so
that the two files stay in step; it is not cited, and so not printed, until it
is promoted to `[verified]`.

### `Roy2007` — The Effective Rank: A Measure of Effective Dimensionality `[to read]`
<https://doi.org/10.5281/zenodo.40328>

Olivier Roy and Martin Vetterli, 15th European Signal Processing Conference
(EUSIPCO), Poznań, Poland, pp. 606–610, 2007. Authors, title, venue and year
checked against the Zenodo record of the EUSIPCO proceedings (licence of the
article: CC BY 4.0); the pages come from OpenAlex. Not yet read.

*What it gives.* The effective rank of a matrix: the exponential of the Shannon
entropy of its singular values normalised to sum to one. It is `d` for the
`d x d` identity and `1` for a rank-one matrix.

*Where it is used.* `musicsim/evaluation/representation.py` (`effective_rank`,
on the matrix as given, not centred: the module docstring calls it the original
definition and explains the choice), called by `collapse_diagnostics` in
`musicsim/extractors/vector_siamese.py` as one of the two collapse checks on
the validation embedding (a warning at an effective rank of 10 or less). That check
runs for `siamese_emb` and `siamese_desc` and, through
`musicsim/extractors/cnn.py`, for `cnn`, `siamese_mel` and `triplet_mel`; not
for `human_siamese`. The report does not describe the collapse checks yet. To
check when reading: that the article's definition is on the uncentred matrix.

*Open item.* In `report/bibliography.bib` since the entry was completed, so
that the two files stay in step; it is not cited, and so not printed, until it
is promoted to `[verified]`.

### `Ethayarajh2019` — How Contextual are Contextualized Word Representations? Comparing the Geometry of BERT, ELMo, and GPT-2 Embeddings `[to read]`
<https://doi.org/10.18653/v1/D19-1006>

Kawin Ethayarajh, Proceedings of the 2019 Conference on Empirical Methods in
Natural Language Processing and the 9th International Joint Conference on
Natural Language Processing (EMNLP-IJCNLP), Hong Kong, China, pp. 55–65,
Association for Computational Linguistics, 2019. Checked against the BibTeX of
the ACL Anthology and the Crossref record. Not yet read.

*What it gives.* Anisotropy measured as the expected cosine similarity between
the representations of two random items: near `1` when every vector points the
same way.

*Where it is used.* `musicsim/evaluation/representation.py` (`mean_cosine`,
averaged over the ordered pairs of distinct items), the other collapse check in
`collapse_diagnostics` (a warning at a mean cosine of 0.9 or more), with the
same extractors as `Roy2007`. The article measures the anisotropy of
contextual word representations; here it is applied to music embeddings, with
no further claim taken from it. The report does not describe the collapse
checks yet.

*Open item.* In `report/bibliography.bib` since the entry was completed, so
that the two files stay in step; it is not cited, and so not printed, until it
is promoted to `[verified]`.

---

## Graph structure

### `Radovanovic2010` — Hubs in Space: Popular Nearest Neighbors in High-Dimensional Data `[to read]`
<https://www.jmlr.org/papers/v11/radovanovic10a.html>

Miloš Radovanović, Alexandros Nanopoulos and Mirjana Ivanović. *Journal of
Machine Learning Research* 11(86), 2010, pp. 2487–2531 (authors, volume, issue
and pages checked against the JMLR page; the paper itself is not yet read).

*What it gives.* The definition of hubness: the k-occurrence `N_k` of a point
becomes right-skewed in high dimension, so a few *hubs* appear in many
neighbour lists and many *antihubs* in none. Its skewness is the standard
summary.

*Where it is used.* `musicsim/evaluation/hubness.py` (`k_occurrence`,
`hubness_summary`), called by `musicsim/evaluation/graph_evaluator.py` for the
`structure.csv` and `hubness.csv` of experiment `e03`, and by
`musicsim/graphs/compare.py` (rank agreement of the k-occurrences of two
graphs). Report section 5.7 describes the metric and leaves the citation as a
`\todo` until the paper is read; section 2.5 is still a `\todo`.

*Open item.* In `report/bibliography.bib` since the entry was completed, so
that the two files stay in step; it is not cited, and so not printed, until it
is promoted to `[verified]`.

### `Aucouturier2004` — Improving Timbre Similarity: How High's the Sky? `[to read]`
<https://hal.science/hal-05865697>

Jean-Julien Aucouturier and François Pachet. *Journal of Negative Results in
Speech and Audio Sciences* 1(1), 2004 (authors, title, journal, volume, issue
and year checked against the HAL record; no DOI and no pages found). No copy
of the paper could be opened (HAL and CiteSeerX answered with an anti-bot
page, and the Sony CSL address no longer serves the PDF), so nothing below
goes beyond the abstract.

*What it gives.* According to the abstract: extensive tests over the
parameters and algorithmic variants of a timbre similarity measure, which
improve on existing algorithms by about 15 % R-precision, show that many
variants bring no substantial gain, and suggest a "glass ceiling" at about
65 % R-precision for variations on the same design.

*Where it is used.* Nowhere yet: not in the code and not cited in the report.
Candidate for the hubness part of report section 2.5 (a `\todo`), beside
`Radovanovic2010`.

*Warnings.* It is in this section as an early report of hub songs in music
similarity. The abstract does not mention hubs, so whether the paper discusses
them has to be checked when reading, before the report says so.

### `Schnitzer2012` — Local and Global Scaling Reduce Hubs in Space `[to read]`
<https://www.jmlr.org/papers/v13/schnitzer12a.html>

Dominik Schnitzer, Arthur Flexer, Markus Schedl and Gerhard Widmer. *Journal of
Machine Learning Research* 13(92), 2012, pp. 2871–2902 (authors, volume, issue
and pages checked against the JMLR page; the paper itself is not yet read).

*What it gives.* Mutual proximity, the rescaling of a distance by how each of
the two items ranks the other among its distances to the whole gallery, proposed
to reduce hubness. It is the method behind the `mutual_proximity` graph variant.

*Where it is used.* `musicsim/graphs/variants.py` (builder
`mutual_proximity`, empirical version, cubic in the number of items) and
`musicsim/evaluation/variants.py`, which runs it as the `mutual_proximity10`
graph of experiment `e06` (`configs/experiments/e06_graph_variants.yaml`)
against plain kNN graphs. Report section 4.9.4 gives the formula and leaves the
citation as a `\todo` until the paper is read.

*Open item.* In `report/bibliography.bib` since the entry was completed, so
that the two files stay in step; it is not cited, and so not printed, until it
is promoted to `[verified]`. What the repository's implementation does with the
method (the empirical count instead of a distribution model, and its cubic
cost) has to be checked against the paper before the report describes it as
Schnitzer et al.'s method.

### `Flexer2018` — Mutual proximity graphs for improved reachability in music recommendation `[to read]`
<https://doi.org/10.1080/09298215.2017.1354891>

Arthur Flexer and Jeff Stevens. *Journal of New Music Research* 47(1), 2018,
pp. 17–28, published online on 3 August 2017 (authors, volume, issue, pages
and DOI checked against the Crossref record; the paper itself is not yet
read).

*What it gives.* According to the abstract: the effect of hubness on a music
recommender built on a kNN graph, where hubs are recommended over and over and
antihubs never, so much of the catalogue is hard to reach; and mutual proximity
graphs as an alternative to kNN and mutual kNN graphs, with better connectivity
and reachability and less hubness. It carries `Schnitzer2012` over to music
similarity graphs.

*Where it is used.* Not in the code directly: it is the closest precedent for
experiment `e06` (`configs/experiments/e06_graph_variants.yaml`), which sets
kNN graphs against mutual kNN, an epsilon graph and mutual proximity
(`musicsim/graphs/variants.py`, `musicsim/evaluation/variants.py`). Not cited
in the report; candidate for section 2.5 (a `\todo` that already names mutual
kNN and mutual proximity as a remedy) and section 4.9.4.

*Warnings.* Chosen among the music hubness papers of Flexer and colleagues
because it compares the same graph builders as `e06`. Two others were located
through OpenAlex and not added: "Combining Features Reduces Hubness in Audio
Similarity" (Flexer, Schnitzer, Gasser and Pohle, ISMIR 2010) and "A MIREX
Meta-Analysis of Hubness in Audio Music Similarity" (Flexer, Schnitzer and
Schlüter, ISMIR 2012). The abstract of the second reports that different
algorithms produce very different degrees of hubness, which is what `e03`
measures across representations: it is the one to add if the report needs that
point.

### `Blondel2008` — Fast unfolding of communities in large networks `[to read]`
<https://doi.org/10.1088/1742-5468/2008/10/P10008>

Vincent D. Blondel, Jean-Loup Guillaume, Renaud Lambiotte and Etienne
Lefebvre. *Journal of Statistical Mechanics: Theory and Experiment* 2008(10),
article P10008 (authors, volume, issue, article number and DOI checked against
the Crossref record; the paper itself is not yet read).

*What it gives.* The Louvain method: greedy, multi-level optimisation of
modularity, used here to partition the (undirected, binary) kNN graph into
communities that are then compared with the genre labels.

*Where it is used.* `musicsim/evaluation/communities.py`, which calls the
networkx implementation (`louvain_communities`) with several seeds, and
`musicsim/evaluation/graph_evaluator.py`, for the NMI, modularity and
partition-stability metrics of experiment `e03` and its subsampling replicates.
Report section 5.7 describes the procedure and leaves the citation as a
`\todo` until the paper is read.

*Open item.* In `report/bibliography.bib` since the entry was completed, so
that the two files stay in step; it is not cited, and so not printed, until it
is promoted to `[verified]`.

---

## Statistics

### `Efron1993` — An Introduction to the Bootstrap `[to read]`
<https://doi.org/10.1201/9780429246593>

Bradley Efron and R. J. Tibshirani. Chapman & Hall, 1993, Monographs on
Statistics and Applied Probability 57. Title, publisher, year and series checked
against the Open Library record of ISBN 0-412-04231-2; authors and DOI against
the Crossref record, which belongs to the Chapman and Hall/CRC digital edition
and dates it 1994. Not yet read.

*What it gives.* The nonparametric bootstrap (resampling the observed units with
replacement to approximate the sampling distribution of a statistic) and the
percentile interval, which takes the `alpha/2` and `1 - alpha/2` quantiles of the
resampled statistic as the confidence interval.

*Where it is used.* `musicsim/evaluation/bootstrap.py`: `bootstrap_means`
(resampled macro-averages), `bootstrap_ci` and `percentile_interval` (the
percentile interval), and the paired versions `paired_bootstrap_ci` and
`paired_bootstrap_test` (the same resampled units for both representations, the
interval on the difference). Called by `musicsim/evaluation/retrieval.py` (the
per-query intervals of `e01_mfcc_baseline`, `e01_mert_baseline`,
`e02_pca_ablation`, `e08_model_comparison` and `e12_genre_vs_human_fma`),
`musicsim/evaluation/triplets.py` (`e04`, `e12_genre_vs_human_mtt`),
`musicsim/evaluation/deltas.py`, `musicsim/evaluation/variants.py` (`e06`) and
`musicsim/evaluation/robustness_evaluator.py` (`e07`). Report section 5.3
(still a `\todo`) and section 5.4. Two things in the code are not attributed to
the book: the two-sided p-value of `bootstrap_pvalue` (percentile inversion with
one added to each tail; to check when reading whether the book gives this test)
and the `percentile_interval` over the artist subsamples of
`musicsim/evaluation/graph_evaluator.py` (`e03`), which section 5.7 describes as
a subsample without replacement, not a bootstrap.

### `Field2007` — Bootstrapping Clustered Data `[to read]`
<https://doi.org/10.1111/j.1467-9868.2007.00593.x>

C. A. Field and A. H. Welsh. *Journal of the Royal Statistical Society: Series B
(Statistical Methodology)* 69(3), 2007, pp. 369–390 (authors, volume, issue,
pages and DOI checked against the Crossref record; the paper itself is not yet
read).

*What it gives.* According to its summary (Crossref), a comparison of bootstrap
schemes for clustered data in one-way arrays: whether a scheme estimates the
variance consistently depends on how the clustered data are modelled, and the
cluster bootstrap (resampling whole clusters) is consistent under both the
transformation and the random-effect models it considers.

*Where it is used.* `musicsim/evaluation/bootstrap.py` (`bootstrap_means` with
`groups`: whole clusters are resampled with replacement, with every row they
contain). The clusters are artists in `musicsim/evaluation/retrieval.py` (the
artist-clustered interval reported beside the per-query one),
`musicsim/evaluation/deltas.py` (the paired differences of
`e12_genre_vs_human_fma` and `e07`), `musicsim/evaluation/variants.py` (`e06`)
and `musicsim/evaluation/robustness_evaluator.py` (`e07`); they are triplets in
`musicsim/evaluation/triplets.py` (`e04`, `e12_genre_vs_human_mtt`). Report
section 5.3 (still a `\todo`) motivates the clustered variant, and section 5.4
applies it to the triplets. To check when reading: that the statistic the code
resamples (a mean over rows, with clusters of unequal size) is covered by the
paper's results, which the summary states for functions of the sample mean and
of the between and within sums of squares.

### `Holm1979` — A Simple Sequentially Rejective Multiple Test Procedure `[to read]`
<https://www.jstor.org/stable/4615733>

Sture Holm. *Scandinavian Journal of Statistics* 6(2), 1979, pp. 65–70. Author,
year, volume and pages checked against the OpenAlex record; the issue number and
the JSTOR identifier come from a secondary citation (the JSTOR page itself
refused the automated check). The paper has no DOI. Not yet read.

*What it gives.* The step-down correction: sort the `m` p-values, compare the
`i`-th smallest with `alpha / (m - i + 1)` and stop at the first one that is
not rejected. It controls the family-wise error rate at `alpha` and is never
less powerful than a flat Bonferroni correction.

*Where it is used.* `musicsim/evaluation/bootstrap.py` (`holm_correction`,
which also returns the adjusted p-values), called by
`musicsim/evaluation/deltas.py`, `musicsim/evaluation/retrieval.py` (the
`retrieval_deltas.csv` of `e12_genre_vs_human_fma`, written when an
experiment declares `comparisons`) and `musicsim/evaluation/triplets.py` (the
`triplets_deltas.csv` of `e04` and `e12_genre_vs_human_mtt`). Report
sections 5.1, 5.4, 5.5 and 6.1 name "Holm's correction"; section 5.4, where it
is defined, marks the citation as a `\todo` until the paper is read.

### `Hubert1985` — Comparing Partitions `[to read]`
<https://doi.org/10.1007/BF01908075>

Lawrence Hubert and Phipps Arabie. *Journal of Classification* 2(1), 1985,
pp. 193–218 (authors, volume, issue, pages and DOI checked against the Crossref
record; the paper itself is not yet read).

*What it gives.* The adjusted Rand index (ARI): the Rand index corrected for
chance, so that two independent random partitions score 0 in expectation and
identical partitions score 1.

*Where it is used.* Through scikit-learn's `adjusted_rand_score`:
`musicsim/evaluation/communities.py` (stability of the Louvain partitions,
mean ARI over pairs of seeds) and `musicsim/graphs/compare.py`
(`partition_ari`, agreement between the partitions of two graphs), both in
experiment `e03`. Report sections 4.9.3 and 5.7 use the index; section 4.9.3
marks the citation as a `\todo` until the paper is read.

### `Vinh2010` — Information Theoretic Measures for Clusterings Comparison: Variants, Properties, Normalization and Correction for Chance `[to read]`
<https://jmlr.org/papers/v11/vinh10a.html>

Nguyen Xuan Vinh, Julien Epps and James Bailey. *Journal of Machine Learning
Research* 11(95), 2010, pp. 2837–2854 (authors, volume, number and pages checked
against the JMLR page's metadata; the paper itself is not yet read).

*What it gives.* The variants of normalised mutual information (NMI) between two
clusterings, set side by side with their properties, and their versions
adjusted for chance.

*Where it is used.* Through scikit-learn's `normalized_mutual_info_score`:
`musicsim/evaluation/communities.py` (`partition_nmi`, NMI between each Louvain
partition and the genre labels, averaged over seeds), reported as
`nmi_louvain_genre` by `musicsim/evaluation/graph_evaluator.py` in experiment
`e03`. Report section 5.7 makes it a headline structure metric and states the
arithmetic-mean normalisation. Normalisation: the code passes no
`average_method`, so scikit-learn 1.9.0 (the pinned version) uses its default,
`'arithmetic'`, that is `I(U, V) / ((H(U) + H(V)) / 2)`. It matches the variant
the paper's Table 2 calls `NMI_sum`, `2 I(U, V) / (H(U) + H(V))`; the same paper
(p. 2841) notes that Strehl and Ghosh (2002), often cited for NMI, used the
geometric-mean variant `NMI_sqrt`, so that paper would not match the code.
Checked by looking up the table, not by reading the paper.

---

## Tools

Cited because V.11 requires third-party software to be credited and its licence
respected. The table covers every package pinned in `pyproject.toml`
(`dependencies` and the `dl` extra; the `dev` tools are not part of the
software). Licences were read from the metadata of the installed packages, at
the pinned versions, on 2026-12-21. None of these packages is redistributed
here: they are installed from PyPI by whoever runs the code.

| Key | Tool | Licence | Used for |
|---|---|---|---|
| `McFee2015` | librosa | ISC | decoding, resampling, log-mel spectrograms, MFCCs, acoustic descriptors |
| `Pedregosa2011` | scikit-learn | BSD-3-Clause | scaling, PCA, clustering metrics (NMI, ARI); probing classifiers (planned) |
| `Harris2020` | NumPy | BSD-3-Clause | every array operation, and the kNN search itself |
| `Paszke2019` | PyTorch | BSD-3-Clause | MERT inference, and training of the siamese, triplet and CNN models |
| `Wolf2020` | Hugging Face Transformers | Apache-2.0 | loading and running MERT (`musicsim/extractors/mert.py`) |
| — | pandas, SciPy, NetworkX | BSD-3-Clause | indices, statistics, graph metrics |
| — | matplotlib | Matplotlib licence (PSF-based) | figures |
| — | soundfile | BSD-3-Clause | writing degraded audio in the robustness experiment |
| — | joblib | BSD-3-Clause | parallel feature extraction and audio perturbation |
| — | tqdm | MPL-2.0 AND MIT | progress bars |
| — | PyYAML | MIT | experiment configuration files |
| — | soxr | LGPL-2.1-or-later | resampling inside librosa (not imported directly) |
| — | numba, llvmlite | BSD-2-Clause; BSD-2-Clause AND Apache-2.0 WITH LLVM-exception | JIT compilation inside librosa (not imported directly) |
| — | torchaudio | BSD-2-Clause | pinned with PyTorch; not imported directly |
| — | safetensors, huggingface-hub | Apache-2.0 | downloading and reading the MERT weights inside Transformers (not imported directly) |

Two licences in the list are copyleft: soxr's LGPL-2.1-or-later and, for part
of tqdm, the MPL-2.0 (file-level). Both attach conditions to distributing the
library or modified copies of it; this repository only declares the packages as
dependencies and neither ships nor modifies them, so those conditions are not
triggered here. Anyone who redistributes a bundled environment (a container
image, for instance) has to meet them for that copy.

---

## Regulations and templates

Not cited in the bibliography; listed here because the repository depends on
them.

| Source | URL | Used for |
|---|---|---|
| TFG regulations, Junta de Facultad 18/03/2024 | <https://informatica.ucm.es/file/normativa-tfg-actual?ver> | Every requirement in `report/README.md` section 3 |
| TFGTeXiS template | <https://informatica.ucm.es/file/plantilla_tfg_latex?ver> | `report/texis/`, LPPL |
| TFG page, 2026–2027 | <https://informatica.ucm.es/tfgs-2026-2027> | Calendar and submission procedure |

---

## Open items

Each item names its owner: Student 1, Student 2 or the supervisor, as in
report chapter 9.

1. **Owner: Student 1.** Six `[to read]` entries are already cited with
   `\cite` in the report, which the status rule above does not allow:
   `Hadsell2006`, `Schroff2015`, `Li2023`, `Cleveland2020`, `Ellis2002` and
   `Logan2003`. Read them first and promote each to `[verified]`, or drop the
   claim that rests on it. The other `[to read]` entries follow, in the order
   of Student 1's reading list (kept outside the repository). `Logan2003` has
   no page numbers: the PDF prints none and no record checked gives any, so its
   `.bib` entry has no `pages` field; add them only if a source with page
   numbers turns up (for instance a printed collection of the workshop papers).
2. **Owner: Student 1.** Fourteen `[to read]` entries are marked in the report
   with `\todo{cite: …}`: `Tzanetakis2002`, `Mandel2005`, `Kornblith2019`,
   `Zadeh1965`, `Rosenfeld1975`, `McInnes2018`, `Keller1985`, `Bezdek1981` and
   `Hullermeier2012` (chapter 2), `Schnitzer2012` and `Hubert1985` (chapter 4),
   `Holm1979`, `Radovanovic2010` and `Blondel2008` (chapter 5). Each has to be
   read and promoted before its `\todo` becomes a `\cite`; the change is then
   mechanical (`\todo{cite: X}` to `~\cite{X}`). `Mamdani1975` and `Takagi1985`
   also carry one (item 5).
3. **Owner: the supervisor.** Settle whether "academic use, no explicit
   licence" is the wording the supervisor wants for MagnaTagATune in the
   report.
4. **Owner: Student 1, with Student 2, who writes sections 5.9 and 6.5.**
   Sections 5.9 and 6.5 say "fuzzy ARI" and section 2.6 says "fuzzy Rand
   index", but `Hullermeier2012` generalises the Rand index, not the adjusted
   one (a word search of the author's HAL copy finds no adjusted index;
   "adjusted" appears only in the title of its reference to Brouwer, 2009, in
   the Journal of Intelligent Information Systems, unchecked). Either the
   report says "fuzzy Rand index" throughout, or a source for an adjusted fuzzy
   index gets an entry here and in the `.bib`. If the article requires fuzzy
   partitions (memberships that sum to one), section 5.9 also has to say how
   the multi-label memberships of F3 (FMA subgenres, MagnaTagATune tags) are
   normalised.
5. **Owner: the supervisor.** Confirm F2. `Mamdani1975` and `Takagi1985` wait
   for that decision: they are cited here from memory of the standard
   reference, with no `.bib` entry. If F2 goes ahead, Student 1 checks their
   venue, year and author list against the primary source before they enter
   `report/bibliography.bib`; if not, both entries and their `\todo{cite: …}`
   in `02_related_work.tex` are dropped.
6. **Owner: Student 1, on reading `McInnes2018`, with Student 2, who writes
   section 4.11.** The membership of F1 in section 4.11 (a per-node offset and
   scale with the memberships of the k neighbours summing to log2 k,
   symmetrised with the probabilistic sum) looks like UMAP's local
   construction. Section 2.6 calls UMAP's fuzzy simplicial sets "a related
   construction" and section 4.11 gives no source. If the reading confirms it,
   both sections should attribute F1 to `McInnes2018`.
7. **Owner: Student 1.** Techniques in the code with no source here, and
   planned uses to confirm or drop:
   - chroma (`librosa.feature.chroma_stft`), the harmonic separation
     (`librosa.effects.harmonic`) and the tempo estimator
     (`librosa.feature.tempo`) of `musicsim/extractors/acoustic.py`;
   - the `same_artist` relevance function (planned, `Cleveland2020`): today
     only the `artist_filter` variant exists; drop it here if it is not going
     to be written;
   - `musicsim/evaluation/probes.py` (planned) and experiment `e05` (planned;
     `Castellon2021` and `Yuan2023`; the classical-classification and probing
     milestone of stage S2 is still pending);
   - `Gruzd2007`: keep it only if the report describes how the MIREX AMS
     judgements were collected; the analysis of those judgements that
     `Downie2008` cites (Jones, Downie and Ehmann, ISMIR 2007, unchecked) may
     fit better.
8. **Owner: Student 2.** Techniques in the code with no source here, and
   planned uses to confirm or drop:
   - the paired artist subsampling without replacement of `e03`
     (`paired_artist_subsample` in `musicsim/evaluation/bootstrap.py`; section
     5.7 says it is not a bootstrap), which has no source (candidate,
     unchecked: a textbook on subsampling such as Politis, Romano and Wolf);
   - `Mandel2005` attributes the full-covariance Gaussian with symmetric KL to
     Moreno et al. (2004): decide whether the planned `gauss_mfcc` cites them
     too;
   - experiment `e09` (planned) and `musicsim/evaluation/link.py` (planned;
     `Kornblith2019`).
