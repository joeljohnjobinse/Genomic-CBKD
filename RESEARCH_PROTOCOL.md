# Research Protocol — RareVarDistill / Class-Balanced Knowledge Distillation for Rare Pathogenic Variant Recall in Compressed Genomic Classifiers

Freeze this document before you start running the experiments that go in the
paper. Changing it after seeing results is how methodology quietly drifts
into results-fishing — if you need to change something, log the change and
the reason, don't silently edit.

Status of this document: v1, written before any real-data experiments. Update
the version and date if you revise it.

---

## 1. Research question

**Primary:** Can class-balanced knowledge distillation preserve rare
pathogenic variant detection when genomic classifiers are compressed, and
does incorporating population allele frequency (rarity-aware distillation)
recover additional rare-variant recall beyond class-balancing alone?

**Secondary (RQ1–RQ5):**
- RQ1: How does compression affect pathogenic vs. benign classification
  differently? (replicates the Hooker et al. 2019/2021 finding in a new
  domain — this is your "problem exists here too" evidence, not your
  contribution)
- RQ2: Does standard KD (Hinton et al. 2015) mitigate that degradation
  relative to a compressed-from-scratch baseline?
- RQ3: Does class-balanced KD (BKD-style, Zhang et al. 2023) further recover
  rare-pathogenic recall relative to standard KD?
- RQ4: Does rarity-aware weighting (allele frequency, not just binary class)
  recover *additional* recall beyond class-balancing alone? — **this is your
  actual novelty claim; RQ1–RQ3 are table stakes**.
- RQ5: Is the effect robust to how "rare" is defined (bin thresholds)?

## 2. Hypotheses (falsifiable, locked before experiments)

- H1: Compression disproportionately reduces recall on pathogenic variants
  relative to benign, and more so as allele frequency decreases.
- H2: Standard KD partially mitigates H1's degradation vs. a from-scratch
  compressed baseline.
- H3: Class-balanced KD (CBKD) achieves significantly higher rare-pathogenic
  recall than standard KD at matched compression ratio.
- H4: Rarity-aware CBKD achieves significantly higher rare-pathogenic recall
  than class-only CBKD — i.e., biological rarity carries information beyond
  a binary pathogenic/benign class weight.
- H5 (exploratory, not required for the paper to stand): rarity-aware CBKD
  narrows the gap to LTKD-style head/medium/tail decomposition, or beats it,
  under genomics' specific class structure (2 labels x continuous rarity,
  vs. image classification's many discrete classes).

If H4 fails (CBKD alone already captures everything, rarity weighting adds
nothing statistically significant), that is still a publishable, honest
result — see §11.

## 3. Dataset

- ClinVar (`variant_summary.txt.gz`), version pinned at time of download —
  **record the exact release date in the paper**.
- dbNSFP, version pinned — feature set is `preprocessing/dbnsfp.py:FEATURE_COLUMNS`
  (13 functional-annotation scores). Extend/trim and document any change.
- gnomAD, version pinned, joint/combined AF field unless justified otherwise.

### Inclusion criteria
- GRCh38 assembly only.
- ClinVar review status >= 1 star (`min_stars=1` default — see
  `preprocessing/clinvar.py`). Consider a 2-star sensitivity check.
- Clinical significance in {Pathogenic, Likely pathogenic, Benign, Likely
  benign}; Likely-* collapsed into the binary label by default
  (`collapse_likely=True`).

### Exclusion criteria
- VUS and conflicting-interpretation records (primary analysis). Optional
  robustness arm: include VUS as a third class or drop entirely — pick one
  and report it as a limitation, not silently.
- Records missing GRCh38 coordinates or with unparseable ref/alt.

### Rarity definition (allele frequency bins)
Default bins (`preprocessing/gnomad.py:DEFAULT_BINS`):
| bin | AF range |
|---|---|
| common | AF ≥ 1% |
| rare | 0.1% ≤ AF < 1% |
| very_rare | 0.01% ≤ AF < 0.1% |
| ultra_rare | AF < 0.01% (incl. absent from gnomAD, encoded as AF=0) |

Treated as an experimental variable per RQ5 — rerun the headline comparison
with at least one alternative threshold set before claiming the result is
threshold-independent.

### Train/val/test split
**Gene-disjoint** (default, `preprocessing/build_dataset.py:gene_disjoint_split`):
no gene appears in more than one split. 70/15/15 train/val/test. This is
stricter than a random split and is the split you report as primary — a
random-split number, if you also report one, must be clearly labeled as
optimistic/leakier.

### Leakage checklist (do before trusting any number)
- [ ] No duplicate (chrom,pos,ref,alt) rows across splits.
- [ ] No gene overlap across splits (asserted automatically by
      `gene_disjoint_split`).
- [ ] ClinVar version pinned and stated.
- [ ] Confirm dbNSFP feature values were not computed *using* ClinVar labels
      (some conservation/ensemble scores in dbNSFP are themselves trained on
      overlapping variant sets — check each feature's provenance before
      treating apparent "high AUPRC" as validation rather than circularity;
      this is a real risk for meta-predictor columns like MetaSVM/MetaLR/M-CAP
      and is worth a paragraph in Limitations regardless of what you find.)

## 4. Models

**Teacher:** MLP, hidden sizes (512, 256, 128), BatchNorm + Dropout(0.2),
~173K params on the 13-feature default (see `models/teacher.py`). Not
claimed as a novel architecture — kept deliberately simple per protocol.

**Students:** same MLP family at four width presets targeting ~2x/4x/8x/16x
parameter compression (`models/student.py:STUDENT_PRESETS`). **Report the
actual measured compression ratio** (`compression_ratio()`), not the preset
label — width-based compression doesn't hit round numbers exactly, and the
gap matters for Figure 2.

## 5. Compression + distillation methods (comparison matrix)

| Arm | Compressed | Distilled | Class-balanced | Rarity-aware |
|---|---|---|---|---|
| Teacher | No | — | — | — |
| `compressed_baseline` | Yes | No | No | No |
| `weighted_baseline` | Yes | No | Yes (CE only) | No |
| `standard_kd` | Yes | Standard KD | No | No |
| `cbkd` (ours, reimplementation) | Yes | Balanced KD | Yes | No |
| `rarity_cbkd` (ours, novel) | Yes | Rarity-aware KD | Yes | Yes |
| `ltkd` (2026 SOTA baseline, adapted) | Yes | LTKD | Yes (group-based) | Partial (group def. uses AF) |

All implemented in `models/distillation.py`; trained via the single unified
`experiments/train.py` entrypoint so every arm sees identical data loading,
optimizer, and evaluation code — the only thing that differs is the loss.

**On `cbkd`:** implements the same idea as Zhang et al., "Balanced Knowledge
Distillation for Long-tailed Learning" (Neurocomputing 2023) — instance-
balanced CE plus a class-reweighted KD term — instantiated with
effective-number-of-samples class weights (Cui et al. 2019, CVPR). Report
this explicitly as a **reimplementation/adaptation**, not a novel
contribution — see §9 on novelty framing.

**On `rarity_cbkd`:** this is the actual contribution. Class weight is
multiplied by a continuous rarity weight `w_rarity(af) = clip((af_ref/(af+eps))^gamma, 1, w_max)`,
so ultra-rare pathogenic variants get more distillation emphasis than
common-ish pathogenic ones, rather than all pathogenic variants receiving
the same weight. `af_ref`, `gamma`, `w_max` are ablated (§7).

**On `ltkd`:** adapted from Kim, "Distilling Balanced Knowledge from a Biased
Teacher" (arXiv:2506.18496 / CVPR 2026) — verified via direct read of the
paper. Original LTKD decomposes KD into cross-group and within-group KL
terms over head/medium/tail class groups on standard long-tailed image
benchmarks (CIFAR-100-LT, TinyImageNet-LT, ImageNet-LT), reporting tail-class
accuracy gains of roughly +2 to +12 points depending on imbalance factor and
architecture pair. Genomics only has 2 labels, so `models/distillation.py`'s
`LTKDLoss` groups on (label × rarity-bin-coarse) instead of label alone —
this adaptation is *your* design decision and should be described as such,
not attributed to the original paper.

## 6. Primary / secondary metrics

- **Primary:** rare-pathogenic recall (`evaluation/metrics.py:rare_pathogenic_recall`,
  restricted to `rarity_bin ∈ {very_rare, ultra_rare}` by default).
- **Secondary:** AUPRC (most important given class imbalance), AUROC, F1,
  precision, specificity, MCC.
- **Supporting/efficiency:** parameter count, measured compression ratio,
  (optionally) inference latency and FLOPs if you have time — not required
  for a first submission.
- **Derived summary (report alongside raw numbers, never alone):** Rare
  Recall Retention, `RRR = 100 * recall_compressed / recall_teacher`
  (`evaluation/rarity.py:rare_recall_retention`).

## 7. Ablations

1. **Component ablation** (most important): standard_kd → cbkd →
   rarity_cbkd, holding everything else fixed. Isolates what class-balancing
   buys vs. what rarity-awareness adds on top.
2. Distillation temperature T ∈ {1, 2, 4, 8}.
3. Class-balance strength: effective-number β ∈ {0.9, 0.99, 0.999, 0.9999}.
4. Rarity gamma (rarity_cbkd only) ∈ {0, 0.1, 0.3, 0.5, 1.0} — γ=0 should
   reduce rarity_cbkd back to plain cbkd; use this as a sanity check that the
   implementation is correct, not just a result.
5. Compression ratio: 2x/4x/8x/16x (main sweep, not a separate ablation run).
6. Rarity-bin threshold definition — rerun headline comparison with a second
   binning scheme (e.g. shift all cutoffs by 1 order of magnitude) for RQ5.

`experiments/run_ablation.py` implements #1, #2 (`--which temperature`), and
#4 (`--which rarity_gamma`) end-to-end. #3 needs a one-line addition
(`--cb-beta` is already wired into `experiments/train.py`, just add a driver
loop analogous to the existing ones). #6 is a `preprocessing/gnomad.py`
config change, not a training change.

## 8. Statistical protocol

- **5 seeds minimum** per (method, compression preset) cell — `configs/default.yaml`
  defaults to `[0,1,2,3,4]`. Each seed reruns data shuffling / weight init;
  the train/val/test split itself should stay fixed for a given experiment
  version so seeds are comparable across methods (only re-split when you
  deliberately want a leakage-robustness check).
- **Paired comparison across seeds** (same seed = comparable init/shuffle
  across methods): paired t-test + Wilcoxon signed-rank
  (`evaluation/statistics.py:paired_test`) on rare-pathogenic recall,
  cbkd vs. standard_kd and rarity_cbkd vs. cbkd — these two comparisons are
  the ones the paper's claims actually rest on.
- **Bootstrap CI** on each method's mean rare-recall
  (`evaluation/statistics.py:bootstrap_ci`) for the headline table/figure.
- **McNemar's test** (`evaluation/statistics.py:mcnemar_paired_predictions`)
  as a secondary, single-test-set check alongside the seed-level paired test.
- Report mean ± std across seeds in every table, not point estimates.

## 9. Novelty framing (read this before writing the intro)

Do **not** frame this as "we applied BKD to genomic data" — that is a weak,
easily-dismissed contribution (a reviewer can say "you took a known
algorithm and applied it to a new dataset"). Two defensible framings, in
order of strength:

1. **(Stronger)** "We show model compression disproportionately harms rare
   pathogenic variant detection in genomic classifiers, and we introduce a
   rarity-aware distillation objective — informed by population allele
   frequency rather than a binary class label — that recovers additional
   recall beyond generic class-balanced distillation." This requires H4 to
   hold (rarity_cbkd beats cbkd, not just standard_kd).
2. **(Fallback, still legitimate)** "We characterize compression-induced
   rare-variant recall loss in genomic pathogenicity classifiers for the
   first time, and adapt class-balanced distillation to this domain,
   including a systematic comparison against a 2026 SOTA long-tailed KD
   method (LTKD) not designed for continuous, frequency-defined rarity."
   Use this framing if H4 doesn't hold — it's still a real contribution
   (the negative/null result on rarity-awareness is itself informative and
   should be reported honestly, not hidden).

Novelty search performed (session-level, not exhaustive — re-verify before
submission): "class-balanced distillation" + "genomic variant" /
"pathogenicity" / "ClinVar" returns established genomics-imbalance work using
oversampling/undersampling (SMOTE-style) and separately established
distillation-for-long-tail work in vision/NLP, but no combination of the two
specifically for variant pathogenicity classification found in this
session's searches. State this in the paper as "to the best of our
knowledge, based on a search conducted in [month/year]" — not as a
categorical claim.

## 10. Related work you should actually cite (grounded, not a padding list)

These were verified by direct retrieval in this session — cite them
accurately rather than trusting a secondhand summary:

- **Hinton, Vinyals, Dean. "Distilling the Knowledge in a Neural Network."**
  arXiv:1503.02531, 2015. — origin of KD.
- **Hooker, Courville, Clark, Dauphin, Frome. "What Do Compressed Deep
  Neural Networks Forget?"** arXiv:1911.05248 (also NeurIPS workshop /
  widely cited). Verified content: introduces "Pruning Identified Exemplars"
  (PIEs), shows compression's damage concentrates in a statistically
  identifiable subset of classes/examples (e.g., at 50% ImageNet pruning,
  170 classes show a significant relative recall shift, rising to 637
  classes at 90% sparsity), and that this damage is far more concentrated
  under pruning than under quantization. This is your core motivating
  citation for "compression harms the long tail disproportionately" — cite
  the specific numbers above rather than a vague paraphrase.
- **Zhang, Chen, Hu, Peng. "Balanced Knowledge Distillation for Long-tailed
  Learning."** Neurocomputing 527 (2023): 36–46. — the BKD method your
  `cbkd` loss adapts.
- **Cui, Jia, Lin, Song, Belongie. "Class-Balanced Loss Based on Effective
  Number of Samples."** CVPR 2019. — source of the effective-number
  class-weighting formula used inside `cbkd`/`rarity_cbkd`.
- **Kim, S. "Distilling Balanced Knowledge from a Biased Teacher" (LTKD).**
  arXiv:2506.18496, CVPR 2026. Verified content: decomposes KD's KL loss
  into cross-group and within-group terms over head/medium/tail groups,
  rebalances each; reports tail-accuracy gains from roughly +1 to +12 points
  over KD/DKD/ReviewKD/DIST/CAT-KD baselines across CIFAR-100-LT,
  TinyImageNet-LT and ImageNet-LT at imbalance factors 5–100, and — notably
  — sometimes surpasses the teacher's own tail accuracy. This is your
  strongest, most recent comparison baseline; adapt it honestly (see §5) and
  don't claim its published numbers transfer to genomics.

Everything else in your original 8-link list (ScienceDirect BKD paper,
Nature Communications-family papers, the other 2025/2026 arXiv IDs, the
1911.05248 duplicate) should be individually fetched and read the same way
before citing — do not cite a paper you have not personally verified the
content of. A 40–70 paper literature review is not necessary for a
first submission in 4–6 weeks; **15–25 well-verified, accurately-cited
papers** covering genomic pathogenicity prediction, long-tailed/imbalanced
learning, knowledge distillation, and model compression is a realistic,
honest target for this timeline (see TIMELINE.md).

## 11. What "success" and "failure" both look like

- **Success (H3 and H4 both hold):** report the full comparison matrix,
  lead with Figure 1 (rare recall vs. compression), frame per §9.1.
- **Partial success (H3 holds, H4 doesn't):** still publishable — frame per
  §9.2, be explicit that rarity-awareness didn't beat class-balancing alone
  in your setting, and discuss why (e.g. allele frequency may correlate
  too strongly with the class label already for the extra signal to help;
  test this correlation directly and report it).
- **H1 doesn't even hold** (compression doesn't disproportionately hurt rare
  pathogenic recall in your data): this would be a genuinely interesting,
  surprising result worth writing up on its own — don't discard it, and
  don't be tempted to adjust thresholds until it "works."
