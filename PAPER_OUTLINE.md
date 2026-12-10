# Paper outline and writing guidance

Target length: ~6,000–8,000 words (typical for an applied ML / bioinformatics
venue). Write Results and Discussion only after you have real numbers —
everything else can be drafted now.

## Working title options
- **Recommended:** "Preserving Rare Pathogenic Variant Detection Under
  Genomic Model Compression via Rarity-Aware Knowledge Distillation"
- Safer/fallback (if H4 doesn't hold, drop "Rarity-Aware"): "Class-Balanced
  Knowledge Distillation for Preserving Rare Pathogenic Variant Detection in
  Compressed Genomic Classifiers"

## Abstract (~200 words)
1 sentence problem, 1 sentence gap, 1–2 sentences method, 2–3 sentences
results with actual numbers (fill in last), 1 sentence significance.

## 1. Introduction (~800–1000 words)
- Para 1: genomic classifiers are increasingly deployed at the edge / in
  clinical pipelines with resource constraints → compression is attractive.
- Para 2: compression's cost is usually reported as aggregate accuracy loss,
  which hides disparate impact (cite Hooker et al. — use the concrete PIE
  numbers from RESEARCH_PROTOCOL.md §10, not a vague paraphrase).
- Para 3: rare pathogenic variants are exactly the class where a
  false-negative is most costly, and are exactly the class most likely to be
  disproportionately hurt by compression (long-tail argument).
- Para 4: distillation is the standard compression technique for
  preserving performance, but standard KD inherits the same imbalance
  problem — motivate class-balanced KD, then motivate why binary
  class-balancing may still be too coarse for a continuously-rare target
  variable (population allele frequency) → your rarity-aware extension.
- Para 5: contributions (see §9 of protocol for exact framing), stated as
  a numbered list of 3–4 items.

## 2. Related Work (~1000–1200 words, NOT 40+ papers — see protocol §10)
- 2.1 Genomic pathogenicity prediction (ClinVar/dbNSFP-based classifiers,
  ensemble predictors like REVEL/CADD/MetaSVM — note that some of these are
  themselves inputs to your model, which matters for the leakage discussion)
- 2.2 Model compression and its disparate impact (Hooker et al. anchor here)
- 2.3 Knowledge distillation (Hinton et al., then long-tailed KD: BKD,
  LTKD — use the verified summaries from the protocol)
- 2.4 Imbalanced learning in genomics without distillation (oversampling/
  undersampling literature — the contrast that motivates "why distillation
  specifically, and why hasn't anyone combined these two lines yet")
- 2.5 Research gap paragraph — use the phrasing template from the protocol
  ("existing work establishes X... however Y remains insufficiently
  studied"), not "nobody has ever done this."

## 3. Methods (~1200–1500 words)
- 3.1 Dataset construction — inclusion/exclusion criteria, exact versions,
  gene-disjoint split, rarity bins (pull directly from RESEARCH_PROTOCOL.md
  §3, this section should barely need editing).
- 3.2 Teacher architecture — report exact layer sizes, param count,
  training config (from `models/teacher.py`, `configs/default.yaml`).
- 3.3 Compression strategy — report actual measured compression ratios per
  preset (not the nominal 2x/4x/8x/16x labels), from `compression_ratio()`.
- 3.4 Standard knowledge distillation — give the equation
  (`StandardKDLoss` in `models/distillation.py`), explain α and T.
- 3.5 Class-balanced distillation (CBKD) — give the equation, explicitly
  cite it as an adaptation of Zhang et al. 2023 instantiated with Cui et
  al. 2019 effective-number weights. Include the exact formula from
  `ClassBalancedKDLoss`.
- 3.6 Rarity-aware distillation (proposed) — give the equation from
  `RarityAwareKDLoss`, explain the rarity weight function and its
  hyperparameters (af_ref, gamma, w_max), and — importantly — explain the
  intuition in one sentence: "unlike CBKD, which assigns the same weight to
  every pathogenic variant regardless of frequency, this term scales
  emphasis continuously with rarity, reflecting that not all pathogenic
  variants are equally underrepresented."
- 3.7 LTKD baseline adaptation — describe your head/medium/tail-via-rarity-
  bin adaptation explicitly as your design choice (§5 of protocol).
- 3.8 Evaluation protocol — primary/secondary metrics, statistical tests,
  seeds (pull from protocol §6, §8).

## 4. Results (write only after running experiments)
Structure around the RQs, not around chronological experiment order:
- 4.1 Does compression harm rare-variant detection? (H1) — Figure 1 without
  the KD/CBKD lines yet, just teacher vs. compressed_baseline, across the
  compression sweep.
- 4.2 Does standard KD mitigate it? (H2) — add standard_kd line.
- 4.3 Does CBKD improve further? (H3) — add cbkd line; this is where the
  full Figure 1 (all methods) appears.
- 4.4 Does rarity-awareness add anything beyond CBKD? (H4, the headline
  result) — dedicated table: cbkd vs rarity_cbkd vs ltkd, with paired
  statistical tests, at each compression ratio.
- 4.5 Rarity-stratified breakdown — Figure/Table 3 (recall by AF bin ×
  method), from `evaluation/rarity.py:stratified_metrics`.
- 4.6 Efficiency trade-off — Figure 2 (recall vs. param count, log scale).
- 4.7 Ablations — component ablation first (most important), then
  temperature/gamma/beta.

Every number in this section should trace to a specific file in `results/`
— keep a mapping (e.g. in `results/README.md` or the repo's commit history)
from each paper table/figure to the exact script invocation that produced
it, for your own sanity during revision as much as for reproducibility.

## 5. Discussion (~600–800 words)
- Interpret *why* the results happened — but hedge appropriately ("may
  reflect", "is consistent with", not "proves").
- If H4 held: discuss why continuous rarity weighting adds signal beyond a
  binary class label — likely candidate explanation: pathogenic labels are
  heterogeneous in how rare they are (a pathogenic BRCA1 founder variant at
  AF=0.3% is a very different case than a de novo AF≈0 variant), and CBKD's
  single class weight can't distinguish them.
- If H4 didn't hold: discuss the likely confound (AF and label are already
  highly correlated in your gene-disjoint split — report the actual
  correlation/mutual information between AF and label to make this concrete
  rather than speculative).
- Compare to LTKD result honestly — if LTKD does as well or better, say so;
  this is a stronger paper if you're not just claiming your method wins by
  default.

## 6. Limitations (do not skip — see RESEARCH_PROTOCOL.md's honest framing)
- ClinVar labels can change between versions; state your pinned version.
- Pathogenicity is not binary in reality (VUS, conflicting interpretations
  excluded from primary analysis).
- Possible circularity: some dbNSFP meta-predictor features may have been
  trained on overlapping ClinVar-derived data — flag this explicitly and,
  if time allows, report results with those specific columns (MetaSVM,
  MetaLR, M-CAP) excluded as a robustness check.
- gnomAD population composition may not represent all ancestries equally —
  rarity as measured is rarity *in gnomAD's sampled populations*, not a
  biological universal.
- Single-task, single-dataset evaluation — no external validation cohort.
- Not a clinically validated diagnostic tool; avoid language implying
  clinical readiness anywhere in the paper (see the tone note below).

## 7. Conclusion (~150–200 words)
Restate contributions, headline number, one sentence on future work
(e.g. multi-task variant-effect prediction, or extending rarity-awareness to
other long-tailed biomedical classification tasks).

## Writing-tone notes (apply throughout)
- Never call variants "dangerous" — use "rare pathogenic variants" or
  "variants annotated as pathogenic."
- Never imply the classifier is a clinical diagnostic tool.
- Use "may indicate" / "is consistent with" rather than "proves" /
  "demonstrates conclusively" for any mechanistic claim in Discussion.
- Every reported number needs mean ± std across seeds, not a single run.
- Don't hide behind the RRR derived metric — always show raw recall too.

## Figures to actually produce (all wired to `experiments/run_compression_sweep.py`)
1. `figures/rare_recall_vs_compression.png` — rare-pathogenic recall vs.
   compression ratio, one line per method, teacher as a horizontal reference
   line. **This is the paper's centerpiece figure.**
2. `figures/tradeoff_recall_vs_params.png` — recall vs. parameter count
   (log-x), one point cluster per method — the "efficiency frontier" figure.
3. Rarity-stratified table (Table, not figure) — recall by AF bin × method,
   from `evaluation/rarity.py:stratified_metrics`, one row per bin.
4. Ablation figure/table — component ablation bar chart (standard_kd / cbkd
   / rarity_cbkd), plus a small temperature/gamma sensitivity line plot if
   space allows.
