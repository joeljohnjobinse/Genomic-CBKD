# genomic-cbkd

Rarity-aware, class-balanced knowledge distillation for preserving rare
pathogenic variant detection in compressed genomic classifiers.

Read in this order:
1. **RESEARCH_PROTOCOL.md** — research question, hypotheses, dataset
   criteria, comparison matrix, statistical protocol. Freeze this before
   running real experiments.
2. **TIMELINE.md** — 4-week and 6-week execution plans.
3. **PAPER_OUTLINE.md** — section-by-section writing guidance, tied to
   specific files/figures in this repo.
4. **data/README.md** — where to download ClinVar/dbNSFP/gnomAD and how
   they're expected to be laid out on disk.

## Quickstart (synthetic data, to verify the pipeline runs on your machine)

```bash
pip install -r requirements.txt
export PYTHONPATH=.

# 1. Build a synthetic dataset with the same schema real data will have
python -m preprocessing.build_dataset --synthetic --out data/processed/dataset.parquet --seed 0

# 2. Train the teacher
python -m experiments.train --data data/processed/dataset.parquet \
    --method teacher --seed 0 --epochs 30 --out results/teacher_seed0.json

# 3. Train a compressed student under each method, e.g. rarity-aware CBKD at 8x
python -m experiments.train --data data/processed/dataset.parquet \
    --method rarity_cbkd --preset 8x --seed 0 --epochs 30 \
    --teacher-ckpt results/teacher_seed0.pt --out results/rarity_cbkd_8x_seed0.json

# 4. Or run the whole comparison matrix + generate figures in one go
python -m experiments.run_compression_sweep --data data/processed/dataset.parquet \
    --config configs/default.yaml --out-dir results/
```

**The synthetic dataset is for verifying the code runs end-to-end only.** It
is deliberately easy (near-perfectly separable) so you can confirm every
script executes without errors in minutes. It must NOT be used for any
number that goes in the paper — swap in real ClinVar+dbNSFP+gnomAD data
(see `data/README.md`) before running the experiments that produce your
results. This repo was tested with the synthetic generator end-to-end,
including a noise-injected "hard" variant, and all six methods
(`compressed_baseline`, `weighted_baseline`, `standard_kd`, `cbkd`,
`rarity_cbkd`, `ltkd`) train and evaluate correctly.

## Running ablations

```bash
# Component ablation: standard_kd -> cbkd -> rarity_cbkd
python -m experiments.run_ablation --data data/processed/dataset.parquet \
    --teacher-ckpt results/teacher_seed0.json --preset 8x --seeds 0 1 2 --which component

# Temperature sweep (on cbkd by default)
python -m experiments.run_ablation --data data/processed/dataset.parquet \
    --teacher-ckpt results/teacher_seed0.json --preset 8x --seeds 0 1 2 --which temperature

# Rarity gamma sweep (rarity_cbkd only; gamma=0 should behave ~like cbkd -- use this as a sanity check)
python -m experiments.run_ablation --data data/processed/dataset.parquet \
    --teacher-ckpt results/teacher_seed0.json --preset 8x --seeds 0 1 2 --which rarity_gamma
```

## Repo layout

```
genomic-cbkd/
├── RESEARCH_PROTOCOL.md      # freeze before real experiments
├── PAPER_OUTLINE.md          # section-by-section writing guide
├── TIMELINE.md               # 4-week / 6-week execution plans
├── data/
│   └── README.md             # download instructions for ClinVar/dbNSFP/gnomAD
├── preprocessing/
│   ├── clinvar.py            # ClinVar parsing + star-rating filter
│   ├── dbnsfp.py             # streamed dbNSFP feature extraction
│   ├── gnomad.py             # allele-frequency join + rarity binning
│   └── build_dataset.py      # end-to-end build + gene-disjoint split (+ synthetic mode)
├── models/
│   ├── teacher.py            # MLP teacher (512-256-128)
│   ├── student.py            # compressed MLP presets (2x/4x/8x/16x)
│   └── distillation.py       # StandardKD, ClassBalancedKD (BKD-style),
│                              # RarityAwareKD (ours), LTKD baseline (adapted)
├── experiments/
│   ├── data_utils.py         # parquet -> tensors, leak-free scaling
│   ├── train.py               # single unified trainer for every method
│   ├── run_compression_sweep.py  # full grid + headline figures
│   └── run_ablation.py       # component / temperature / rarity-gamma ablations
├── evaluation/
│   ├── metrics.py             # recall, AUPRC, AUROC, F1, MCC, rare-pathogenic recall
│   ├── rarity.py               # AF-stratified metrics, Rare Recall Retention
│   └── statistics.py         # paired t-test, Wilcoxon, bootstrap CI, McNemar
├── configs/default.yaml
├── results/                  # experiment outputs land here (gitignored in practice)
└── figures/                  # generated figures land here
```

## Known limitations of this scaffold (read before trusting anything blindly)

- The MLP architectures and hyperparameters are reasonable defaults, not
  tuned — expect to adjust hidden sizes / learning rate / epochs once real
  data reveals the actual problem difficulty.
- `models/distillation.py`'s `LTKDLoss` is an adaptation of a method
  designed for many discrete classes, forced onto a 2-class problem via a
  label×rarity-bin grouping. This is a genuine design choice you're making,
  not a faithful reproduction of the original paper — say so in the paper.
- `preprocessing/dbnsfp.py` and `preprocessing/gnomad.py` assume you've
  already extracted flat tables from the raw dbNSFP/gnomAD releases (see
  `data/README.md`) — parsing raw gnomAD VCFs is version-specific and
  intentionally left to `bcftools`/Hail rather than reimplemented here.
- No inference-latency/FLOPs measurement is wired up — param count and
  measured compression ratio are tracked; add timing if your target venue
  expects it.
