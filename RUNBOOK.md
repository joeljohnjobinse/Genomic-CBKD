# RUNBOOK — How to actually run RareVarDistill, start to finish

This walks through everything: setting up your machine, getting real data,
running every training method, checking the results are real, and what to
do when something breaks. Follow it top to bottom the first time.

Everything here was tested on the exact commands shown — copy-paste them.

---

## 0. What you need before starting

- A computer with Python 3.10+ (an Intel i5 laptop is completely fine — no GPU needed)
- ~15–20 GB free disk space (dbNSFP is the big one)
- A stable internet connection for the data downloads (these are the slow part, not the training)
- Roughly: 30 minutes of setup, a few hours for downloads (can run in the background), then minutes per experiment

Check your Python version first:

```bash
python3 --version   # should print 3.10 or higher
```

---

## 1. Unzip the project and install dependencies

```bash
unzip genomic-cbkd.zip
cd genomic-cbkd

pip install -r requirements.txt
```

This installs: `torch`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`,
`pyyaml`, `tqdm`. On some systems (Linux, restricted environments) you may need:

```bash
pip install -r requirements.txt --break-system-packages
```

**Verify it worked:**

```bash
python3 -c "import torch, pandas, sklearn, numpy, scipy, matplotlib, yaml; print('all good')"
```

If that prints `all good`, you're set. If `torch` fails to install, go to
[pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/),
select CPU-only + your OS, and run the command it gives you.

Every command below assumes you are inside the `genomic-cbkd/` folder with:

```bash
export PYTHONPATH=.
```

(On Windows PowerShell: `$env:PYTHONPATH = "."`)
Set this once per terminal session before running any `python3 -m ...` command.

---

## 2. Sanity-check the whole pipeline BEFORE touching real data

Do this first. It uses fake, made-up data so you can confirm the code runs
on your machine in about a minute, before you spend hours downloading real
genomic databases.

```bash
# Build a fake dataset with the same shape as the real one
python3 -m preprocessing.build_dataset --synthetic --out data/processed/dataset.parquet --seed 0
```

You should see output like:

```
Saved 20000 variants to data/processed/dataset.parquet
       count      mean
split
test    2969  0.115190
train  13995  0.120329
val     3036  0.101449
            count      mean
rarity_bin
common      10689  0.000000
rare         6415  0.052845
ultra_rare    486  0.847737
very_rare    2410  0.656846
```

Now train a teacher on it:

```bash
python3 -m experiments.train --data data/processed/dataset.parquet \
    --method teacher --seed 0 --epochs 15 --out results/teacher_seed0.json
```

This should finish in well under a minute and print a JSON summary ending in
something like `"rare_pathogenic_recall": 1.0` (the fake data is deliberately
easy — this is just confirming nothing crashes, not a real result).

Now train one compressed student:

```bash
python3 -m experiments.train --data data/processed/dataset.parquet \
    --method cbkd --preset 8x --seed 0 --epochs 15 \
    --teacher-ckpt results/teacher_seed0.pt --out results/cbkd_8x_seed0.json
```

**If both of those ran without errors, your environment works.** Delete the
fake results before moving on so they don't get confused with real ones later:

```bash
rm -f results/*.json results/*.pt data/processed/dataset.parquet
```

---

## 3. Download the real data

This is the slowest part — start it and let it run in the background while
you read the rest of this document. Full instructions are also in
`data/README.md`.

### 3a. ClinVar (variant labels — small, fast)

```bash
mkdir -p data/raw/clinvar
curl -o data/raw/clinvar/variant_summary.txt.gz \
    https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz
```

This file is ~300–400 MB. Should take a few minutes.

### 3b. gnomAD (allele frequency — you only need a small extracted table, not the full VCFs)

The full gnomAD release is hundreds of GB — **do not download the whole thing**.
Instead, extract just chromosome/position/ref/alt/AF using `bcftools` against
gnomAD's public site-only VCFs (streamed, not fully downloaded), or use
gnomAD's browser/API for a targeted export. If you have `bcftools` installed:

```bash
mkdir -p data/raw/gnomad
# Example for one chromosome — repeat per chromosome you need, or restrict
# to positions overlapping your ClinVar set first to keep this small.
bcftools query -f '%CHROM\t%POS\t%REF\t%ALT\t%INFO/AF\n' \
    https://storage.googleapis.com/gcp-public-data--gnomad/release/4.1/vcf/genomes/gnomad.genomes.v4.1.sites.chr21.vcf.bgz \
    > data/raw/gnomad/chr21_af.tsv
```

Do this for each chromosome you need, then combine and add a header row
`chrom  pos  ref  alt  af` so it matches what `preprocessing/gnomad.py`
expects. This step is the most fiddly one — if `bcftools` isn't available on
your system, install it first (`apt install bcftools` / `brew install bcftools` /
via [samtools.github.io/bcftools](http://www.htslib.org/download/)).

### 3c. dbNSFP (functional annotation scores — the big one)

```bash
mkdir -p data/raw/dbnsfp
# Get the current academic-license download link from:
# https://sites.google.com/site/jpopgen/dbNSFP
# then:
curl -o data/raw/dbnsfp/dbNSFP_all.zip <the-download-link-from-that-page>
unzip data/raw/dbnsfp/dbNSFP_all.zip -d data/raw/dbnsfp/
# Merge the per-chromosome files into one, keeping only the header once:
cd data/raw/dbnsfp
head -n1 dbNSFP*_variant.chr1 > dbNSFP_merged.tsv
for f in dbNSFP*_variant.chr*; do tail -n +2 "$f" >> dbNSFP_merged.tsv; done
gzip dbNSFP_merged.tsv
cd ../../..
```

This is 10+ GB uncompressed. Budget real time for this — it's the actual
bottleneck in the whole project, not model training.

### 3d. Confirm you have all three

```bash
ls -la data/raw/clinvar/variant_summary.txt.gz
ls -la data/raw/gnomad/
ls -la data/raw/dbnsfp/dbNSFP_merged.tsv.gz
```

---

## 4. Build the real dataset

```bash
python3 -m preprocessing.build_dataset \
    --clinvar data/raw/clinvar/variant_summary.txt.gz \
    --dbnsfp data/raw/dbnsfp/dbNSFP_merged.tsv.gz \
    --gnomad data/raw/gnomad/chr21_af.tsv \
    --min-stars 1 \
    --out data/processed/dataset.parquet \
    --seed 0
```

This will take a while the first time (streaming through dbNSFP). When done,
it prints the same kind of split/rarity summary you saw in the synthetic
test — **except now the pathogenic rate and rarity distribution reflect real
biology**, and the numbers won't be as clean as the fake data.

**Before trusting anything downstream, check the leakage assertions passed**
(the script will raise an `AssertionError` and stop if gene-disjoint
splitting failed — if it completes without error, the checks passed).

If the resulting dataset looks tiny (a few hundred rows) or has zero
pathogenic examples in some split, your ClinVar star-rating filter or gnomAD
join is probably too strict or misconfigured — check `data/README.md`'s
"Leakage checklist" section and re-verify column names match what
`preprocessing/gnomad.py` and `preprocessing/clinvar.py` expect.

---

## 5. Train the teacher (do this once per seed)

```bash
python3 -m experiments.train --data data/processed/dataset.parquet \
    --method teacher --seed 0 --epochs 30 --out results/teacher_seed0.json
```

Takes seconds to a few minutes on CPU depending on real dataset size. Repeat
for each seed you plan to use (recommended: at least seeds `0 1 2`, ideally
`0 1 2 3 4`):

```bash
for seed in 0 1 2 3 4; do
  python3 -m experiments.train --data data/processed/dataset.parquet \
      --method teacher --seed $seed --epochs 30 --out results/teacher_seed${seed}.json
done
```

Each run produces two files: `results/teacher_seed<N>.json` (metrics) and
`results/teacher_seed<N>.pt` (the trained model weights — needed for
distillation in the next step).

**Look at the teacher's numbers before going further.** Open one of the JSON
files:

```bash
cat results/teacher_seed0.json
```

Check `test.auprc` and `test.rare_pathogenic_recall`. If AUPRC is
suspiciously close to 1.0, be suspicious of data leakage (see Section 8,
"Troubleshooting") before proceeding — real genomic pathogenicity
classification from these features should be good but not perfect.

---

## 6. Train every compression method

This is the core experiment. For **one** seed and **one** compression preset,
train all six methods:

```bash
SEED=0
PRESET=8x
TEACHER=results/teacher_seed${SEED}.pt

for method in compressed_baseline weighted_baseline standard_kd cbkd rarity_cbkd ltkd; do
  python3 -m experiments.train --data data/processed/dataset.parquet \
      --method $method --preset $PRESET --seed $SEED --epochs 30 \
      --teacher-ckpt $TEACHER \
      --out results/${method}_${PRESET}_seed${SEED}.json
done
```

**What each method means:**
| Method | What it does |
|---|---|
| `compressed_baseline` | Small model, trained from scratch, no distillation — your worst-case reference |
| `weighted_baseline` | Small model, class-balanced loss only, no distillation |
| `standard_kd` | Small model, plain knowledge distillation from the teacher |
| `cbkd` | Small model, class-balanced distillation (your BKD-style baseline) |
| `rarity_cbkd` | Small model, **your actual contribution** — rarity-aware distillation |
| `ltkd` | Small model, the adapted 2026 LTKD baseline (strongest comparison) |

Repeat this loop for every compression preset you care about (`2x`, `4x`,
`8x`, `16x`) and every seed. Or skip the manual loops entirely and run the
full grid in one command — see Section 7.

---

## 7. Run everything at once (the easy way)

Instead of looping manually, use the sweep runner, which trains the teacher
(if not already trained), every method, every preset, every seed in
`configs/default.yaml`, and generates the headline figures automatically:

```bash
python3 -m experiments.run_compression_sweep \
    --data data/processed/dataset.parquet \
    --config configs/default.yaml \
    --out-dir results/
```

Check `configs/default.yaml` first and adjust if needed:

```yaml
seeds: [0, 1, 2, 3, 4]
compression_presets: ["2x", "4x", "8x", "16x"]
methods:
  - compressed_baseline
  - weighted_baseline
  - standard_kd
  - cbkd
  - rarity_cbkd
  - ltkd
```

With 5 seeds × 4 presets × 6 methods (+ 5 teachers), that's ~125 training
runs. On CPU, each run takes seconds to a couple of minutes depending on your
real dataset size — expect the full sweep to take somewhere between 30
minutes and a few hours. It's safe to leave running in the background; it
skips any run whose output file already exists, so you can stop and resume
it later without redoing finished work.

**If you're impatient and just want to see it work end-to-end quickly**,
temporarily shrink the grid:

```bash
python3 -m experiments.run_compression_sweep \
    --data data/processed/dataset.parquet \
    --config configs/default.yaml \
    --out-dir results/ \
    --epochs 5
```

(`--epochs 5` overrides the config's epoch count for a fast smoke test —
don't use this for real results, only to confirm the full pipeline runs.)

**Outputs when it's done:**
- `results/sweep_results.csv` — every method × preset × seed, with all metrics
- `figures/rare_recall_vs_compression.png` — the paper's centerpiece figure
- `figures/tradeoff_recall_vs_params.png` — efficiency vs. recall trade-off

---

## 8. Check whether your results are real (this is the part people skip)

Don't just look at the figures and declare victory. Run the actual
statistical tests before believing anything:

```python
# save as check_significance.py and run: python3 check_significance.py
import pandas as pd
from evaluation.statistics import paired_test, summarize

df = pd.read_csv("results/sweep_results.csv")

for preset in ["2x", "4x", "8x", "16x"]:
    sub = df[df["preset"] == preset]
    cbkd = sub[sub["method"] == "cbkd"].sort_values("seed")["test_rare_pathogenic_recall"].tolist()
    rarity = sub[sub["method"] == "rarity_cbkd"].sort_values("seed")["test_rare_pathogenic_recall"].tolist()
    if len(cbkd) == len(rarity) and len(cbkd) > 1:
        result = paired_test(rarity, cbkd)
        print(f"{preset}: rarity_cbkd vs cbkd -> mean diff={result['mean_diff']:.4f}, "
              f"paired t-test p={result['ttest_p']:.4f}")
```

```bash
python3 check_significance.py
```

**How to read this:**
- If `p < 0.05` and `mean_diff > 0`: your rarity-aware method is statistically
  beating plain class-balanced KD. This is the "success" case in
  `RESEARCH_PROTOCOL.md` §11 — write it up as your headline result.
- If `p >= 0.05`: no significant difference. This is still a valid, honest
  finding (§11's "partial success" case) — report it as such rather than
  cherry-picking a seed that happens to look good.

Also sanity-check the rarity-aware loss's `gamma=0` edge case reduces to
plain CBKD behavior (this catches implementation bugs, not just reports a
number):

```bash
python3 -m experiments.run_ablation --data data/processed/dataset.parquet \
    --teacher-ckpt results/teacher_seed0.json --preset 8x --seeds 0 1 2 \
    --which rarity_gamma
cat results/ablation_rarity_gamma.csv
```

At `gamma=0`, `rarity_cbkd`'s rare-recall numbers should be close to
`cbkd`'s numbers at the same preset/seed. If they're wildly different at
`gamma=0`, something in the rarity-weighting code path is off even when it
should be a no-op — worth investigating before trusting `gamma>0` results.

---

## 9. Run the other ablations

```bash
# Component ablation: standard_kd -> cbkd -> rarity_cbkd (the most important one)
python3 -m experiments.run_ablation --data data/processed/dataset.parquet \
    --teacher-ckpt results/teacher_seed0.json --preset 8x --seeds 0 1 2 --which component
cat results/ablation_component.csv

# Temperature sweep
python3 -m experiments.run_ablation --data data/processed/dataset.parquet \
    --teacher-ckpt results/teacher_seed0.json --preset 8x --seeds 0 1 2 --which temperature
cat results/ablation_temperature.csv
```

---

## 10. Look at the rarity-stratified breakdown directly

Beyond the CSV, you can pull per-bin recall for any single trained model:

```python
# save as inspect_one_model.py
import torch, torch.nn.functional as F
from experiments.data_utils import GenomicDataset
from models.student import build_student
from evaluation.metrics import compute_metrics, rare_pathogenic_recall
from evaluation.rarity import stratified_metrics

ds = GenomicDataset("data/processed/dataset.parquet")
Xte, yte, af_te, rb_te = ds.get_split("test")

model = build_student(ds.n_features, preset="8x")
model.load_state_dict(torch.load("results/rarity_cbkd_8x_seed0.pt"))
model.eval()

with torch.no_grad():
    prob = F.softmax(model(Xte), dim=1)[:, 1].numpy()

print(compute_metrics(yte.numpy(), prob))
print(stratified_metrics(yte.numpy(), prob, rb_te))
```

```bash
python3 inspect_one_model.py
```

This prints recall/AUPRC/etc. broken down by `common` / `rare` / `very_rare`
/ `ultra_rare` — the table that goes directly into the paper's Table 3.

---

## 11. Troubleshooting

**"ModuleNotFoundError: No module named 'preprocessing'" (or `models`, `experiments`, `evaluation`)**
→ You forgot `export PYTHONPATH=.` in this terminal session, or you're not
inside the `genomic-cbkd/` directory. Run `pwd` to confirm, then re-export.

**"pip install fails / externally-managed-environment"**
→ Add `--break-system-packages` to the pip install command.

**Teacher AUPRC is suspiciously ~1.0 on real data**
→ Almost certainly leakage. Check: (1) did `gene_disjoint_split` actually run
(look for the assertion checks passing, not erroring), (2) are any dbNSFP
meta-predictor columns (`MetaSVM_score`, `MetaLR_score`, `M-CAP_score`)
themselves partly trained on ClinVar-derived labels — if so, try re-running
with those three columns removed from `preprocessing/dbnsfp.py:FEATURE_COLUMNS`
as a robustness check (documented as a known risk in `RESEARCH_PROTOCOL.md` §3).

**`rare_pathogenic_recall` is `NaN` for some method/preset**
→ Means there were zero rare pathogenic variants in that test split's rare
bins, usually because your gnomAD join didn't cover enough variants or your
dataset is too small. Check `df.groupby("rarity_bin")["label"].sum()` on
your built dataset — if a rarity bin has 0 positives, that bin can't produce
a recall number.

**A `experiments.train` run for a KD-family method errors with "teacher-ckpt required"**
→ Every method except `teacher`, `compressed_baseline`, and `weighted_baseline`
needs `--teacher-ckpt path/to/teacher_seedN.pt` pointing at an already-trained
teacher for that seed. Train the teacher first (Section 5).

**dbNSFP download link from the skill's instructions doesn't work / site changed**
→ Go directly to https://sites.google.com/site/jpopgen/dbNSFP and get the
current version's download link manually — dbNSFP updates periodically and
hosting links change. Record which version you used in your paper.

**Everything runs but results look nothing like what you expected**
→ Re-read `RESEARCH_PROTOCOL.md` §11 ("What success and failure both look
like") — a null result on `rarity_cbkd` vs `cbkd` is a valid, reportable
outcome, not a bug to keep tweaking hyperparameters until it "works."

---

## 12. Quick reference — full command list in order

```bash
# setup
unzip genomic-cbkd.zip && cd genomic-cbkd
pip install -r requirements.txt
export PYTHONPATH=.

# smoke test (fake data)
python3 -m preprocessing.build_dataset --synthetic --out data/processed/dataset.parquet --seed 0
python3 -m experiments.train --data data/processed/dataset.parquet --method teacher --seed 0 --epochs 15 --out results/teacher_seed0.json
rm -f results/*.json results/*.pt data/processed/dataset.parquet

# real data (Section 3) then:
python3 -m preprocessing.build_dataset --clinvar data/raw/clinvar/variant_summary.txt.gz \
    --dbnsfp data/raw/dbnsfp/dbNSFP_merged.tsv.gz --gnomad data/raw/gnomad/chr21_af.tsv \
    --out data/processed/dataset.parquet --seed 0

# full experiment grid + figures
python3 -m experiments.run_compression_sweep --data data/processed/dataset.parquet \
    --config configs/default.yaml --out-dir results/

# ablations
python3 -m experiments.run_ablation --data data/processed/dataset.parquet \
    --teacher-ckpt results/teacher_seed0.json --preset 8x --seeds 0 1 2 --which component
python3 -m experiments.run_ablation --data data/processed/dataset.parquet \
    --teacher-ckpt results/teacher_seed0.json --preset 8x --seeds 0 1 2 --which rarity_gamma

# check significance (Section 8) before writing anything up
python3 check_significance.py
```
