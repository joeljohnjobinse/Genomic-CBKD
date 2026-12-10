# Data sources and download instructions

This project merges three public, free resources. None of them are redistributed
in this repo — you download them yourself and point the preprocessing scripts at
the local files. Approximate sizes and versions as of mid-2026 below; always note
the exact release version you used in the paper (reviewers will ask).

## 1. ClinVar (labels)
- Source: NCBI ClinVar FTP, `variant_summary.txt.gz`
  https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz
- Gives: variant ID, gene, clinical significance (Pathogenic / Likely pathogenic /
  Benign / Likely benign / VUS / conflicting), review status (star rating),
  chromosome, position, ref/alt allele.
- Filtering you must do:
  - Keep only variants with review status >= 1 star (avoid single-submitter,
    no-assertion-criteria records) — document this threshold explicitly.
  - Collapse Likely pathogenic -> Pathogenic and Likely benign -> Benign, OR
    keep 4-way and treat as ordinal — pick one and justify it in the paper.
  - Drop VUS and conflicting-interpretation records for the primary analysis;
    optionally keep them for a robustness check.
  - Record the ClinVar release date/version — label churn between versions is
    a known confound.

## 2. dbNSFP (functional annotation features)
- Source: https://sites.google.com/site/jpopgen/dbNSFP (academic license, free)
- Gives: per-variant functional prediction scores (SIFT, PolyPhen-2, CADD,
  REVEL, MetaSVM, MetaLR, M-CAP, GERP++, phyloP, phastCons, etc.) — these
  become your model's input features.
- Practical note: dbNSFP is large (tens of GB uncompressed). Only extract the
  columns you need, and only for chromosome positions present in your ClinVar
  set (join on chrom/pos/ref/alt) rather than loading the whole file.

## 3. gnomAD (allele frequency / rarity)
- Source: https://gnomad.broadinstitute.org/downloads (VCF or Hail Table)
- Gives: population allele frequency (AF) — this is what defines "rare" vs
  "common" and is the axis your rarity-stratified evaluation is built on.
- Use the joint/combined AF field unless you have a specific reason to use a
  single population's AF. Variants absent from gnomAD are ultra-rare by
  construction; decide up front how you'll encode "not observed" (e.g. AF=0
  vs. a missing-data flag) since this is exactly the class you care about.

## Join key
All three are joined on `(chrom, pos, ref, alt)` after normalizing indels
(left-align, trim) — use a consistent normalization tool (e.g. bcftools norm)
before joining, or you will silently lose matches.

## Local layout expected by preprocessing/build_dataset.py
```
data/raw/clinvar/variant_summary.txt.gz
data/raw/dbnsfp/<dbNSFP columns extracted to a tsv per chromosome or merged>
data/raw/gnomad/<extracted AF table, tsv or parquet>
```

## Leakage checklist (do this before you trust any result)
- No duplicate variant rows across train/val/test.
- No gene appearing in more than one split if you want gene-disjoint
  evaluation (recommended — default in `build_dataset.py`).
- ClinVar version pinned; re-running the pipeline later with a newer ClinVar
  dump will change labels for some variants.
