"""
End-to-end dataset construction: ClinVar labels + dbNSFP features + gnomAD
rarity, gene-disjoint train/val/test split, saved as a single parquet.

Real-data mode:
    python -m preprocessing.build_dataset \
        --clinvar data/raw/clinvar/variant_summary.txt.gz \
        --dbnsfp data/raw/dbnsfp/dbNSFP_merged.tsv.gz \
        --gnomad data/raw/gnomad/af_table.parquet \
        --out data/processed/dataset.parquet

Synthetic mode (no downloads needed -- for pipeline testing / demos / CI):
    python -m preprocessing.build_dataset --synthetic --out data/processed/dataset.parquet
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from preprocessing.clinvar import load_clinvar
from preprocessing.dbnsfp import load_dbnsfp_features, FEATURE_COLUMNS
from preprocessing.gnomad import load_gnomad_af, merge_with_gnomad


def make_synthetic(n=20000, n_genes=400, seed=0) -> pd.DataFrame:
    """Generates a dataset with the SAME schema and the SAME qualitative
    structure the real pipeline produces: imbalanced pathogenic/benign
    labels, features correlated with label, and a long-tailed allele-
    frequency distribution where rarity correlates with pathogenicity
    (biologically realistic: purifying selection keeps pathogenic alleles
    rare). This is for testing code end-to-end, NOT for the paper's results.
    """
    rng = np.random.default_rng(seed)
    genes = [f"GENE{i}" for i in range(n_genes)]
    gene = rng.choice(genes, size=n)

    # ~12% pathogenic overall, consistent with ClinVar's real-world imbalance.
    label = rng.binomial(1, 0.12, size=n)

    # Allele frequency: pathogenic variants skew rarer (purifying selection).
    af = np.where(
        label == 1,
        rng.exponential(scale=0.0005, size=n),
        rng.exponential(scale=0.02, size=n),
    )
    af = np.clip(af, 0, 0.5)

    # Functional scores: correlated with label + noise, roughly dbNSFP-like ranges.
    def score(mean_path, mean_benign, sd, lo, hi):
        base = np.where(label == 1, mean_path, mean_benign)
        return np.clip(rng.normal(base, sd, size=n), lo, hi)

    feats = {
        "SIFT_score": score(0.02, 0.4, 0.15, 0, 1),
        "Polyphen2_HDIV_score": score(0.85, 0.2, 0.2, 0, 1),
        "Polyphen2_HVAR_score": score(0.8, 0.2, 0.2, 0, 1),
        "CADD_raw": score(4.5, 0.5, 1.5, -2, 10),
        "CADD_phred": score(28, 8, 6, 0, 50),
        "REVEL_score": score(0.75, 0.15, 0.2, 0, 1),
        "MetaSVM_score": score(0.6, -0.6, 0.5, -2, 2),
        "MetaLR_score": score(0.7, 0.2, 0.2, 0, 1),
        "M-CAP_score": score(0.7, 0.1, 0.2, 0, 1),
        "GERP++_RS": score(4.5, 1.0, 1.5, -12, 6),
        "phyloP100way_vertebrate": score(4.0, 0.5, 1.5, -20, 10),
        "phastCons100way_vertebrate": score(0.9, 0.3, 0.2, 0, 1),
        "fathmm-MKL_coding_score": score(0.8, 0.2, 0.2, 0, 1),
    }
    df = pd.DataFrame(feats)
    df["chrom"] = rng.integers(1, 23, size=n).astype(str)
    df["pos"] = rng.integers(1, 250_000_000, size=n)
    df["ref"] = rng.choice(list("ACGT"), size=n)
    df["alt"] = rng.choice(list("ACGT"), size=n)
    df["gene"] = gene
    df["af"] = af
    df["label"] = label
    return df


def build_real(clinvar_path, dbnsfp_path, gnomad_path, min_stars=1) -> pd.DataFrame:
    cv = load_clinvar(clinvar_path, min_stars=min_stars)
    feats = load_dbnsfp_features(dbnsfp_path, keys=cv)
    merged = cv.merge(feats, on=["chrom", "pos", "ref", "alt"], how="inner")
    gnomad_af = load_gnomad_af(gnomad_path)
    merged = merge_with_gnomad(merged, gnomad_af)
    return merged


def gene_disjoint_split(df: pd.DataFrame, val_frac=0.15, test_frac=0.15, seed=0):
    """Ensures no gene appears in more than one split -- prevents leakage
    from near-duplicate variants within the same gene."""
    gss1 = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    trainval_idx, test_idx = next(gss1.split(df, groups=df["gene"]))
    trainval = df.iloc[trainval_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_frac / (1 - test_frac), random_state=seed)
    train_idx, val_idx = next(gss2.split(trainval, groups=trainval["gene"]))
    train = trainval.iloc[train_idx].copy()
    val = trainval.iloc[val_idx].copy()
    test = df.iloc[test_idx].copy()
    train["split"], val["split"], test["split"] = "train", "val", "test"
    out = pd.concat([train, val, test], ignore_index=True)
    assert set(train["gene"]) & set(val["gene"]) == set()
    assert set(train["gene"]) & set(test["gene"]) == set()
    assert set(val["gene"]) & set(test["gene"]) == set()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--clinvar", default=None)
    ap.add_argument("--dbnsfp", default=None)
    ap.add_argument("--gnomad", default=None)
    ap.add_argument("--min-stars", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.synthetic:
        df = make_synthetic(seed=args.seed)
    else:
        assert args.clinvar and args.dbnsfp and args.gnomad, \
            "Provide --clinvar --dbnsfp --gnomad, or use --synthetic"
        df = build_real(args.clinvar, args.dbnsfp, args.gnomad, min_stars=args.min_stars)

    from preprocessing.gnomad import assign_rarity_bin
    df["rarity_bin"] = assign_rarity_bin(df["af"])
    df = gene_disjoint_split(df, seed=args.seed)

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"Saved {len(df)} variants to {args.out}")
    print(df.groupby("split")["label"].agg(["count", "mean"]))
    print(df.groupby("rarity_bin")["label"].agg(["count", "mean"]))


if __name__ == "__main__":
    main()
