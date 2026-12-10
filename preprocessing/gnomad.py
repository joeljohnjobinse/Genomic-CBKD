"""
Extract allele frequency from a gnomAD export and join onto a variant table.

Assumes you've already exported gnomAD to a flat tsv/parquet with columns
chrom,pos,ref,alt,AF (e.g. via `bcftools query` on the gnomAD VCF, or a Hail
Table export). This module does not parse raw gnomAD VCFs directly -- that
step is dataset-version-specific and best done once, outside Python, with
bcftools/Hail.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

# Rarity bins on population allele frequency. Treat this as an experimental
# variable (per the protocol) -- these are the defaults, not gospel.
DEFAULT_BINS = [
    (0.01, np.inf, "common"),        # AF >= 1%
    (0.001, 0.01, "rare"),           # 0.1% <= AF < 1%
    (0.0001, 0.001, "very_rare"),    # 0.01% <= AF < 0.1%
    (0.0, 0.0001, "ultra_rare"),     # AF < 0.01%, including AF == 0 (absent from gnomAD)
]


def load_gnomad_af(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, sep="\t")
    df = df.rename(columns={c: c.lower() for c in df.columns})
    df["af"] = pd.to_numeric(df["af"], errors="coerce")
    return df[["chrom", "pos", "ref", "alt", "af"]]


def assign_rarity_bin(af: pd.Series, bins=DEFAULT_BINS) -> pd.Series:
    af = af.fillna(0.0)
    labels = pd.Series(["ultra_rare"] * len(af), index=af.index)
    for lo, hi, name in bins:
        mask = (af >= lo) & (af < hi)
        labels[mask] = name
    return labels


def merge_with_gnomad(variants: pd.DataFrame, gnomad_af: pd.DataFrame) -> pd.DataFrame:
    """Left-join AF onto `variants`; variants absent from gnomAD get AF=0
    (i.e. treated as ultra-rare) -- document this choice in the paper."""
    out = variants.merge(gnomad_af, on=["chrom", "pos", "ref", "alt"], how="left")
    out["af"] = out["af"].fillna(0.0)
    out["rarity_bin"] = assign_rarity_bin(out["af"])
    return out
