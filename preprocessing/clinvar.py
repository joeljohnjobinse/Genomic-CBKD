"""
Parse ClinVar's variant_summary.txt.gz into a clean (chrom,pos,ref,alt,gene,label) table.

Usage:
    from preprocessing.clinvar import load_clinvar
    df = load_clinvar("data/raw/clinvar/variant_summary.txt.gz", min_stars=1)
"""
from __future__ import annotations
import pandas as pd

# ClinVar review status -> star rating, per NCBI's documented mapping.
REVIEW_STATUS_STARS = {
    "practice guideline": 4,
    "reviewed by expert panel": 3,
    "criteria provided, multiple submitters, no conflicts": 2,
    "criteria provided, conflicting interpretations": 1,
    "criteria provided, single submitter": 1,
    "no assertion criteria provided": 0,
    "no assertion provided": 0,
}

PATHOGENIC_LABELS = {"Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic"}
BENIGN_LABELS = {"Benign", "Likely benign", "Benign/Likely benign"}


def load_clinvar(path: str, min_stars: int = 1, collapse_likely: bool = True) -> pd.DataFrame:
    """Load and filter ClinVar variant_summary.txt.gz.

    Parameters
    ----------
    path : path to the gzipped ClinVar tab-delimited dump.
    min_stars : drop records with review status below this star rating.
    collapse_likely : merge "Likely pathogenic" -> "Pathogenic" and
        "Likely benign" -> "Benign". If False, keeps them as separate labels
        (useful for an ordinal-severity robustness check).
    """
    usecols = [
        "Type", "GeneSymbol", "ClinicalSignificance", "ReviewStatus",
        "Chromosome", "Start", "ReferenceAllele", "AlternateAllele",
        "Assembly", "VariationID",
    ]
    df = pd.read_csv(path, sep="\t", compression="infer", usecols=usecols, low_memory=False)

    df = df[df["Assembly"] == "GRCh38"].copy()
    df["stars"] = df["ReviewStatus"].str.lower().map(REVIEW_STATUS_STARS).fillna(0).astype(int)
    df = df[df["stars"] >= min_stars]

    df = df[df["ClinicalSignificance"].isin(PATHOGENIC_LABELS | BENIGN_LABELS)]
    if collapse_likely:
        df["label"] = df["ClinicalSignificance"].apply(
            lambda x: 1 if x in PATHOGENIC_LABELS else 0
        )
    else:
        # ordinal: 0=Benign,1=Likely benign,2=Likely pathogenic,3=Pathogenic
        order = {"Benign": 0, "Likely benign": 1, "Likely pathogenic": 2, "Pathogenic": 3}
        df = df[df["ClinicalSignificance"].isin(order)]
        df["label"] = df["ClinicalSignificance"].map(order)

    df = df.rename(columns={
        "Chromosome": "chrom", "Start": "pos",
        "ReferenceAllele": "ref", "AlternateAllele": "alt", "GeneSymbol": "gene",
    })
    df = df[df["ref"].ne("na") & df["alt"].ne("na")]
    df = df.drop_duplicates(subset=["chrom", "pos", "ref", "alt"])
    return df[["chrom", "pos", "ref", "alt", "gene", "label", "stars", "VariationID"]]
