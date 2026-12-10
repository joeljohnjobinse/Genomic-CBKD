"""
Extract functional-annotation feature columns from dbNSFP and join onto a
variant table keyed by (chrom,pos,ref,alt).

dbNSFP is large; do not load the whole file with pandas.read_csv without
chunking. This module streams it in chunks and only keeps rows whose
(chrom,pos,ref,alt) key is in the ClinVar set you already loaded.
"""
from __future__ import annotations
import pandas as pd

# A reasonable, commonly-used starter feature set. Extend as needed -- but
# write down exactly which columns you used, dbNSFP column names change
# slightly between versions.
FEATURE_COLUMNS = [
    "SIFT_score", "Polyphen2_HDIV_score", "Polyphen2_HVAR_score",
    "CADD_raw", "CADD_phred", "REVEL_score", "MetaSVM_score", "MetaLR_score",
    "M-CAP_score", "GERP++_RS", "phyloP100way_vertebrate",
    "phastCons100way_vertebrate", "fathmm-MKL_coding_score",
]
KEY_COLUMNS = ["#chr", "pos(1-based)", "ref", "alt"]


def load_dbnsfp_features(path: str, keys: pd.DataFrame, chunksize: int = 500_000) -> pd.DataFrame:
    """Stream dbNSFP and keep only rows matching `keys` (chrom,pos,ref,alt).

    `keys` should be the ClinVar table (or any variant table) with columns
    chrom, pos, ref, alt -- used to avoid loading the entire multi-GB file.
    """
    key_set = set(zip(keys["chrom"].astype(str), keys["pos"].astype(int),
                       keys["ref"], keys["alt"]))
    kept = []
    usecols = KEY_COLUMNS + FEATURE_COLUMNS
    for chunk in pd.read_csv(path, sep="\t", compression="infer",
                              usecols=lambda c: c in usecols,
                              chunksize=chunksize, low_memory=False, na_values=["."]):
        chunk = chunk.rename(columns={
            "#chr": "chrom", "pos(1-based)": "pos",
        })
        chunk["pos"] = chunk["pos"].astype(int)
        mask = list(zip(chunk["chrom"].astype(str), chunk["pos"], chunk["ref"], chunk["alt"]))
        chunk = chunk[[m in key_set for m in mask]]
        if len(chunk):
            kept.append(chunk)
    if not kept:
        return pd.DataFrame(columns=["chrom", "pos", "ref", "alt"] + FEATURE_COLUMNS)
    out = pd.concat(kept, ignore_index=True)
    for col in FEATURE_COLUMNS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.drop_duplicates(subset=["chrom", "pos", "ref", "alt"])
