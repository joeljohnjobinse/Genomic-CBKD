"""
Fetch ClinVar label + dbNSFP functional features + gnomAD allele frequency
directly from the MyVariant.info aggregator API, instead of downloading and
storing the raw ClinVar, dbNSFP, and gnomAD files locally.

Why this exists: ClinVar's raw dump is a few hundred MB, but dbNSFP is 10+ GB
uncompressed and gnomAD's exome VCFs add several more GB even for a handful
of chromosomes. MyVariant.info (https://myvariant.info, run by the BioThings
project) already merges dbNSFP, ClinVar, gnomAD (exome + genome), CADD, and
ExAC into one queryable service. This script pulls only the fields we need,
for only the chromosomes we care about, and writes directly to a parquet
file -- no multi-gigabyte intermediate files are ever written to disk.

Trade-offs vs. the raw-file pipeline (preprocessing/clinvar.py +
preprocessing/dbnsfp.py + preprocessing/gnomad.py), so you can decide which
approach fits your situation:

  Raw files (clinvar.py/dbnsfp.py/gnomad.py)      MyVariant.info (this script)
  ---------------------------------------------    -----------------------------
  10-20+ GB local disk needed                       ~0 GB (a few MB cache at most)
  You control exact ClinVar/dbNSFP/gnomAD versions   MyVariant.info's own release
                                                      cadence (usually current,
                                                      but you don't pin it yourself)
  Works fully offline once downloaded                Requires internet for every run
                                                      (though you should cache the
                                                      output parquet after one run)
  No rate limits                                     ~1,000 requests/day anonymous;
                                                      register a free API key for more
                                                      (see https://myvariant.info)
  One-time slow download, fast to rerun               Each build re-queries the API
                                                      unless you cache the parquet

Recommendation: run this once per chromosome set, cache the resulting
parquet, and treat it like any other "raw" input from then on -- you should
not need to re-fetch unless you change which chromosomes/genes you want.

Usage:
    python -m preprocessing.myvariant_fetch \
        --chromosomes 1 2 3 7 11 13 16 17 19 22 \
        --out data/processed/myvariant_variants.parquet

    # Quick offline test of the parsing logic only, no network calls:
    python -m preprocessing.myvariant_fetch --self-test
"""
from __future__ import annotations
import argparse
import time
import numpy as np
import pandas as pd

# Same feature set as preprocessing/dbnsfp.py, mapped to MyVariant.info's
# dbnsfp.* field names (dot notation, lowercase, no "_score" suffix on most).
# Keep this list in sync with preprocessing/dbnsfp.py:FEATURE_COLUMNS.
MYVARIANT_TO_LOCAL_FEATURES = {
    "dbnsfp.sift.score":                     "SIFT_score",
    "dbnsfp.polyphen2.hdiv.score":           "Polyphen2_HDIV_score",
    "dbnsfp.polyphen2.hvar.score":           "Polyphen2_HVAR_score",
    "cadd.raw":                              "CADD_raw",
    "cadd.phred":                            "CADD_phred",
    "dbnsfp.revel.score":                    "REVEL_score",
    "dbnsfp.metasvm.score":                  "MetaSVM_score",
    "dbnsfp.metalr.score":                   "MetaLR_score",
    "dbnsfp.m_cap.score":                    "M-CAP_score",
    "dbnsfp.gerp++.rs":                      "GERP++_RS",
    "dbnsfp.phylop.100way_vertebrate.score": "phyloP100way_vertebrate",
    "dbnsfp.phastcons.100way_vertebrate.score": "phastCons100way_vertebrate",
    "dbnsfp.fathmm-mkl.coding_score":        "fathmm-MKL_coding_score",
}

# Fields to request from the API in one shot (keeps each response small,
# which matters since you're paying for it in request quota either way).
REQUEST_FIELDS = ",".join([
    "chrom", "vcf.position", "vcf.ref", "vcf.alt",
    "clinvar.rcv.clinical_significance", "clinvar.gene.symbol",
    "gnomad_exome.af.af", "gnomad_genome.af.af",
] + list(MYVARIANT_TO_LOCAL_FEATURES.keys()))

PATHOGENIC_TERMS = {"pathogenic", "likely pathogenic", "pathogenic/likely pathogenic"}
BENIGN_TERMS = {"benign", "likely benign", "benign/likely benign"}


def _first(x):
    """MyVariant.info sometimes returns a list when multiple sub-records
    exist (e.g. multiple ClinVar RCV entries, or a dbnsfp field with
    multiple transcript-level scores). Take the first usable value rather
    than silently keeping a list where a python-docx.. er, a scalar float
    is expected."""
    if isinstance(x, list):
        for item in x:
            if item is not None:
                return item
        return None
    return x


def _dig(d, path: str):
    """Safely walk a dotted path through a nested dict, where MyVariant.info
    may return EITHER a dict OR a list-of-dicts at any level (this happens
    whenever a variant has multiple sub-records -- e.g. multiple ClinVar RCV
    submissions, multiple overlapping genes, or multiple transcript-level
    dbNSFP scores). At each step, if the current value is a list, take the
    first dict-shaped element before continuing the walk. Returns None if
    the path doesn't resolve to anything usable.

    This replaces naive `d.get("a").get("b")` chains, which crash with
    `AttributeError: 'list' object has no attribute 'get'` the moment any
    intermediate field comes back as a list instead of a dict -- which, in
    practice with the real API (not just the docs' simplified examples), is
    common rather than rare.
    """
    cur = d
    for part in path.split("."):
        if isinstance(cur, list):
            cur = next((item for item in cur if isinstance(item, dict)), None)
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
    return _first(cur)


def parse_hit(hit: dict) -> dict | None:
    """Convert one MyVariant.info JSON hit into a flat row matching the
    schema the rest of the pipeline (preprocessing/build_dataset.py,
    experiments/data_utils.py) expects. Returns None if the hit doesn't
    have a usable ClinVar pathogenic/benign label."""
    sig_raw = _dig(hit, "clinvar.rcv.clinical_significance")
    if not sig_raw:
        return None
    sig = str(sig_raw).strip().lower()
    if sig in PATHOGENIC_TERMS:
        label = 1
    elif sig in BENIGN_TERMS:
        label = 0
    else:
        return None  # VUS, conflicting, or anything else -- excluded, matches clinvar.py's default behavior

    gene = _dig(hit, "clinvar.gene.symbol")

    chrom = str(_dig(hit, "chrom") or hit.get("chrom", "")).replace("chr", "")
    pos = _dig(hit, "vcf.position")
    ref = _dig(hit, "vcf.ref")
    alt = _dig(hit, "vcf.alt")
    if not (chrom and pos and ref and alt):
        return None

    af = _dig(hit, "gnomad_exome.af.af")
    if af is None:
        af = _dig(hit, "gnomad_genome.af.af")
    af = float(af) if af is not None else 0.0  # absent from gnomAD -> treated as ultra-rare, same convention as gnomad.py

    row = {
        "chrom": chrom, "pos": int(pos), "ref": ref, "alt": alt,
        "gene": gene or "UNKNOWN", "label": label, "af": af,
    }
    for api_field, local_name in MYVARIANT_TO_LOCAL_FEATURES.items():
        row[local_name] = _dig(hit, api_field)
    return row


def fetch_chromosomes(chromosomes: list[str], email: str | None = None,
                       batch_pause: float = 0.2) -> pd.DataFrame:
    """Query MyVariant.info for every ClinVar-labeled variant on the given
    chromosomes, streaming results in blocks of 1000 (the API's page size)
    and flushing straight into an in-memory list -- never writing raw JSON
    to disk. For a realistic ClinVar-sized result set (tens of thousands of
    variants per chromosome at most) this comfortably fits in RAM; if you
    push this to whole-genome scale, switch the `rows.append` below to an
    incremental parquet writer instead.
    """
    import myvariant
    mv = myvariant.MyVariantInfo()

    rows = []
    for chrom in chromosomes:
        query = f"chrom:{chrom} AND _exists_:clinvar"
        print(f"Querying chromosome {chrom} ...")
        hits = mv.query(query, fields=REQUEST_FIELDS, fetch_all=True, email=email)
        n_chrom = 0
        for hit in hits:
            row = parse_hit(hit)
            if row is not None:
                rows.append(row)
                n_chrom += 1
        print(f"  chromosome {chrom}: {n_chrom} labeled variants")
        time.sleep(batch_pause)  # be polite to the free public API

    return pd.DataFrame(rows)


def self_test():
    """Offline check of parse_hit() against a hand-built example matching
    MyVariant.info's documented response schema (see the field examples in
    https://docs.myvariant.info/en/latest/doc/data.rst and
    variant_annotation_service.rst). Run this before your first real fetch
    to confirm the parsing logic works in your environment, no network
    access required."""
    mock_hit = {
        "_id": "chr17:g.43094692G>A",
        "chrom": "17",
        "vcf": {"position": 43094692, "ref": "G", "alt": "A"},
        "clinvar": {
            "rcv": {"clinical_significance": ["Pathogenic"]},
            "gene": {"symbol": "BRCA1"},
        },
        "gnomad_exome": {"af": {"af": 0.0000123}},
        "dbnsfp": {
            "sift": {"score": 0.01},
            "polyphen2": {"hdiv": {"score": 0.98}, "hvar": {"score": 0.95}},
            "revel": {"score": 0.87},
            "metasvm": {"score": 0.9},
            "metalr": {"score": 0.8},
            "m_cap": {"score": 0.7},
            "phylop": {"100way_vertebrate": {"score": 5.2}},
            "phastcons": {"100way_vertebrate": {"score": 0.95}},
        },
        "cadd": {"raw": 4.8, "phred": 29.0},
    }
    row = parse_hit(mock_hit)
    assert row is not None, "self-test failed: parse_hit returned None for a valid pathogenic hit"
    assert row["label"] == 1
    assert row["chrom"] == "17"
    assert row["gene"] == "BRCA1"
    assert abs(row["af"] - 0.0000123) < 1e-9
    assert row["SIFT_score"] == 0.01
    assert row["CADD_phred"] == 29.0

    mock_benign = dict(mock_hit)
    mock_benign["clinvar"] = {"rcv": {"clinical_significance": ["Benign"]}, "gene": {"symbol": "BRCA1"}}
    row_b = parse_hit(mock_benign)
    assert row_b["label"] == 0

    mock_vus = dict(mock_hit)
    mock_vus["clinvar"] = {"rcv": {"clinical_significance": ["Uncertain significance"]}, "gene": {"symbol": "BRCA1"}}
    assert parse_hit(mock_vus) is None, "self-test failed: VUS should be excluded, not labeled"

    # Regression test for the real bug hit in practice: MyVariant.info returns
    # clinvar.rcv as a LIST OF DICTS (one per ClinVar submission) whenever a
    # variant has more than one submitter -- this is common, not an edge case.
    mock_multi_rcv = dict(mock_hit)
    mock_multi_rcv["clinvar"] = {
        "rcv": [
            {"clinical_significance": "Pathogenic", "accession": "RCV000012345"},
            {"clinical_significance": "Pathogenic", "accession": "RCV000067890"},
        ],
        "gene": {"symbol": "BRCA1"},
    }
    row_multi = parse_hit(mock_multi_rcv)
    assert row_multi is not None, "self-test failed: list-valued clinvar.rcv crashed or was dropped"
    assert row_multi["label"] == 1, "self-test failed: list-valued clinvar.rcv did not parse to pathogenic"

    # Same list-vs-dict issue can happen for clinvar.gene (multiple overlapping
    # genes) -- confirm this doesn't crash either.
    mock_multi_gene = dict(mock_hit)
    mock_multi_gene["clinvar"] = {
        "rcv": {"clinical_significance": "Pathogenic"},
        "gene": [{"symbol": "BRCA1"}, {"symbol": "BRCA1-AS1"}],
    }
    row_gene = parse_hit(mock_multi_gene)
    assert row_gene is not None
    assert row_gene["gene"] == "BRCA1", "self-test failed: list-valued clinvar.gene should take the first entry"

    mock_no_af = dict(mock_hit)
    del mock_no_af["gnomad_exome"]
    row_no_af = parse_hit(mock_no_af)
    assert row_no_af["af"] == 0.0, "self-test failed: missing AF should default to 0.0 (ultra-rare), not crash"

    print("All self-tests passed. parse_hit() is working correctly offline.")
    print("Sample parsed row:", row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chromosomes", nargs="+",
                     default=["1", "2", "3", "7", "11", "13", "16", "17", "19", "22"])
    ap.add_argument("--out", default="data/processed/myvariant_variants.parquet")
    ap.add_argument("--email", default=None,
                     help="Optional; MyVariant.info asks regular users to identify "
                          "themselves so they can track usage -- not required, but polite.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--self-test", action="store_true",
                     help="Run offline parsing self-test only, no network calls.")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    df = fetch_chromosomes(args.chromosomes, email=args.email)

    # Finish the job: same rarity-binning and gene-disjoint splitting the
    # raw-file pipeline (preprocessing/build_dataset.py) applies, reused
    # here rather than reimplemented, so this output is fully ready for
    # experiments/train.py with zero other code changes needed anywhere.
    from preprocessing.gnomad import assign_rarity_bin
    from preprocessing.build_dataset import gene_disjoint_split

    df["rarity_bin"] = assign_rarity_bin(df["af"])
    df = gene_disjoint_split(df, seed=args.seed)

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"Saved {len(df)} labeled variants to {args.out}")
    print(df.groupby("split")["label"].agg(["count", "mean"]))
    print(df.groupby("rarity_bin")["label"].agg(["count", "mean"]))


if __name__ == "__main__":
    main()
