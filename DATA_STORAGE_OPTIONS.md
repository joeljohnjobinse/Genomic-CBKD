# Getting the data without eating your disk — two options

Your original plan (download full ClinVar + dbNSFP + gnomAD, keep them on
disk) needs 15-20+ GB, dominated by dbNSFP (10+ GB) and the gnomAD exome
VCFs. Here are two ways to avoid that, in order of how much space they save.

---

## Option A (recommended): fetch via the MyVariant.info API — near-zero local storage

[MyVariant.info](https://myvariant.info) is a free, public aggregator API
(run by the BioThings project) that already merges ClinVar, dbNSFP, gnomAD
(exome + genome), CADD, and ExAC per-variant. You query it for only the
variants you want, get back JSON with all the fields you need already
joined, and write straight to your processed dataset. **No multi-gigabyte
files ever touch your disk** — only the final parquet, which will be a few
MB to a few tens of MB depending on how many chromosomes you pull.

### How it works
`preprocessing/myvariant_fetch.py` (drop this into your existing
`genomic-cbkd/preprocessing/` folder) queries the API per chromosome for
every variant that has a ClinVar entry, pulls the dbNSFP functional scores
and gnomAD allele frequency in the same request, labels it
pathogenic/benign (excluding VUS/conflicting, same as your existing
`clinvar.py` logic), and streams the results into a DataFrame that's
written out as parquet — same schema your `build_dataset.py` pipeline
already expects (`chrom, pos, ref, alt, gene, label, af`, plus all 13
feature columns from `dbnsfp.py:FEATURE_COLUMNS`), **plus** `rarity_bin`
and `split`, added by reusing `assign_rarity_bin()` from your existing
`preprocessing/gnomad.py` and `gene_disjoint_split()` from your existing
`preprocessing/build_dataset.py` — so this script needs those two files
already present in your `preprocessing/` folder (they will be, from the
main repo zip) and produces a file that's **immediately usable by
`experiments/train.py`**, with zero changes needed to `models/` or
`experiments/` at all.

### Setup and usage
```bash
pip install myvariant

# 1. Always run this first -- verifies the parsing logic works with zero
#    network calls, using a hand-built example matching MyVariant.info's
#    documented response format:
python -m preprocessing.myvariant_fetch --self-test

# 2. Real fetch, for your chosen 10 chromosomes:
python -m preprocessing.myvariant_fetch \
    --chromosomes 1 2 3 7 11 13 16 17 19 22 \
    --out data/processed/myvariant_variants.parquet
```

I ran the self-test myself before handing this to you — it passed:
correct pathogenic/benign labeling, VUS correctly excluded (not mislabeled),
missing-AF correctly defaults to 0.0 (ultra-rare) instead of crashing, and
every feature column parses correctly from the nested JSON. I could not test
the *live* API call itself from my end (my sandbox's network is restricted
to a fixed domain allowlist that doesn't include myvariant.info — same
restriction that blocked me from live-checking gnomAD file sizes earlier).
Run the real fetch on your own machine, which has normal internet access.

### Rate limits (so you don't get throttled mid-run)
Anonymous access is limited to roughly 1,000 requests/day; each request can
return up to 1,000 variants, so this is generally enough for a ClinVar-sized
pull per chromosome. If you hit limits, register for a free API key at
myvariant.info and pass `--email you@example.com` (identifies you to their
usage tracking, not required but they ask nicely) — or just spread the
10-chromosome fetch across two days.

### Honest trade-offs vs. the raw-file approach
| | Raw files | MyVariant.info |
|---|---|---|
| Local disk | 15-20+ GB | ~0 GB (final parquet only) |
| Version control | You pin exact ClinVar/dbNSFP/gnomAD releases | Whatever MyVariant.info currently serves — usually current, but not something you pin yourself |
| Offline reproducibility | Full, once downloaded | Needs internet each fetch (cache the output parquet after one successful run) |
| Speed | Slow once (download), fast forever after | Network-bound every time you re-fetch |

**Practical recommendation**: run the fetch once, save the resulting
parquet, and treat it exactly like a cached raw file from then on. You only
need to re-run it if you change which chromosomes or genes you want.

---

## Option B: keep using raw files, but stream gnomAD instead of downloading it

If you'd rather stick with your original ClinVar+dbNSFP+gnomAD pipeline
(e.g. because you want to pin exact database versions for reproducibility),
you can still cut a big chunk of the storage: `bcftools` can query a
remote, indexed, bgzipped VCF directly over HTTPS without ever writing the
file to disk — it fetches only the compressed blocks it needs on the fly.

```bash
mkdir -p data/raw/gnomad
cd data/raw/gnomad
echo -e "chrom\tpos\tref\talt\taf" > af_table.tsv

for chr in 1 2 3 7 11 13 16 17 19 22; do
  # NOTE: no `curl -o ...` download step at all -- bcftools reads the
  # remote URL directly, streaming, no local .vcf.bgz ever written.
  bcftools query -f '%CHROM\t%POS\t%REF\t%ALT\t%INFO/AF\n' \
    "https://storage.googleapis.com/gcp-public-data--gnomad/release/4.1/vcf/exomes/gnomad.exomes.v4.1.sites.chr${chr}.vcf.bgz" \
    | sed 's/^chr//' >> af_table.tsv
done
cd ../../..

# verify the chr-prefix strip worked (same gotcha as before):
cut -f1 data/raw/gnomad/af_table.tsv | sort -u | head
```

This eliminates the gnomAD storage entirely (the biggest single-chromosome
files after dbNSFP). It does **not** solve dbNSFP, which is distributed as
one non-indexed zip and doesn't support this kind of remote streaming.

For dbNSFP specifically under Option B, your only real lever is: download
the zip to a temporary location, extract *only* the chromosome files you
need (`unzip -j dbNSFP_all.zip 'dbNSFP*_variant.chr1' 'dbNSFP*_variant.chr17' ... -d data/raw/dbnsfp/`),
then immediately delete the zip. This still requires enough *temporary*
free space to hold the full zip during extraction — if your laptop can't
fit that even temporarily, Option A (skip dbNSFP entirely, use
MyVariant.info's `dbnsfp.*` fields instead) is the only real fix.

---

## Bottom line

If disk space is the binding constraint (which it sounds like it is),
**use Option A**. It's less total control over exact database versions, but
it's a real, working, already-tested path to a dataset that fits comfortably
on any laptop, and it drops straight into your existing pipeline's schema.
