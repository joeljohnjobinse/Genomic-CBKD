import pandas as pd

df = pd.read_parquet("data/processed/myvariant_variants.parquet")
print(f"Total variants: {len(df)}")
print(f"af == 0.0 exactly: {(df['af']==0.0).sum()} ({(df['af']==0.0).mean()*100:.1f}%)")
print(f"af  > 0.0:         {(df['af']>0.0).sum()} ({(df['af']>0.0).mean()*100:.1f}%)")
print()

benign = df[df["label"] == 0]
path = df[df["label"] == 1]

print(f"Among BENIGN variants (n={len(benign)}):")
print(f"  af == 0.0: {(benign['af']==0.0).sum()} ({(benign['af']==0.0).mean()*100:.1f}% of benign)")
print(f"  af  > 0.0: {(benign['af']>0.0).sum()} ({(benign['af']>0.0).mean()*100:.1f}% of benign)")
print()
print(f"Among PATHOGENIC variants (n={len(path)}):")
print(f"  af == 0.0: {(path['af']==0.0).sum()} ({(path['af']==0.0).mean()*100:.1f}% of pathogenic)")
print(f"  af  > 0.0: {(path['af']>0.0).sum()} ({(path['af']>0.0).mean()*100:.1f}% of pathogenic)")
print()
print("Sample of 10 BENIGN variants with af==0.0 (spot-check these manually on gnomAD's")
print("browser at https://gnomad.broadinstitute.org/ -- a truly common benign variant")
print("should NOT show af=0 there if our extraction is working correctly):")
print(benign[benign["af"] == 0.0][["chrom", "pos", "ref", "alt", "gene"]].head(10).to_string(index=False))