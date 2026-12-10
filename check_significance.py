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
