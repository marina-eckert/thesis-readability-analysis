import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu

df = pd.read_csv("results/all_metrics.csv")

# Summary table: mean, std, 95% CI for FRE by source
def ci95(x):
    return 1.96 * x.std() / np.sqrt(len(x))

summary = df.groupby("source")["fre"].agg(mean="mean", std="std").round(2)
summary["ci95"] = df.groupby("source")["fre"].apply(ci95).round(2)
summary = summary.sort_values("mean", ascending=False)
print("=== FRE Summary by source ===")
print(summary.to_string())
summary.to_csv("results/summary_fre.csv")

# Multi-metric summary
metrics = ["fre", "fkgl", "gfi", "smog", "cli", "ari", "msl", "ttr", "lfv", "mwl"]
multi = df.groupby("source")[metrics].mean().round(2)
multi.to_csv("results/summary_all_metrics.csv")
print("\n=== All metrics by source ===")
print(multi.to_string())

# Summary by source type
print("\n=== FRE by source type ===")
print(df.groupby("source_type")["fre"].agg(["mean", "std", "count"]).round(2))

# Summary by model (LLM only)
llm_df = df[df.source_type == "LLM"]
print("\n=== FRE by model (LLM only) ===")
print(llm_df.groupby("model")["fre"].agg(["mean", "std"]).round(2))

# Effect of prompt verb
print("\n=== FRE by prompt verb (LLM only) ===")
print(llm_df.groupby("verb")["fre"].agg(["mean", "std"]).round(2))

# Effect of audience level
print("\n=== FRE by audience level (LLM only) ===")
print(llm_df.groupby("level")["fre"].agg(["mean", "std"]).round(2))

# Pairwise Mann-Whitney U with Bonferroni correction
sources = df["source"].unique()
pairs = [(s1, s2) for i, s1 in enumerate(sources) for s2 in sources[i + 1:]]
n_comparisons = len(pairs)
results = []

for s1, s2 in pairs:
    g1 = df[df.source == s1]["fre"].dropna()
    g2 = df[df.source == s2]["fre"].dropna()
    if len(g1) < 3 or len(g2) < 3:
        continue
    stat, p = mannwhitneyu(g1, g2, alternative="two-sided")
    p_corrected = min(p * n_comparisons, 1.0)
    r = 1 - (2 * stat) / (len(g1) * len(g2))
    results.append({
        "source_1":    s1,
        "source_2":    s2,
        "U":           round(stat, 1),
        "p_raw":       round(p, 4),
        "p_corrected": round(p_corrected, 4),
        "significant": p_corrected < 0.05,
        "effect_r":    round(abs(r), 3),
    })

stats_df = pd.DataFrame(results)
stats_df.to_csv("results/pairwise_tests.csv", index=False)

sig = stats_df[stats_df.significant == True]
print(f"\n=== Significant pairs (FRE, Bonferroni-corrected) — {len(sig)} of {len(stats_df)} ===")
print(sig[["source_1", "source_2", "p_corrected", "effect_r"]].to_string())