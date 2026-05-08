import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("results/all_metrics.csv")

# Color scheme by model
SOURCE_COLORS = {
    "yule":    "#4e9af1",
    "anderson":"#1a6bbf",
    "kracht":  "#0d3f7a",
    "wikipedia":"#aaaaaa",
    "gpt54":   "#f1a84e",
    "claude":  "#7bcf72",
    "gemini":  "#e05ccc",
}

def get_color(source):
    for key, color in SOURCE_COLORS.items():
        if source.startswith(key):
            return color
    return "#cccccc"

# --- Figure 1: Boxplot FRE by source type ---
order_type = ["Textbook", "Wikipedia", "LLM"]
fig, ax = plt.subplots(figsize=(8, 5))
data_by_type = [df[df.source_type == t]["fre"].values for t in order_type]
colors_type = ["#4e9af1", "#aaaaaa", "#f1a84e"]
bp = ax.boxplot(data_by_type, labels=order_type, patch_artist=True)
for patch, color in zip(bp["boxes"], colors_type):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)
ax.axhline(60, color="red",    linestyle="--", alpha=0.4, linewidth=1, label="FRE=60")
ax.axhline(30, color="orange", linestyle="--", alpha=0.4, linewidth=1, label="FRE=30")
ax.set_ylabel("Flesch Reading Ease")
ax.set_title("FRE by source type")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("results/fig1_boxplot_by_type.png", dpi=150)
print("Saved fig1_boxplot_by_type.png")

# --- Figure 2: Boxplot FRE by individual source ---
all_sources = sorted(df["source"].unique())
fig, ax = plt.subplots(figsize=(20, 5))
data_sources = [df[df.source == s]["fre"].values for s in all_sources]
colors_sources = [get_color(s) for s in all_sources]
bp = ax.boxplot(data_sources, labels=[s.replace("_", "\n") for s in all_sources],
                patch_artist=True)
for patch, color in zip(bp["boxes"], colors_sources):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)
ax.axhline(60, color="red",    linestyle="--", alpha=0.3, linewidth=1)
ax.axhline(30, color="orange", linestyle="--", alpha=0.3, linewidth=1)
ax.set_ylabel("Flesch Reading Ease")
ax.set_title("FRE by individual source")
plt.xticks(fontsize=7, rotation=30, ha="right")
plt.tight_layout()
plt.savefig("results/fig2_boxplot_by_source.png", dpi=150)
print("Saved fig2_boxplot_by_source.png")

# --- Figure 3: Effect of prompt verb (LLM only) ---
llm_df = df[df.source_type == "LLM"]
verb_level = llm_df.groupby(["verb", "level"])["fre"].mean().unstack()

fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(len(verb_level))
width = 0.35
ax.bar(x - width/2, verb_level["beginner"],      width, label="Beginner",
       color="#7bcf72", alpha=0.85)
ax.bar(x + width/2, verb_level["undergraduate"], width, label="Undergraduate",
       color="#3a9e32", alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(verb_level.index, fontsize=12)
ax.set_ylabel("Mean FRE")
ax.set_title("Effect of prompt verb on readability (LLM only)")
ax.legend()
plt.tight_layout()
plt.savefig("results/fig3_verb_effect.png", dpi=150)
print("Saved fig3_verb_effect.png")

# --- Figure 4: FRE by model (LLM only) ---
model_means = llm_df.groupby("model")["fre"].agg(["mean", "std"])
fig, ax = plt.subplots(figsize=(6, 4))
colors_model = [SOURCE_COLORS.get(m, "#cccccc") for m in model_means.index]
ax.bar(model_means.index, model_means["mean"],
       yerr=model_means["std"], capsize=5,
       color=colors_model, alpha=0.85)
ax.set_ylabel("Mean FRE")
ax.set_title("FRE by LLM model")
ax.set_ylim(0, 100)
plt.tight_layout()
plt.savefig("results/fig4_model_comparison.png", dpi=150)
print("Saved fig4_model_comparison.png")

# --- Figure 5: FRE heatmap topic x source (explain conditions only) ---
pivot_sources = [
    "yule", "anderson", "kracht", "wikipedia",
    "gpt54_explain_beginner",  "gpt54_explain_undergraduate",
    "claude_explain_beginner", "claude_explain_undergraduate",
    "gemini_explain_beginner", "gemini_explain_undergraduate",
]
pivot_sources = [s for s in pivot_sources if s in df["source"].unique()]
pivot = df[df.source.isin(pivot_sources)].pivot_table(
    values="fre", index="topic", columns="source"
)[pivot_sources]

fig, ax = plt.subplots(figsize=(15, 7))
im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn", vmin=20, vmax=75)
ax.set_xticks(range(len(pivot_sources)))
ax.set_xticklabels([s.replace("_", "\n") for s in pivot_sources], fontsize=8)
ax.set_yticks(range(len(pivot)))
ax.set_yticklabels(pivot.index, fontsize=9)
plt.colorbar(im, ax=ax, label="FRE")
ax.set_title("FRE heatmap: topic x source (explain conditions)")
for i in range(len(pivot)):
    for j in range(len(pivot_sources)):
        val = pivot.values[i, j]
        if not np.isnan(val):
            ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=7)
plt.tight_layout()
plt.savefig("results/fig5_heatmap.png", dpi=150)
print("Saved fig5_heatmap.png")

plt.show()