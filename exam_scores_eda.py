"""
Student Exam Scores - Exploratory Data Analysis
-----------------------------------------------
Computes summary statistics and plots distributions and
correlations for a student exam-scores dataset.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


DATA_PATH = "student_exam_scores.csv"


# ---------- Load ----------
data = pd.read_csv(DATA_PATH)
numeric_cols = data.select_dtypes(include="number").columns.tolist()


# ---------- Summary statistics ----------
summary = pd.DataFrame({
    "mean":     data[numeric_cols].mean().round(2),
    "variance": data[numeric_cols].var().round(2),
    "std":      data[numeric_cols].std().round(2),
    "min":      data[numeric_cols].min().round(2),
    "max":      data[numeric_cols].max().round(2),
})
print("Summary statistics\n" + "-" * 50)
print(summary, "\n")


# ---------- Histograms (one subplot per column) ----------
n = len(numeric_cols)
cols = 3
rows = int(np.ceil(n / cols))

fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
axes = axes.flatten()

for ax, col in zip(axes, numeric_cols):
    ax.hist(data[col], bins=15, color="steelblue",
            edgecolor="black", alpha=0.85)
    ax.set_title(f"Distribution of {col}")
    ax.set_xlabel(col)
    ax.set_ylabel("Frequency")
    ax.grid(alpha=0.3)

for ax in axes[n:]:
    ax.axis("off")

plt.suptitle("Student Exam Scores — Distributions", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig("histograms.png", dpi=120, bbox_inches="tight")
plt.show()


# ---------- Correlation heat-map ----------
corr = data[numeric_cols].corr()

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(n))
ax.set_yticks(range(n))
ax.set_xticklabels(numeric_cols, rotation=45, ha="right")
ax.set_yticklabels(numeric_cols)

for i in range(n):
    for j in range(n):
        v = corr.iloc[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                color="white" if abs(v) > 0.5 else "black")

plt.colorbar(im, ax=ax, label="Pearson correlation")
plt.title("Correlation between variables")
plt.tight_layout()
plt.savefig("correlation.png", dpi=120, bbox_inches="tight")
plt.show()
