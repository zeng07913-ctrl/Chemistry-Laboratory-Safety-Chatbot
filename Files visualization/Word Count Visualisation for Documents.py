import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 

# Input
INPUT_FOLDER = "D:/chatbot/clean_texts"
summary_file = os.path.join(INPUT_FOLDER, "summary.csv")

# Output
OUTPUT_FOLDER = "D:/chatbot/visualization"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# read summary.csv
df = pd.read_csv(summary_file)


# Visualisation section
# Statistical information
stats_data = [
    ["Total files", 178],
    ["Total words", 335160],
    ["Avg words/file", 1882.92],
    ["Median words", 908],
    ["Min words", 46],
    ["Max words", 35186]
]

# Histogram + KDE curve
plt.figure(figsize=(8, 5))
sns.histplot(df["word_count"], bins=20, kde=True, color="skyblue", edgecolor="black")

plt.title("Word Count Distribution with Density Curve")
plt.xlabel("Word Count")
plt.ylabel("Number of Documents")

# Add a table 
table = plt.table(
    cellText=stats_data,
    colLabels=None,
    cellLoc='left',
    colWidths=[0.3, 0.2],
    loc='upper right',
    bbox=[0.65, 0.6, 0.3, 0.35]  # [x0, y0, width, height]
)

# Table
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 1.5) 

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_FOLDER, "word_count_histogram_kde_with_table.png"), dpi=300, bbox_inches="tight")
plt.show()

# Boxplot
plt.figure(figsize=(6, 5))
plt.boxplot(df["word_count"], vert=True, patch_artist=True)
plt.title("Word Count Boxplot")
plt.ylabel("Word Count")
plt.savefig(os.path.join(OUTPUT_FOLDER, "word_count_boxplot.png"), dpi=300, bbox_inches="tight")
plt.close()

