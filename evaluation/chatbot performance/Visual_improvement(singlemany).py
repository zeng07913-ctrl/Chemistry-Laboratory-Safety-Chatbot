import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Original metrics
metrics = ["Precision", "Recall", "F1-score", "Accuracy", "BLEU", "Similarity", "ROUGE-L"]

# Table 1: single reference answer
table1 = {
    "Delimiter-based": [0.647, 0.620, 0.608, 0.468, 0.326, 0.854, 0.587],
    "Token-based":     [0.600, 0.543, 0.525, 0.389, 0.244, 0.804, 0.485]
}

# Table 2: multiple reference answers
table2 = {
    "Delimiter-based": [0.711, 0.697, 0.674, 0.542, 0.427, 0.902, 0.647],
    "Token-based":     [0.646, 0.607, 0.580, 0.450, 0.317, 0.856, 0.536]
}

df1 = pd.DataFrame(table1, index=metrics)
df2 = pd.DataFrame(table2, index=metrics)

# ===== 1. Grouped Bar Chart =====
x = np.arange(len(metrics))
width = 0.18

fig, ax = plt.subplots(figsize=(12,6))
ax.bar(x - 1.5*width, df1["Delimiter-based"], width, 
       label="Table 1 - Delimiter", color="skyblue")
ax.bar(x - 0.5*width, df1["Token-based"], width, 
       label="Table 1 - Token", color="orange")
ax.bar(x + 0.5*width, df2["Delimiter-based"], width, 
       label="Table 2 - Delimiter", color="lightgreen")
ax.bar(x + 1.5*width, df2["Token-based"], width, 
       label="Table 2 - Token", color="pink")

ax.set_ylabel("Score")
ax.set_title("Comparison of Table 1 (Single Answer) vs Table 2 (Multiple Answers)")
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()
plt.show()

# ===== 2. Improvement Bar Chart =====
improvement = df2 - df1
fig, ax = plt.subplots(figsize=(12,6))
ax.bar(x - 0.2, improvement["Delimiter-based"], width=0.4, label="Delimiter-based")
ax.bar(x + 0.2, improvement["Token-based"], width=0.4, label="Token-based")

ax.set_ylabel("Improvement (Table 2 - Table 1)")
ax.set_title("Performance Improvement with Multiple Reference Answers")
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.axhline(0, color="black", linewidth=0.8)
ax.legend()
plt.show()

# ===== 3. Radar Chart =====
def radar_chart(data1, data2, labels, title, legends):
    angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]  # close the radar plot
    
    fig, ax = plt.subplots(figsize=(8,8), subplot_kw=dict(polar=True))
    
    for d, l in zip([data1, data2], legends):
        stats = d.tolist()
        stats += stats[:1]
        ax.plot(angles, stats, label=l)
        ax.fill(angles, stats, alpha=0.25)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_title(title, y=1.1)
    ax.legend(loc="upper right", bbox_to_anchor=(1.2, 1.1))
    plt.show()

# Radar chart for delimiter-based
radar_chart(df1["Delimiter-based"], df2["Delimiter-based"], metrics,
            "Radar Chart: Delimiter-based Chatbot", ["Table 1", "Table 2"])

# Radar chart for token-based
radar_chart(df1["Token-based"], df2["Token-based"], metrics,
            "Radar Chart: Token-based Chatbot", ["Table 1", "Table 2"])
