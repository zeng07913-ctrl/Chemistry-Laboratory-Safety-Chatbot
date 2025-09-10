import os
import matplotlib.pyplot as plt

# files
folder_path = r"D:/chatbot/lab data"

file_types = {
    ".docx": "Word",
    ".doc": "Word",
    ".pdf": "PDF",
    ".xlsx": "Excel",
    ".xls": "Excel",
}

# Statistical quantity
counts = {"Word": 0, "PDF": 0, "Excel": 0}

for file in os.listdir(folder_path):
    ext = os.path.splitext(file)[-1].lower()
    if ext in file_types:
        counts[file_types[ext]] += 1

# Pie chart
plt.figure(figsize=(6, 6))
total = sum(counts.values())
labels = [f"{key} ({value}, {value/total:.1%})" for key, value in counts.items()]

colors = ["skyblue", "lightgreen", "pink"]  # color
plt.pie(counts.values(), labels=labels, startangle=140, colors=colors)

title = "File Type Distribution in lab dataset"
plt.title(title)

# save
safe_title = title.replace(" ", "_").replace("/", "_")
output_path = os.path.join("D:/chatbot", f"{safe_title}.png")

plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.show()

print(f"Piechart saves: {output_path}")
