import os
import glob
from docx import Document
import pdfplumber
import json
import re
import matplotlib.pyplot as plt

DOCS_PATH = "D:/chatbot/lab data"
CHUNKS_PATH = "D:/chatbot/chunksizedif/chunkChar512.json"
OUTPUT_IMG = "D:/chatbot/chunkvalue/coverage_barChar512.png"  # Save path

# Load chunks
with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
    chunks = json.load(f)

# Group chunks by file
file_chunks = {}
for chunk in chunks:
    file = chunk["metadata"]["source_file"]
    file_chunks.setdefault(file, []).append(chunk["content"])

# Read original file text
def read_file_text(filepath):
    ext = os.path.splitext(filepath)[-1].lower()
    text = ""
    if ext in [".docx", ".doc"]:
        doc = Document(filepath)
        # Body
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        text += "\n".join(paragraphs)
        # Tables
        for table in doc.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                if any(cells):
                    text += "\n" + " | ".join(cells)
    elif ext == ".pdf":
        with pdfplumber.open(filepath) as pdf:
            for page in pdf.pages:
                text += "\n" + page.extract_text() if page.extract_text() else ""
    elif ext in [".xls", ".xlsx", ".csv"]:
        # Simplified: return empty string, or use pandas for further reading
        text = ""
    else:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    return text

# Iterate through files and calculate coverage
coverage_results = {}

for filepath in glob.glob(os.path.join(DOCS_PATH, "*")):
    filename = os.path.basename(filepath)
    text = read_file_text(filepath)
    total_words = len(re.findall(r'\w+', text))
    if total_words == 0:
        continue
    covered_words = 0
    for chunk_text in file_chunks.get(filename, []):
        # Rough count: number of words in chunk, assuming full coverage
        covered_words += len(re.findall(r'\w+', chunk_text))
    coverage = min(covered_words / total_words, 1.0)
    coverage_results[filename] = {
        "total_words": total_words,
        "covered_words": covered_words,
        "coverage_ratio": coverage
    }

# Print statistics
for file, stats in coverage_results.items():
    print(f"{file}: {stats['coverage_ratio']*100:.2f}% coverage ({stats['covered_words']}/{stats['total_words']} words)")

# Average coverage
avg_coverage = sum([v["coverage_ratio"] for v in coverage_results.values()]) / len(coverage_results)
print(f"\n Average coverage: {avg_coverage*100:.2f}%")

# Visualize coverage ratio bar chart 
if coverage_results:
    # Sort by coverage ratio
    sorted_items = sorted(coverage_results.items(), key=lambda x: x[1]["coverage_ratio"])
    ratios = [item[1]["coverage_ratio"] for item in sorted_items]
    num_files = len(ratios)

    # Fixed figure size
    plt.figure(figsize=(12, 8))  # width=12, height=8 inches

    # Draw bars without filenames
    plt.barh(range(num_files), ratios, color="skyblue")
    plt.yticks([])  # Remove y-axis labels
    plt.xlabel("Coverage Ratio")
    plt.title("Chunk Coverage per File (Token)")

    # Average coverage reference line
    plt.axvline(avg_coverage, color='red', linestyle='--', label=f'Average: {avg_coverage*100:.2f}%')
    plt.legend()

    plt.tight_layout()
    plt.savefig(OUTPUT_IMG, dpi=300, bbox_inches="tight")
    plt.show()
    print(f" Coverage bar chart saved to {OUTPUT_IMG}")
