import os
import glob
import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS

TEXT_FOLDER = "D:/chatbot/clean_texts"      # Folder for storing plain text files
OUTPUT_IMG = "D:/chatbot/visualization/wordcloud_clean.png"  # Word cloud save path


# Stopword configuration
custom_stopwords = set(STOPWORDS)

extra_stopwords = {
    "will", "shall", "can", "could", "would", "should",
    "may", "might", "must", "do", "does", "did",
    "have", "has", "had",
    "the", "a", "an", "and", "or", "but",
    "in", "on", "at", "for", "to", "from", "with", "without",
    "of", "by", "about", "as", "is", "are", "was", "were", "be",
    "this", "that", "these", "those",
    "it", "its", "he", "she", "they", "them", "we", "us", "you", "your",
    "not", "no", "yes", "if", "then", "than", "so", "because",
    "use", "used", "using", "uses", "need", "include", "nan", "nan nan", "within", "e g", "following", "working", "ensure"
}

scientific_stopwords = {
    "data", "dataset", "information", "analysis", "result", "results",
    "method", "methods", "methodology", "approach",
    "study", "research", "paper", "article", "report",
    "experiment", "experiments", "experimental",
    "observation", "observations",
    "model", "models", "system", "systems",
    "conclusion", "conclusions", "finding", "findings",
    "introduction", "background", "related", "work",
    "discussion", "summary", "future", "perspective",
    "objective", "aim", "goal", "purpose",
    "theory", "theoretical", "framework",
    "case", "cases", "example", "examples",
}

custom_stopwords.update(extra_stopwords)
custom_stopwords.update(scientific_stopwords)

# Merge all clean text
all_texts = []

for txt_file in glob.glob(os.path.join(TEXT_FOLDER, "*.txt")):
    try:
        with open(txt_file, "r", encoding="utf-8") as f:
            text = f.read()
            if text.strip():
                all_texts.append(text.strip())
    except Exception as e:
        print(f" Failed to read {txt_file}: {e}")

combined_text = " ".join(all_texts)


# Generate word cloud
os.makedirs(os.path.dirname(OUTPUT_IMG), exist_ok=True)

wordcloud = WordCloud(
    width=1200,
    height=800,
    background_color="white",
    stopwords=custom_stopwords
).generate(combined_text)

plt.figure(figsize=(12, 8))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")

# save
wordcloud.to_file(OUTPUT_IMG)
print(f" Wordcloud image saved to {OUTPUT_IMG}")

plt.show()
