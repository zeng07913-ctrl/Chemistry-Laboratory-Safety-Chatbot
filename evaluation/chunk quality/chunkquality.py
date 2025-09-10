import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# chunk results
INPUT_PATH = "D:/chatbot/chunksizedif/chunkToken512.json"
with open(INPUT_PATH, "r", encoding="utf-8") as f:
    all_chunks = json.load(f)

chunks = [c["content"] for c in all_chunks]

print(f"LOADING {len(chunks)} chunks")

# Length distribution
lengths = [len(c.split()) for c in chunks]
print("Length statistics:")
print(f"shortest chunk: {np.min(lengths)} words")
print(f"longest chunk: {np.max(lengths)} words")
print(f"average length: {np.mean(lengths):.2f} words")

plt.hist(lengths, bins=30, edgecolor="black")
plt.xlabel("Chunk Length (words)")
plt.ylabel("Frequency")
plt.title("Chunk Length Distribution by Token (512,100)")
plt.show()

# ===== 2. Redundancy (TF-IDF similarity) =====
vectorizer = TfidfVectorizer().fit(chunks)
tfidf_matrix = vectorizer.transform(chunks)
sim_matrix = cosine_similarity(tfidf_matrix)

sim_matrix_no_diag = sim_matrix - np.eye(len(chunks))
avg_similarity = np.mean(sim_matrix_no_diag)
print(f"Average redundancy (TF-IDF similarity): {avg_similarity:.3f}")

# ===== 3. Semantic coherence (adjacent chunk similarity) =====
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(chunks, convert_to_tensor=True)
embeddings_np = embeddings.cpu().numpy()

semantic_sim_matrix = cosine_similarity(embeddings_np)

neighbor_sims = []
for i in range(len(chunks) - 1):
    neighbor_sims.append(semantic_sim_matrix[i, i+1])

print(f"Average semantic similarity between adjacent chunks: {np.mean(neighbor_sims):.3f}")
print(f"Minimum adjacent similarity: {np.min(neighbor_sims):.3f}")
print(f"Maximum adjacent similarity: {np.max(neighbor_sims):.3f}")
