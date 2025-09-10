import os
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
with open("D:/chatbot/trychunks/chunkslab.json", "r", encoding="utf-8") as f:
     chunks = json.load(f)

texts = [chunk["content"] for chunk in chunks]
metadatas = [chunk["metadata"] for chunk in chunks]
print(f"have {len(texts)} chunks")

# Generate embeddings using BGE_M3
model = SentenceTransformer("BAAI/bge-m3")
embeddings = model.encode(texts, batch_size=16, show_progress_bar=True)
embeddings = np.array(embeddings, dtype=np.float32)
np.save("D:/chatbot/embeddings.npy", embeddings)
print(" Embeddings are done!")

# Constructing the Faiss Index
# Loading embeddings
embeddings = np.load("D:/chatbot/embeddings.npy")

dim = embeddings.shape[1]  # Vector dimension
index = faiss.IndexFlatL2(dim)  # L2 distance
index.add(embeddings)  # add vectors
print(f"Faiss Index constructed, total number of vectors: {index.ntotal}")

# Preserve indexes and metadata
faiss.write_index(index, "D:/chatbot/faiss_index.index")
with open("D:/chatbot/faiss_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadatas, f, ensure_ascii=False, indent=2)
print("Faiss index and metadata have been saved")