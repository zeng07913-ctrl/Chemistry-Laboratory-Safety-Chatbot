import json
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sentence_transformers import SentenceTransformer, util
from rouge_score import rouge_scorer
import os

# Load Models
model = SentenceTransformer("all-MiniLM-L6-v2")
rouge = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)

# Helper Functions
def text_to_binary_vectors(ref, pred):
    ref_tokens = set(ref.lower().split())
    pred_tokens = set(pred.lower().split())
    all_tokens = list(ref_tokens.union(pred_tokens))

    y_true = [1 if t in ref_tokens else 0 for t in all_tokens]
    y_pred = [1 if t in pred_tokens else 0 for t in all_tokens]

    return y_true, y_pred

def compute_metrics(ref, pred):
    y_true, y_pred = text_to_binary_vectors(ref, pred)

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    accuracy = accuracy_score(y_true, y_pred)

    # BLEU
    ref_tokens = [ref.lower().split()]
    pred_tokens = pred.lower().split()
    bleu = sentence_bleu(ref_tokens, pred_tokens, smoothing_function=SmoothingFunction().method1)

    # cosine similarity
    ref_emb = model.encode(ref, convert_to_tensor=True)
    pred_emb = model.encode(pred, convert_to_tensor=True)
    sim = util.cos_sim(ref_emb, pred_emb).item()

    # ROUGE-L
    rouge_scores = rouge.score(ref, pred)
    rouge_l = rouge_scores["rougeL"].fmeasure

    return precision, recall, f1, accuracy, bleu, sim, rouge_l

# -------- Main --------
input_path = r"D:/chatbot/embeddingmodel/testset.json"
output_path = os.path.join(os.path.dirname(input_path), "evaluationlast.csv")

with open(input_path, "r", encoding="utf-8") as f:
    data = json.load(f)

rows = []
for entry in data:
    ref = entry["standard_answer"]
    char_ans = entry["char_answer"]
    token_ans = entry["token_answer"]

    char_metrics = compute_metrics(ref, char_ans)
    token_metrics = compute_metrics(ref, token_ans)

    rows.append({
        "id": entry["id"],
        "question": entry["question"],
        # first group 
        "Precision_char": round(char_metrics[0], 3),
        "Recall_char": round(char_metrics[1], 3),
        "F1_char": round(char_metrics[2], 3),
        "Accuracy_char": round(char_metrics[3], 3),
        "BLEU_char": round(char_metrics[4], 3),
        "Precision_token": round(token_metrics[0], 3),
        "Recall_token": round(token_metrics[1], 3),
        "F1_token": round(token_metrics[2], 3),
        "Accuracy_token": round(token_metrics[3], 3),
        "BLEU_token": round(token_metrics[4], 3),
        # second group
        "Similarity_char": round(char_metrics[5], 3),
        "ROUGE-L_char": round(char_metrics[6], 3),
        "Similarity_token": round(token_metrics[5], 3),
        "ROUGE-L_token": round(token_metrics[6], 3),
    })

# tansfer DataFrame
df = pd.DataFrame(rows)

# Calculate the overall average
avg_row = {
    "id": "AVG",
    "question": "Average across all",
    "Precision_char": round(df["Precision_char"].mean(), 3),
    "Recall_char": round(df["Recall_char"].mean(), 3),
    "F1_char": round(df["F1_char"].mean(), 3),
    "Accuracy_char": round(df["Accuracy_char"].mean(), 3),
    "BLEU_char": round(df["BLEU_char"].mean(), 3),
    "Precision_token": round(df["Precision_token"].mean(), 3),
    "Recall_token": round(df["Recall_token"].mean(), 3),
    "F1_token": round(df["F1_token"].mean(), 3),
    "Accuracy_token": round(df["Accuracy_token"].mean(), 3),
    "BLEU_token": round(df["BLEU_token"].mean(), 3),
    "Similarity_char": round(df["Similarity_char"].mean(), 3),
    "ROUGE-L_char": round(df["ROUGE-L_char"].mean(), 3),
    "Similarity_token": round(df["Similarity_token"].mean(), 3),
    "ROUGE-L_token": round(df["ROUGE-L_token"].mean(), 3),
}
df = pd.concat([df, pd.DataFrame([avg_row])], ignore_index=True)

# save as CSV
df.to_csv(output_path, index=False, encoding="utf-8-sig")

print("Results saved to:", output_path)
print(df.tail())
