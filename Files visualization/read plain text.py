import os
import glob
import re
import pandas as pd
import pdfplumber
from statistics import mean, median
from langchain_community.document_loaders import (
    UnstructuredFileLoader,
    UnstructuredWordDocumentLoader,
)
from unstructured.partition.pdf import partition_pdf

DOCS_FOLDER = "D:/chatbot/lab data"
OUTPUT_FOLDER = "D:/chatbot/clean_texts"
os.makedirs(OUTPUT_FOLDER, exist_ok=True) 

def clean_text(text: str) -> str:
    """Clean text, only plain text."""
    text = re.sub(r"\s+", " ", text) 
    return text.strip()

records = []  # Save statistics for each file

for file_path in glob.glob(os.path.join(DOCS_FOLDER, "*")):
    if os.path.isdir(file_path):
        continue  # skip

    file_ext = os.path.splitext(file_path)[-1].lower()
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    print(f" Processing {file_path} ...")

    file_text = ""
    used_ocr = False  # Mark OCR

    # Word
    if file_ext in [".docx", ".doc"]:
        try:
            loader = UnstructuredWordDocumentLoader(file_path, mode="elements")
            docs = loader.load()
            file_text = " ".join([doc.page_content for doc in docs if doc.page_content])
        except Exception as e:
            print(f"Word load failed: {e}")

    # PDF
    elif file_ext == ".pdf":
        try:
            with pdfplumber.open(file_path) as pdf:
                pages_text = [page.extract_text() for page in pdf.pages if page.extract_text()]
                file_text = " ".join(pages_text)
        except Exception as e:
            print(f" PDF normal extraction failed: {e}")

        if not file_text.strip():
            try:
                elements = partition_pdf(filename=file_path, strategy="ocr_only")
                ocr_text = " ".join([e.text for e in elements if hasattr(e, "text") and e.text])
                if ocr_text.strip():
                    file_text = ocr_text
                    used_ocr = True
                    print(f" OCR applied for {file_path}")
            except Exception as e:
                print(f" PDF OCR failed: {e}")

    # Excel 
    elif file_ext in [".xls", ".xlsx"]:
        try:
            excel_file = pd.ExcelFile(file_path)
            sheet_texts = []
            for sheet_name in excel_file.sheet_names:
                df = pd.read_excel(excel_file, sheet_name=sheet_name)
                if df.empty:
                    continue
                sheet_texts.append(" ".join(df.astype(str).fillna("").apply(lambda row: " ".join(row), axis=1)))
            file_text = " ".join(sheet_texts)
        except Exception as e:
            print(f" Excel load failed: {e}")

    # Other files
    else:
        try:
            loader = UnstructuredFileLoader(file_path)
            docs = loader.load()
            file_text = " ".join([doc.page_content for doc in docs if doc.page_content])
        except Exception as e:
            print(f"Other file load failed: {e}")

    # Cleaning
    file_text = clean_text(file_text)

    # save
    output_path = os.path.join(OUTPUT_FOLDER, f"{base_name}.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(file_text)

    word_count = len(file_text.split())
    print(f"Saved {word_count} words → {output_path}")

    # save recording
    records.append({
        "file_name": os.path.basename(file_path),
        "output_path": output_path,
        "word_count": word_count,
        "used_ocr": used_ocr
    })

# save summary.csv
df = pd.DataFrame(records)
summary_csv_path = os.path.join(OUTPUT_FOLDER, "summary.csv")
df.to_csv(summary_csv_path, index=False, encoding="utf-8-sig")
print(f"\n Summary table saved to {summary_csv_path}")

# Generate descriptive statistics
if not df.empty:
    stats_text = []
    stats_text.append(f"Total files processed: {len(df)}")
    stats_text.append(f"Total words: {df['word_count'].sum()}")
    stats_text.append(f"Average words per file: {mean(df['word_count']):.2f}")
    stats_text.append(f"Median words per file: {median(df['word_count']):.2f}")
    stats_text.append(f"Min words: {df['word_count'].min()}")
    stats_text.append(f"Max words: {df['word_count'].max()}")

    stats_output_path = os.path.join(OUTPUT_FOLDER, "summary_stats.txt")
    with open(stats_output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(stats_text))

    print(f"Descriptive statistics saved to {stats_output_path}")

