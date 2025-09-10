import os
import glob
import json
import re
import pandas as pd
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    UnstructuredFileLoader,
    UnstructuredWordDocumentLoader,
)
from docx import Document
import pdfplumber
from unstructured.partition.pdf import partition_pdf

DOCS_PATH = "D:/chatbot/lab data"  
OUTPUT_PATH = "D:/chatbot/trychunks/chunkslab.json"

# chunking parameters
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1024,
    chunk_overlap=200,
    length_function=len,
    separators=["\n\n", "\n", ". ", "; ", "? ", "! "],
)

all_chunks = []
seen_contents = set()  # Deduplication

def safe_split_and_append(text, source_file, chunk_id_prefix,
                         min_words=10, max_words=1500):
    """Chunking function"""
    global all_chunks, seen_contents
    if not text.strip():
        return

    splits = text_splitter.split_text(text)
    for idx, split in enumerate(splits):
        clean_text = split.strip()
        if not clean_text:
            continue

        words = clean_text.split()
        word_count = len(words)

        # Skip too short chunks
        if word_count < min_words:
            continue

        #  force another cut
        if word_count > max_words:
            sub_splits = [
                " ".join(words[i:i+max_words])
                for i in range(0, word_count, max_words)
            ]
        else:
            sub_splits = [clean_text]

        for sub_idx, sub_text in enumerate(sub_splits):
            if sub_text not in seen_contents:
                seen_contents.add(sub_text)
                chunk = {
                    "content": sub_text,
                    "metadata": {
                        "source_file": source_file,
                        "chunk_id": f"{chunk_id_prefix}_{idx}_{sub_idx}"
                    }
                }
                all_chunks.append(chunk)

# read files
for filepath in glob.glob(os.path.join(DOCS_PATH, "*")):
    ext = os.path.splitext(filepath)[-1].lower()
    print(f" Processing {filepath} ...")

    # Word
    if ext in [".docx", ".doc"]:
        loader = UnstructuredWordDocumentLoader(filepath, mode="elements")
        docs = loader.load()
        for i, doc_item in enumerate(docs):
            safe_split_and_append(doc_item.page_content, os.path.basename(filepath),
                                   f"{os.path.basename(filepath)}_body_{i}")

        docx = Document(filepath)
        for table_idx, table in enumerate(docx.tables):
            rows_text = []
            for row in table.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if not any(cells):
                    continue
                rows_text.append(" | ".join(cells))
            if rows_text:
                table_text = "\n".join(rows_text)
                safe_split_and_append(table_text, os.path.basename(filepath),
                                       f"{os.path.basename(filepath)}_table{table_idx}")

    # PDF
    elif ext == ".pdf":
        text_chunks = []
        try:
            with pdfplumber.open(filepath) as pdf:
                for page_idx, page in enumerate(pdf.pages):
                    text = page.extract_text()
                    if text and text.strip():
                        clean_text = re.sub(r"\n+", "\n", text)
                        text_chunks.append(clean_text)
        except Exception as e:
            print(f" pdfplumber failed for {filepath}: {e}")

        if not text_chunks:
            try:
                elements = partition_pdf(filename=filepath, strategy="ocr_only")
                ocr_text = "\n".join([e.text for e in elements if hasattr(e, "text")])
                if ocr_text.strip():
                    ocr_text = re.sub(r"\n+", "\n", ocr_text)
                    text_chunks.append(ocr_text)
                    print(f" OCR applied for {filepath}")
            except Exception as e:
                print(f" OCR failed for {filepath}: {e}")

        for idx, chunk_text in enumerate(text_chunks):
            safe_split_and_append(chunk_text, os.path.basename(filepath),
                                   f"{os.path.basename(filepath)}_page_{idx}")

    # Excel (pandas)
    elif ext in [".xls", ".xlsx"]:
        try:
            # read all sheet
            xls = pd.ExcelFile(filepath)
            for sheet_idx, sheet_name in enumerate(xls.sheet_names):
                df = pd.read_excel(xls, sheet_name=sheet_name)
                if df.empty:
                    continue
                # Reserve column structure
                rows_text = []
                for _, row in df.iterrows():
                    cells = [str(cell).strip().replace("\n", " ") for cell in row]
                    rows_text.append(" | ".join(cells))
                table_text = "\n".join(rows_text)
                safe_split_and_append(table_text, os.path.basename(filepath),
                                       f"{os.path.basename(filepath)}_sheet{sheet_idx}")
        except Exception as e:
            print(f" pandas failed for {filepath}: {e}")

    # other file
    else:
        loader = UnstructuredFileLoader(filepath, mode="elements")
        docs = loader.load()
        for i, doc_item in enumerate(docs):
            safe_split_and_append(doc_item.page_content, os.path.basename(filepath),
                                   f"{os.path.basename(filepath)}_other_{i}")

# output JSON
with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(all_chunks, f, ensure_ascii=False, indent=2)

print(f"Done! Generated collectively {len(all_chunks)} chunks, save at {OUTPUT_PATH}")
