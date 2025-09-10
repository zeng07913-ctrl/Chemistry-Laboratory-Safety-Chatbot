import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
import streamlit as st

# Config Parameters
GEMINI_API_KEY = "AIzaSyCmFn9dM9in9XjcQai5gEfNfC6kuGyk66Y"  # Your API Key

CHUNKS_PATH = "D:/chatbot/trychunks/chunkslab.json"
FAISS_INDEX_PATH = "D:/chatbot/faiss_index.index"
METADATA_PATH = "D:/chatbot/faiss_metadata.json"

EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_PARAMS = {
    "normalize_embeddings": True,
    "device": "cpu"
}

TOP_K = 5

GENERATION_PARAMS = {
    "temperature": 0.4,
    "top_p": 0.8,
    "max_tokens": 1024,
}

BOT_NAME = "Labby"

# Cache heavy resources
@st.cache_data
def load_chunks_metadata(chunks_path, metadata_path):
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadatas = json.load(f)
    return chunks, metadatas

@st.cache_resource
def load_faiss_index(path):
    return faiss.read_index(path)

@st.cache_resource
def load_model(model_name):
    return SentenceTransformer(model_name, device=EMBEDDING_PARAMS["device"])

chunks, metadatas = load_chunks_metadata(CHUNKS_PATH, METADATA_PATH)
index = load_faiss_index(FAISS_INDEX_PATH)
model = load_model(EMBEDDING_MODEL)


# Initialize Gemini
genai.configure(api_key=GEMINI_API_KEY)
gemini_model = genai.GenerativeModel("models/gemini-2.0-flash")

# Retrieval & Q&A functions
def retrieve(query: str, top_k: int = TOP_K):
    query_embedding = model.encode(
        [query],
        batch_size=1,
        normalize_embeddings=EMBEDDING_PARAMS["normalize_embeddings"],
        convert_to_numpy=True
    ).astype(np.float32)
    D, I = index.search(query_embedding, top_k)
    retrieved = []
    for rank, idx in enumerate(I[0]):
        if idx == -1:
            continue
        score = D[0][rank]
        retrieved.append({
            "content": chunks[idx]["content"],
            "metadata": metadatas[idx],
            "score": float(score)
        })
    return retrieved

def call_gemini(prompt: str):
    response = gemini_model.generate_content(
        prompt,
        generation_config=genai.types.GenerationConfig(
            temperature=GENERATION_PARAMS["temperature"],
            top_p=GENERATION_PARAMS["top_p"],
            max_output_tokens=GENERATION_PARAMS["max_tokens"],
        ),
    )
    return response.text

def is_english(text):
    return all(ord(c) < 128 for c in text)

def answer_question(query: str):
    if not is_english(query):
        return {
            "query": query,
            "answer": "Please enter your question in English.",
            "sources": [],
            "chunks": []
        }

    retrieved_chunks = retrieve(query, TOP_K)

    if not retrieved_chunks:
        prompt = f"""
You are a helpful Chemistry Lab Safety Assistant. The user asked: "{query}".
The user input is not related to any known lab safety document. 
Please respond in a polite, friendly way in English.
"""
        answer = call_gemini(prompt)
        return {"query": query, "answer": answer, "sources": [], "chunks": []}

    context = "\n".join([c["content"] for c in retrieved_chunks])
    sources = [f"{c['metadata'].get('source_file','unknown')}#{c['metadata'].get('chunk_id','?')}"
               for c in retrieved_chunks]

    prompt = f"""
You are a professional Chemistry Lab Safety Assistant. 
Your role is to provide accurate, clear, and concise answers about chemistry lab safety.
- Base your answer strictly on the given context.
- If the context is insufficient, politely say so in English and suggest checking the lab manual or supervisor.
- Do not make up chemical data, procedures, or safety rules.
- Use a polite and professional tone, suitable for students and lab staff.
- Structure your answer clearly (bullet points or short paragraphs if needed).

Context:
{context}

Question: {query}
"""

    answer = call_gemini(prompt)
    return {"query": query, "answer": answer, "sources": sources, "chunks": retrieved_chunks}

# 5. Streamlit UI - multi communications
st.set_page_config(page_title="Chemistry Lab Safety and Health Assistant", layout="wide")

# Left: Conversation list, Right: Current chat area
col_left, col_right = st.columns([1, 3]) 


# Initialise session
if "sessions" not in st.session_state:
    st.session_state.sessions = {}  # key=session_name, value=list of messages
if "current_session" not in st.session_state:
    st.session_state.current_session = "Session 1"
    st.session_state.sessions[st.session_state.current_session] = []

# Left-hand side: Session Management
with col_left:
    st.subheader("Chat Sessions")
    # session list
    for session_name in list(st.session_state.sessions.keys()):
        if st.button(session_name):
            st.session_state.current_session = session_name

    # create new session
    new_session = st.text_input("New Session Name")
    if st.button("Create New Session") and new_session:
        if new_session not in st.session_state.sessions:
            st.session_state.sessions[new_session] = []
            st.session_state.current_session = new_session

    # delete current session
    if st.button("Delete Current Session"):
        if st.session_state.current_session in st.session_state.sessions:
            del st.session_state.sessions[st.session_state.current_session]
            # Switch to the first remaining session
            if st.session_state.sessions:
                st.session_state.current_session = list(st.session_state.sessions.keys())[0]
            else:
                # Create default session
                st.session_state.current_session = "Session 1"
                st.session_state.sessions["Session 1"] = []

# Right-hand side: Chat dialogue area
with col_right:
    # Main heading
    st.title("🧪 Chemistry Lab Safety and Health Assistant")
    # Secondary heading
    st.markdown('<h3 style="font-size:20px;">Durham University Chemistry Department</h3>', unsafe_allow_html=True)

    chat_history = st.session_state.sessions[st.session_state.current_session]

    # welcome information
    if len(chat_history) == 0:
        st.markdown(f"""
<div style="background: linear-gradient(to right, #F0F0F0, #E0E0FF); padding:15px; border-radius:10px;">
👋 Welcome! I am <b>{BOT_NAME}</b>, your friendly lab safety buddy!<br>
This chatbot helps lab members with:
<ul>
<li>Lab safety rules</li>
<li>Health precautions</li>
<li>Emergency procedures</li>
<li>Common questions</li>
</ul>
💡 Example questions you can ask:<br>
- "How should I handle a chemical spill?"<br>
- "Can I bring a water bottle into the lab?"
</div>
<hr>
""", unsafe_allow_html=True)

    # user input
    query = st.text_input("Enter your question about lab safety:", key="input")
    if st.button("Ask") and query:
        with st.spinner("Thinking..."):
            result = answer_question(query)
            chat_history.append(result)
            st.session_state.sessions[st.session_state.current_session] = chat_history

    # Chat display (latest messages at the top)
    for chat in reversed(chat_history):
        # user massage
        st.markdown(
            f'<div style="background: linear-gradient(to right, #D0F0C0, #A8E6A3); padding:10px; border-radius:10px; text-align:right; margin-bottom:5px; max-width:80%; margin-left:20%;">'
            f'<b>You:</b> {chat["query"]}</div>',
            unsafe_allow_html=True
        )
        # Labby message
        st.markdown(
            f'<div style="background: linear-gradient(to right, #F1F0F0, #DCE6FF); padding:10px; border-radius:10px; text-align:left; margin-bottom:5px; max-width:80%;">'
            f'<b>{BOT_NAME}:</b> {chat["answer"]}</div>',
            unsafe_allow_html=True
        )

        # Context collapse
        if chat["chunks"]:
            with st.expander("Show context chunks and sources"):
                for idx, chunk in enumerate(chat["chunks"]):
                    source = chat["sources"][idx] if idx < len(chat["sources"]) else "unknown"
                    st.markdown(f"- **Source:** {source}")
                    st.markdown(f"  - {chunk['content']}")
        st.markdown("<br>", unsafe_allow_html=True)

