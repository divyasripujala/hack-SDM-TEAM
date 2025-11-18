import sys
if 'google.colab' in sys.modules:
    !pip install -qqq streamlit PyMuPDF faiss-cpu sentence-transformers transformers

import streamlit as st
import os
import fitz  # PyMuPDF
import faiss
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

# ----------------------#
# PDF TEXT EXTRACTION
# ----------------------#
def extract_text_from_pdf(pdf_file):
    text = ""
    with fitz.open(stream=pdf_file.read(), filetype="pdf") as doc:
        for page in doc:
            text += page.get_text()
    return text

# ----------------------#
# TEXT CHUNKING
# ----------------------#
def chunk_text(text, chunk_size=800):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    return chunks

# ----------------------#
# EMBEDDING & FAISS INDEX
# ----------------------#
@st.cache_resource
def get_embedding_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def build_faiss_index(chunks, embedder):
    embeddings = embedder.encode(chunks, convert_to_numpy=True)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index, embeddings

def semantic_search(query, embedder, chunks, index, top_k=3):
    query_vector = embedder.encode([query])
    distances, indices = index.search(query_vector, top_k)
    retrieved_chunks = [chunks[i] for i in indices[0]]
    return retrieved_chunks

# ----------------------#
# LOAD IBM GRANITE MODEL
# ----------------------#
@st.cache_resource
def load_llm(model_path="ibm-granite/granite-4.0-h-1b"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, device_map=device)
    model.eval()
    return tokenizer, model, device

def generate_answer(tokenizer, model, device, question, context):
    chat = [
        {"role": "system", "content": "You are an academic assistant that answers based only on provided material."},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"},
    ]
    chat_input = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    input_tokens = tokenizer(chat_input, return_tensors="pt").to(device)
    output_tokens = model.generate(**input_tokens, max_new_tokens=300)
    output = tokenizer.decode(output_tokens[0], skip_special_tokens=True)
    return output

# ----------------------#
# STREAMLIT INTERFACE
# ----------------------#
st.title("StudyMate - AI Academic Assistant")
st.write("Upload your academic PDFs and ask questions interactively.")

uploaded_files = st.file_uploader("Upload one or more PDFs", type="pdf", accept_multiple_files=True)
question = st.text_input("Enter your question here")

if uploaded_files:
    all_text = ""
    for pdf in uploaded_files:
        text = extract_text_from_pdf(pdf)
        all_text += text + "\n"
    chunks = chunk_text(all_text)
    embedder = get_embedding_model()
    index, _ = build_faiss_index(chunks, embedder)

    st.success(f"{len(chunks)} text chunks created and indexed from uploaded PDFs.")

    if question:
        with st.spinner("Searching and generating answer..."):
            top_chunks = semantic_search(question, embedder, chunks, index)
            context = "\n\n".join(top_chunks)
            tokenizer, model, device = load_llm()
            answer = generate_answer(tokenizer, model, device, question, context)

        st.subheader("Answer")
        st.write(answer)

        st.subheader("Context Extracts")
        for i, tc in enumerate(top_chunks):
            st.markdown(f"**Excerpt {i + 1}:**\n{tc[:400]}...")

else:
    st.info("Please upload one or more PDF files to begin.")
