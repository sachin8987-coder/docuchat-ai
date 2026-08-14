"""
app.py
------
Streamlit UI for DocuChat AI -- PDF upload karo aur usse sawaal poocho,
RAG (Retrieval-Augmented Generation) pipeline se powered.

Run locally: streamlit run app.py
"""

import os
import tempfile
import streamlit as st

from ingest import load_pdf, split_documents, build_vector_store
from rag_chain import build_rag_chain


st.set_page_config(page_title="DocuChat AI", page_icon="\U0001F4C4")
st.title("DocuChat AI")
st.caption(
    "Apna PDF upload karo aur usse sawaal poocho -- "
    "RAG (Retrieval-Augmented Generation) se powered."
)

# --- Groq API key ---
# Deployment (Streamlit Cloud) pe secrets.toml se aayega. Local testing ke
# liye sidebar text input bhi de rahe hain fallback ke taur pe.
groq_api_key = st.secrets.get("GROQ_API_KEY", "") if hasattr(st, "secrets") else ""
if not groq_api_key:
    groq_api_key = st.sidebar.text_input("Groq API Key", type="password")

# --- Session state ---
# Streamlit har user click/typing pe POORA script upar se neeche re-run
# karta hai. Agar vector_store aur chat history ko session_state mein
# save na karein, toh har naye message pe PDF dobara process ho jayega
# aur purani chat history gayab ho jayegi. session_state ek dictionary
# jaisa hai jo reruns ke beech persist (zinda) rehta hai.
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- PDF upload aur processing ---
uploaded_file = st.sidebar.file_uploader("PDF upload karo", type="pdf")

if uploaded_file is not None and st.sidebar.button("Process Document"):
    with st.spinner("Document process ho raha hai (chunking + embeddings)..."):
        # Streamlit ka uploaded_file in-memory bytes deta hai, lekin
        # PyPDFLoader ek file PATH expect karta hai -- isliye pehle temp
        # file mein likhte hain.
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        docs = load_pdf(tmp_path)
        chunks = split_documents(docs)
        vector_store = build_vector_store(chunks, save_path="faiss_index")
        st.session_state.vector_store = vector_store
        os.unlink(tmp_path)  # temp file cleanup -- disk pe kachra nahi chhodna

    st.sidebar.success(f"Done! {len(chunks)} chunks banaye gaye.")

# --- Chat interface ---
# Purane messages dikhate hain (jo session_state mein already stored hain)
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_question = st.chat_input("Apna sawaal yahan likho...")

if user_question:
    if st.session_state.vector_store is None:
        st.warning("Pehle ek PDF upload karke 'Process Document' dabao.")
    elif not groq_api_key:
        st.warning("Groq API key daalo sidebar mein.")
    else:
        st.session_state.messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Soch raha hoon..."):
                chain = build_rag_chain(st.session_state.vector_store, groq_api_key)
                answer = chain.invoke(user_question)
                st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
