# DocuChat AI

A RAG (Retrieval-Augmented Generation) chatbot -- upload a PDF and ask
questions about it. The bot retrieves the most relevant chunks from your
document and uses an LLM (via Groq) to generate a grounded answer.

🔗 **Live Demo:** https://docuchat-ai-ivrlfyg9ermtwvcdfrtddt.streamlit.app/

## How it works

1. **Ingest** -- PDF is loaded, split into overlapping chunks, converted
   into embeddings (FastEmbed, ONNX-based, no PyTorch needed), and stored
   in a FAISS vector index.
2. **Retrieve** -- when you ask a question, it is embedded the same way,
   and FAISS finds the most similar chunks.
3. **Generate** -- those chunks + your question are sent to Llama 3.1
   (via Groq's free API) with a prompt that instructs the model to answer
   only from the given context.

## Tech Stack

Python, LangChain, FAISS, FastEmbed, Groq (Llama 3.1), Streamlit, pypdf

## Run Locally

```bash
git clone <your-repo-url>
cd docuchat
pip install -r requirements.txt
```

Get a free Groq API key from https://console.groq.com/keys, then either:

- create `.streamlit/secrets.toml` with:
  ```toml
  GROQ_API_KEY = "your_key_here"
  ```
- or just paste it into the sidebar text box when the app runs.

```bash
streamlit run app.py
```

App opens at `http://localhost:8501`. Upload a PDF, click **Process
Document**, then ask questions in the chat box.

## Deployment (Streamlit Community Cloud -- Free)

1. Push this project to GitHub.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. "Create app" -> select your repo -> main file path: `app.py`.
4. In **Advanced settings -> Secrets**, add:
   ```toml
   GROQ_API_KEY = "your_key_here"
   ```
5. Deploy.

## Project Structure

```
docuchat/
├── ingest.py       # PDF loading, chunking, vector store creation
├── rag_chain.py     # retriever + LLM chain (LangChain LCEL)
├── app.py           # Streamlit UI
└── requirements.txt
```
