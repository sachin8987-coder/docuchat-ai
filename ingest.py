"""
ingest.py
---------
Ye file PDF documents ko load karke, unhe chhote chunks mein todke,
embeddings banake, aur FAISS vector store mein save karti hai.

Isse hum sirf EK BAAR chalate hain jab naya document add karna ho --
baar baar chalane ki zaroorat nahi isliye ye app.py se alag file hai.
"""

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS


def load_pdf(file_path: str):
    """
    PDF file ko load karke LangChain 'Document' objects ki list return karta hai.
    Har page ek alag Document object banta hai, jisme uska text (page_content)
    aur metadata (jaise page number, source file path) hota hai.
    """
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    return documents


def split_documents(documents, chunk_size: int = 1000, chunk_overlap: int = 150):
    """
    Documents ko chhote chunks mein todta hai.

    chunk_size=1000    -> har chunk ~1000 characters ka hoga. Bahut chhota
                           chunk context kho deta hai, bahut bada chunk LLM
                           ke liye noisy ho jaata hai aur retrieval accuracy
                           girti hai. 1000 ek balanced default hai.

    chunk_overlap=150  -> consecutive chunks ke beech 150 characters overlap
                           rakhte hain, taaki agar koi important sentence
                           chunk boundary pe cut ho jaaye, wo dono chunks mein
                           aa jaaye aur context na tootey.

    RecursiveCharacterTextSplitter kyun (aur simple text.split() nahi)?
    Ye pehle paragraph breaks (\\n\\n) pe todne ki koshish karta hai, phir
    sentences pe, phir words pe -- taaki chunk beech mein kisi word ya
    sentence ko na kaate. Isse chunks zyada "meaningful" bante hain.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    return chunks


def build_vector_store(chunks, save_path: str = "faiss_index"):
    """
    Chunks ko embeddings mein convert karke FAISS vector store banata hai,
    aur disk pe save karta hai taaki baar baar re-compute na karna pade.

    FastEmbedEmbeddings kyun (aur sentence-transformers nahi)?
    FastEmbed ONNX runtime pe chalta hai -- PyTorch se bahut halka aur fast
    hai, especially CPU pe. Default model BAAI/bge-small-en-v1.5 hai jo
    384-dimension embeddings deta hai -- chhote projects ke liye quality
    bhi achhi hai aur resource-light bhi hai.

    FAISS kyun? Meta (Facebook AI) ka banaya library hai jo lakhon vectors
    mein bhi milliseconds mein "sabse similar" vectors dhoond leta hai
    (approximate nearest neighbor search). Local aur free hai -- koi
    external DB service (Pinecone/Weaviate) ki zaroorat nahi padti.
    """
    embeddings = FastEmbedEmbeddings()
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(save_path)
    return vector_store


if __name__ == "__main__":
    # Ye block sirf tab chalega jab file directly run karoge (python ingest.py)
    import sys

    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "sample.pdf"
    docs = load_pdf(pdf_path)
    chunks = split_documents(docs)
    print(f"{len(docs)} pages -> {len(chunks)} chunks")
    build_vector_store(chunks)
    print("Vector store 'faiss_index/' folder mein save ho gaya.")
