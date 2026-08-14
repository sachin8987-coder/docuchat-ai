"""
rag_chain.py
------------
Ye file retrieval + generation pipeline banati hai:
1. Saved FAISS index load karta hai
2. Retriever banata hai (jo query ke liye relevant chunks dhoondta hai)
3. Groq LLM ko prompt ke saath jodta hai
4. Poora RAG chain return karta hai jo question -> answer deta hai
"""

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


def load_vector_store(path: str = "faiss_index"):
    """
    Pehle se saved FAISS index load karta hai. Embeddings function WAHI
    honi chahiye jo ingest.py mein use hui thi -- warna vectors ka
    "space" match nahi karega aur similarity search galat results dega.
    """
    embeddings = FastEmbedEmbeddings()
    vector_store = FAISS.load_local(
        path, embeddings, allow_dangerous_deserialization=True
    )
    return vector_store


def format_docs(docs):
    """
    Retriever se mile documents (chunks) ko ek single string mein jodta hai,
    taaki LLM ke prompt mein daal sakein. Har chunk ke beech do newlines
    rakhte hain taaki LLM ko clear rahe ki ye alag-alag pieces hain.
    """
    return "\n\n".join(doc.page_content for doc in docs)


def build_rag_chain(vector_store, groq_api_key: str, k: int = 4):
    """
    Poora RAG chain banata hai.

    k=4 -> retriever top 4 sabse similar chunks laayega. Kam chunks
           (jaise 1-2) important context miss kar sakte hain; zyada chunks
           (jaise 10) LLM ko confuse kar sakte hain aur token cost badhate
           hain. 4 ek reasonable middle-ground hai.
    """
    retriever = vector_store.as_retriever(search_kwargs={"k": k})

    llm = ChatGroq(
        groq_api_key=groq_api_key,
        model="llama-3.1-8b-instant",
        # model: chhota, tez model -- straightforward RAG Q&A ke liye
        # kaafi accurate hai aur Groq pe bahut fast response deta hai.
        temperature=0.1,
        # temperature: LLM ki "creativity" control karta hai (0 se 1).
        # RAG mein LLM sirf diye gaye context se factual jawab de, kahaani
        # na banaye -- isliye LOW rakhte hain. Creative writing project
        # hota toh 0.7-0.9 rakhte.
    )

    # Prompt template -- LLM ko EXACTLY batata hai kya karna hai.
    # "Sirf context se jawab do" wali instruction hallucination
    # (LLM ka apni taraf se galat jawab banana) kam karti hai.
    prompt = ChatPromptTemplate.from_template(
        """Tum ek helpful assistant ho jo diye gaye context ke basis pe
sawaal ka jawab deta hai. Sirf neeche diye gaye context ka use karke
jawab do. Agar context mein jawab nahi hai, saaf bol do ki
"Is document mein ye information nahi hai" -- kabhi bhi apni taraf se
information mat banao.

Context:
{context}

Sawaal: {question}

Jawab:"""
    )

    # LangChain Expression Language (LCEL) se chain banate hain -- ek
    # "pipeline": question -> retriever se context nikalo -> prompt mein
    # daalo -> LLM ko bhejo -> output ko plain string mein parse karo.
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain
