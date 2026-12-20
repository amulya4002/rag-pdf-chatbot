import os
from dotenv import load_dotenv
import streamlit as st
from pypdf import PdfReader
import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq
load_dotenv()
import streamlit as st
from pypdf import PdfReader
import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq
st.title("PDF Q&A Chatbot")
model = SentenceTransformer("all-MiniLM-L6-v2")
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
file = st.file_uploader("Upload a PDF", type="pdf")
if file and st.session_state.get("name") != file.name:
    chunks, pages = [], []
    for i, page in enumerate(PdfReader(file).pages):
        text = page.extract_text() or ""
        for j in range(0, len(text), 800):
            chunks.append(text[j:j+800])
            pages.append(i + 1)
        db = chromadb.Client()
    name = "pdf" + str(abs(hash(file.name)))
    try:
        db.delete_collection(name)
    except Exception:
        pass
    col = db.create_collection(name)
    col.add(
        ids=[str(i) for i in range(len(chunks))],
        documents=chunks,
        embeddings=model.encode(chunks).tolist(),
        metadatas=[{"page": p} for p in pages],
    )
    st.session_state.col = col
    st.session_state.name = file.name

q = st.text_input("Ask a question")
if q and "col" in st.session_state:
    res = st.session_state.col.query(
        query_embeddings=model.encode([q]).tolist(), n_results=3
    )
    context = "\n\n".join(res["documents"][0])
    found = [m["page"] for m in res["metadatas"][0]]
    reply = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role": "system", "content": "Answer only from the context. If not found, say you don't know."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {q}"},
        ],
    )
    st.write(reply.choices[0].message.content)
    st.caption(f"Source pages: {sorted(set(found))}")