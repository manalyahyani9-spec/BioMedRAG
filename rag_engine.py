import os
import io
from typing import List, Dict
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from pypdf import PdfReader

DB_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME = "biomed_documents"
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

def extract_file_text(filename: str, content: bytes) -> str:
    suffix = filename.lower().rsplit(".", 1)[-1]
    if suffix == "pdf":
        reader = PdfReader(io.BytesIO(content))
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        text = "\n".join(pages)
    elif suffix == "txt":
        text = content.decode("utf-8", errors="ignore")
    else:
        raise ValueError("Only PDF and TXT files are supported.")
    if not text.strip():
        raise ValueError("No readable text found. The PDF may be scanned; OCR would be needed.")
    return text

def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return chunks

class RAGEngine:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=DB_PATH)
        self.embedding_fn = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"}
        )

    def add_text(self, text: str, source_name: str) -> int:
        chunks = chunk_text(text)
        if not chunks:
            return 0
        # Stable IDs prevent accidental collisions between documents.
        existing = self.collection.get(where={"source": source_name})
        if existing and existing.get("ids"):
            self.collection.delete(ids=existing["ids"])
        ids = [f"{source_name}-{i}" for i in range(len(chunks))]
        metadatas = [{"source": source_name, "chunk": i} for i in range(len(chunks))]
        self.collection.add(ids=ids, documents=chunks, metadatas=metadatas)
        return len(chunks)

    def count(self) -> int:
        return self.collection.count()

    def search(self, question: str, n_results: int = 4) -> List[Dict]:
        if self.count() == 0:
            return []
        result = self.collection.query(
            query_texts=[question],
            n_results=min(n_results, self.count())
        )
        items = []
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        for doc, meta, distance in zip(docs, metas, distances):
            items.append({
                "text": doc,
                "source": meta.get("source", "Unknown"),
                "chunk": meta.get("chunk", -1),
                "distance": round(float(distance), 4)
            })
        return items

    def ask(self, question: str, n_results: int = 4) -> Dict:
        sources = self.search(question, n_results)
        if not sources:
            return {
                "answer": "I could not find relevant information because the knowledge base is empty. Upload and process documents first.",
                "sources": []
            }

        context = "\n\n".join(
            f"[Source: {s['source']}, passage {s['chunk']}]\n{s['text']}"
            for s in sources
        )

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if api_key:
            try:
                from google import genai
                client = genai.Client(api_key=api_key)
                prompt = f"""Answer the question using ONLY the context below.
If the context does not contain the answer, say that the uploaded documents do not provide enough information.
Do not invent facts. Cite source filenames in your answer.

CONTEXT:
{context}

QUESTION:
{question}
"""
                response = client.models.generate_content(
                    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                    contents=prompt
                )
                answer = response.text or "The model returned an empty answer."
            except Exception as exc:
                answer = (
                    "Gemini generation was unavailable, so here are the retrieved evidence passages. "
                    f"Details: {exc}"
                )
        else:
            answer = (
                "No GEMINI_API_KEY is configured. Below are the most relevant passages retrieved "
                "from your documents. You can use these passages as the evidence for your answer:\n\n"
                + "\n\n".join(
                    f"**{s['source']}**: {s['text'][:700]}{'...' if len(s['text']) > 700 else ''}"
                    for s in sources
                )
            )
        return {"answer": answer, "sources": sources}
