"""
RAG knowledge base layer.
Loads the three IT support PDF guides into FAISS vector stores
using a free local embedding model (no API key, no cost).
"""

import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

DOCS_DIR = os.environ.get("DOCS_DIR", "./documents")


class RAGKnowledgeBase:
    def __init__(self):
        print("Loading RAG vector stores with local embeddings...")

        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        self.vectorstores = {
            "phishing": self._load_pdf(
                os.path.join(DOCS_DIR, "Comprehensive_Phishing_Detection_Guide.pdf")
            ),
            "password_reset": self._load_pdf(
                os.path.join(DOCS_DIR, "Comprehensive_Password_Reset_Guide.pdf")
            ),
            "software_support": self._load_pdf(
                os.path.join(DOCS_DIR, "Comprehensive_Software_Troubleshooting_Guide.pdf")
            ),
        }

        print("RAG vector stores ready.")

    def _load_pdf(self, path: str):
        loader = PyPDFLoader(path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(docs)

        return FAISS.from_documents(chunks, self.embeddings)

    def query(self, use_case: str, query_text: str):
        store = self.vectorstores[use_case]
        results = store.similarity_search(query_text, k=3)
        docs = [doc.page_content for doc in results]
        return docs, "\n\n".join(docs)