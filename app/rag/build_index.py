"""
build_index.py

Reads all .txt files in app/rag/docs/, splits them into chunks,
embeds each chunk, and saves a FAISS vector index to disk.

Run this manually whenever you add/change docs:
    python3 -m app.rag.build_index
"""

import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DOCS_PATH = "app/rag/docs"
INDEX_PATH = "app/rag/faiss_index"


def build_index():
    # 1. Load all .txt files in the docs folder
    loader = DirectoryLoader(DOCS_PATH, glob="*.txt", loader_cls=TextLoader)
    documents = loader.load()
    print(f"Loaded {len(documents)} documents")

    # 2. Split into smaller chunks -- one vector per specific idea instead
    # of one blurred vector per whole document, so retrieval can be precise.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")

    # 3. Embed + store
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # 4. Save to disk so we don't have to re-embed every time we run the agent
    vectorstore.save_local(INDEX_PATH)
    print(f"Saved index to {INDEX_PATH}")


if __name__ == "__main__":
    build_index()