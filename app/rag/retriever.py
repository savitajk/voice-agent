"""
retriever.py

Loads the FAISS index built by build_index.py and exposes a simple
function to retrieve the top-k most relevant chunks for a query.
"""

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

INDEX_PATH = "app/rag/faiss_index"

# Loaded once at import time -- loading from disk is slow, and we don't
# want to pay that cost on every caller question.
_embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
_vectorstore = FAISS.load_local(
    INDEX_PATH,
    _embeddings,
    allow_dangerous_deserialization=True,  # safe here since we built this index ourselves
)


def retrieve_relevant_chunks(query: str, k: int = 3) -> list[str]:
    """
    Embeds `query` and returns the text of the top-k closest chunks
    from the vector store.
    """
    results = _vectorstore.similarity_search(query, k=k)
    return [doc.page_content for doc in results]