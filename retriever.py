"""
Builds a merged retriever across all three Chroma collections:
  - faq     : FAQ entries (no chunking — 1 row = 1 doc)
  - tickets : resolved support tickets (no chunking — 1 ticket = 1 doc)
  - guides  : PDF guide chunks (RecursiveCharacterTextSplitter applied at ingest)
"""
from functools import lru_cache
from dataclasses import dataclass

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.runnables import RunnableLambda
from langchain_core.documents import Document

CHROMA_DIR  = "chroma_store"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_K_FAQ = 3
DEFAULT_K_TICKETS = 3
DEFAULT_K_GUIDES = 3


@dataclass(frozen=True)
class RetrievedDocument:
    document: Document
    score: float
    collection: str


@lru_cache(maxsize=1)
def _load_stores() -> dict[str, Chroma]:
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    return {
        "faq": Chroma(
            collection_name="faq",
            embedding_function=embeddings,
            persist_directory=CHROMA_DIR,
        ),
        "tickets": Chroma(
            collection_name="tickets",
            embedding_function=embeddings,
            persist_directory=CHROMA_DIR,
        ),
        "guides": Chroma(
            collection_name="guides",
            embedding_function=embeddings,
            persist_directory=CHROMA_DIR,
        ),
    }


def _search_store(store: Chroma, query: str, k: int, collection: str) -> list[RetrievedDocument]:
    return [
        RetrievedDocument(document=document, score=score, collection=collection)
        for document, score in store.similarity_search_with_score(query, k=k)
    ]


def search_collections(
    query: str,
    k_faq: int = DEFAULT_K_FAQ,
    k_tickets: int = DEFAULT_K_TICKETS,
    k_guides: int = DEFAULT_K_GUIDES,
) -> list[RetrievedDocument]:
    stores = _load_stores()
    results = (
        _search_store(stores["faq"], query, k_faq, "faq")
        + _search_store(stores["tickets"], query, k_tickets, "tickets")
        + _search_store(stores["guides"], query, k_guides, "guides")
    )
    return sorted(results, key=lambda item: item.score)


def build_retrieval_bundle(
    query: str,
    k_faq: int = DEFAULT_K_FAQ,
    k_tickets: int = DEFAULT_K_TICKETS,
    k_guides: int = DEFAULT_K_GUIDES,
) -> list[Document]:
    return [item.document for item in search_collections(query, k_faq, k_tickets, k_guides)]


def build_retriever(
    k_faq: int = DEFAULT_K_FAQ,
    k_tickets: int = DEFAULT_K_TICKETS,
    k_guides: int = DEFAULT_K_GUIDES,
) -> RunnableLambda:
    def retrieve(query: str) -> list[Document]:
        return build_retrieval_bundle(query, k_faq, k_tickets, k_guides)

    return RunnableLambda(retrieve)
