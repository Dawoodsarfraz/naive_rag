import chromadb

from backend.config import settings
from backend.rag.embedder import embed_texts

_client: chromadb.ClientAPI | None = None


def get_client() -> chromadb.ClientAPI:
    """Lazy-load persistent ChromaDB client (singleton)."""
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=settings.CHROMA_DB_DIR)
    return _client


def get_collection() -> chromadb.Collection:
    """Get or create the documents collection."""
    client = get_client()
    return client.get_or_create_collection(
        name=settings.CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def add_chunks(doc_id: str, filename: str, chunks: list[str]) -> int:
    """
    Embed and store chunks in ChromaDB.
    Each chunk gets a unique ID: "{doc_id}_{chunk_index}".
    Returns number of chunks added.
    """
    if not chunks:
        return 0

    collection = get_collection()
    embeddings = embed_texts(chunks)

    ids = [f"{doc_id}_{i}" for i in range(len(chunks))]
    metadatas = [
        {"doc_id": doc_id, "filename": filename, "chunk_index": i}
        for i in range(len(chunks))
    ]

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    return len(chunks)


def query_chunks(question: str, top_k: int = 5) -> list[dict]:
    """
    Embed the question, search ChromaDB, return top-k results.
    Returns list of dicts with keys: text, document_name, chunk_index.
    """
    collection = get_collection()

    if collection.count() == 0:
        return []

    query_embedding = embed_texts([question])

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas"],
    )

    sources = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        sources.append(
            {
                "text": doc,
                "document_name": meta["filename"],
                "chunk_index": meta["chunk_index"],
            }
        )
    return sources


def delete_document(doc_id: str) -> None:
    """Delete all chunks belonging to a document."""
    collection = get_collection()
    collection.delete(where={"doc_id": doc_id})


def list_documents() -> list[dict]:
    """
    List all unique documents and their chunk counts.
    Returns list of dicts with keys: doc_id, filename, num_chunks.
    """
    collection = get_collection()

    if collection.count() == 0:
        return []

    all_data = collection.get(include=["metadatas"])

    doc_map: dict[str, dict] = {}
    for meta in all_data["metadatas"]:
        did = meta["doc_id"]
        if did not in doc_map:
            doc_map[did] = {
                "doc_id": did,
                "filename": meta["filename"],
                "num_chunks": 0,
            }
        doc_map[did]["num_chunks"] += 1

    return list(doc_map.values())
