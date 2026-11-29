import requests

from backend.config import settings

PROMPT_TEMPLATE = """You are a helpful assistant. Answer the user's question based ONLY on the provided context. If the context does not contain enough information to answer, say so clearly.

Context:
{context}

Question: {question}

Answer:"""


def generate_answer(question: str, context_chunks: list[dict]) -> str:
    """
    Build a prompt from question + retrieved chunks, send to Ollama, return answer.
    context_chunks: list of dicts with at least a "text" key.
    """
    context_parts = []
    for i, chunk in enumerate(context_chunks, 1):
        context_parts.append(f"[Source {i}]: {chunk['text']}")
    context = "\n\n".join(context_parts)

    prompt = PROMPT_TEMPLATE.format(context=context, question=question)

    response = requests.post(
        f"{settings.OLLAMA_BASE_URL}/api/generate",
        json={
            "model": settings.OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
        },
        timeout=120,
    )
    response.raise_for_status()

    return response.json()["response"]
