import os
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv

load_dotenv()

def build_prompt(question: str, chunks: list) -> tuple[str, list]:
    """
    Constructs the context block from retrieved chunks.
    Returns the formatted context and a list of source references.
    """
    context_parts = []
    sources = []

    for doc, score in chunks:
        source = doc.metadata.get("source", "Unknown")
        chunk_idx = doc.metadata.get("chunk_index", "?")
        context_parts.append(f"[Source: {source}, Chunk {chunk_idx}]\n{doc.page_content}")
        sources.append({"source": source, "chunk": chunk_idx, "score": round(score, 4)})

    context = "\n\n---\n\n".join(context_parts)
    return context, sources


def generate_answer(question: str, chunks: list) -> dict:
    """
    Generates a response to the user's question grounded in the retrieved context chunks.
    Returns the answer and a list of citation sources.
    """
    context, sources = build_prompt(question, chunks)

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.1,
    )

    system_prompt = """You are a financial document analyst.
Answer the user's question using ONLY the provided context from their uploaded documents.
If the answer is not present in the context, say: "I couldn't find this in the uploaded documents."
Always mention which source/chunk your answer comes from.
Be precise and concise. Do not speculate beyond what's written."""

    user_message = f"""Context from uploaded financial documents:

{context}

---

Question: {question}

Answer based strictly on the context above:"""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_message)
    ]

    response = llm.invoke(messages)

    return {
        "answer": response.content,
        "sources": sources
    }