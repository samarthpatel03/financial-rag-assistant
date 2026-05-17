from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

CHROMA_PATH = "chroma_store"

def get_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings,
        collection_name="financial_docs"
    )


def retrieve_relevant_chunks(question: str, k: int = 4) -> list:
    """
    Retrieves the topmost semantic matching text chunks from the vector store 
    based on the provided query.
    """
    vectorstore = get_vectorstore()
    results = vectorstore.similarity_search_with_score(question, k=k)
    return results