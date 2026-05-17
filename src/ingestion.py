import os
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

CHROMA_PATH = "chroma_store"

def load_embedding_model():
    """
    Initializes and returns the HuggingFace local embedding model.
    """
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def extract_text_from_pdf(uploaded_file) -> str:
    """
    Extracts and returns the text content from an uploaded PDF file stream.
    """
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text


def split_into_chunks(text: str) -> list:
    """
    Splits the extracted text into manageable chunks for vectorization.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", " "]  # Try to split on natural boundaries first
    )
    return splitter.split_text(text)


def ingest_document(uploaded_file, doc_name: str) -> int:
    """
    Processes the uploaded PDF, extracts text, chunks it, generates embeddings, 
    and persists them to the Chroma vector store. 
    Returns the number of chunks processed.
    """
    raw_text = extract_text_from_pdf(uploaded_file)

    if not raw_text.strip():
        raise ValueError("Could not extract text from this PDF. It may be scanned/image-based.")

    chunks = split_into_chunks(raw_text)

    metadatas = [{"source": doc_name, "chunk_index": i} for i, _ in enumerate(chunks)]

    embeddings = load_embedding_model()

    vectorstore = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        metadatas=metadatas,
        persist_directory=CHROMA_PATH,
        collection_name="financial_docs"
    )

    return len(chunks)