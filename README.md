# FinRAG — Financial Document Q&A System

A RAG (Retrieval-Augmented Generation) pipeline that lets you upload financial PDFs — annual reports, quarterly earnings, 10-Ks — and ask questions, getting grounded answers with source citations.

Built to solve a real problem: LLMs hallucinate financial data. FinRAG forces the model to answer **only from your uploaded document**, with every claim traceable to a specific chunk.


---

## How It Works

```
PDF Upload → Text Extraction → Chunking → Embedding → ChromaDB
                                                           ↓
User Question → Embed Question → Similarity Search → Top-K Chunks → Groq LLM → Cited Answer
```

1. **Ingestion** — PyPDF2 extracts text; LangChain splits it into 800-character chunks with 100-character overlap to preserve context across boundaries
2. **Embedding** — Each chunk is embedded using `all-MiniLM-L6-v2` (local, free, no API cost) and stored in ChromaDB with source metadata
3. **Retrieval** — User's question is embedded the same way; ChromaDB finds the 4 most semantically similar chunks
4. **Generation** — Groq's `llama-3.1-8b-instant` receives only the retrieved chunks and a strict system prompt preventing it from answering outside the document

---

## Stack

| Component | Technology |
|---|---|
| UI | Streamlit |
| PDF Extraction | PyPDF2 |
| Chunking & Orchestration | LangChain |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` |
| Vector Store | ChromaDB |
| LLM | Groq API (`llama-3.1-8b-instant`) |

---

## Project Structure

```
finrag/
│
├── app.py                  # Streamlit UI
├── src/
│   ├── ingestion.py        # PDF → chunks → ChromaDB
│   ├── retrieval.py        # Question → relevant chunks
│   └── generation.py       # Chunks + question → cited answer
│
├── chroma_store/           # Persisted vector DB (auto-created)
├── requirements.txt
└── .env                    # GROQ_API_KEY
```

---

## Setup

**1. Clone the repo**
```bash
git clone https://github.com/samarthpatel03/finrag.git
cd finrag
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Add your Groq API key**

Create a `.env` file in the root:
```
GROQ_API_KEY=your_key_here
```
Get a free key at [console.groq.com](https://console.groq.com)

**4. Run**
```bash
streamlit run app.py
# or if using uv:
uv run streamlit run app.py
```

---

## Usage

1. Upload a financial PDF using the sidebar (annual report, earnings release, 10-K, etc.)
2. Click **Ingest Document** — wait for the chunk count confirmation
3. Type your question in the main area
4. Get a grounded answer with source chunk citations

**Example questions tried:**
- *"What was Nvidia's gross margin in Q3 FY2025?"*
- *"What reasons did management give for revenue growth?"*
- *"Summarise the risk factors mentioned in this report"*

---

## Design Decisions Worth Noting

**Why local embeddings?** Using `all-MiniLM-L6-v2` instead of OpenAI's embedding API means zero cost per query and no external dependency for the vector search step. Groq API is only called once — for the final answer generation.

**Why chunk overlap?** Financial data often spans sentence boundaries. A revenue figure and its explanation might be in adjacent sentences that land in different chunks. 100-character overlap ensures neither gets orphaned.

**Why a strict system prompt?** Without explicitly constraining the LLM to the retrieved context, it will blend document content with its training data. For financial figures, that's not a minor issue — it's a correctness failure.

---

## Limitations

- Scanned/image-based PDFs won't work — PyPDF2 only extracts digital text
- Tables in PDFs are extracted as raw text, which degrades structured data quality
- Single document per session — multi-document comparison is in progress

---

## Related Projects

- **[Quantyx](https://github.com/samarthpatel03/quantitative-market-analysis)** — ML-based stock prediction for NSE/BSE stocks using Random Forest, walk-forward validation, and VADER sentiment analysis

---

## Author

**Samarth Patel** — [LinkedIn](https://linkedin.com/in/samarthpatel03) · [GitHub](https://github.com/samarthpatel03)