# Project Summary — RAG PDF Question Answering

## Objective
Build a Retrieval-Augmented Generation (RAG) pipeline that allows users to ask natural language questions about their own PDF documents, receiving accurate answers grounded strictly in the provided content.

## Technical Stack

| Component | Technology | Role |
|---|---|---|
| **Framework** | LangChain | Orchestrates the full RAG pipeline |
| **Document Loader** | UnstructuredFileLoader | Reads and parses PDF files |
| **Text Splitter** | RecursiveCharacterTextSplitter | Splits documents into chunks |
| **Embedding Model** | OpenAI text-embedding-3-small | Converts text chunks to vectors |
| **Vector Store** | FAISS (Meta AI) | Stores and retrieves vectors by similarity |
| **LLM** | GPT via OpenAI API (temperature=0) | Generates grounded answers |
| **Retrieval** | Similarity score threshold (≥0.3) | Filters irrelevant chunks |

## Implementation Details

### Document Processing
- Loads all PDF files from `./data/` directory recursively
- Splits documents into chunks of **1200 characters** with **200-character overlap** to preserve context at boundaries
- Uses `RecursiveCharacterTextSplitter` with separators: `[\n\n, \n, ., space]`

### Embedding & Retrieval
- Each chunk is converted to a **1536-dimensional vector** using `text-embedding-3-small`
- Vectors stored in **FAISS** (Facebook AI Similarity Search) — fast local vector database
- At query time, retrieves **top-5 most similar chunks** with score ≥ 0.3

### Answer Generation
- Retrieved chunks injected into a strict prompt template
- GPT answers **only from provided context** — refuses if information not found
- `temperature=0` ensures consistent, deterministic responses
- Source citation included in answers `(source:page)`

### Anti-Hallucination
- Prompt explicitly forbids outside knowledge
- If answer not in context → returns "I don't know based on the provided documents"
- Critical for legal, medical, and financial applications

## Project Structure

```
rag-pdf-question-answering/
├── main.py                # Full RAG pipeline
├── data/                  # PDF documents folder
├── notebook.ipynb         # Step-by-step walkthrough
├── dataset_description.md # Document processing details
├── project_summary.md
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## References
- [LangChain Documentation](https://docs.langchain.com/)
- [FAISS by Meta AI](https://github.com/facebookresearch/faiss)
- [OpenAI Embeddings](https://platform.openai.com/docs/guides/embeddings)
- [RAG — Lewis et al., 2020](https://arxiv.org/abs/2005.11401)
