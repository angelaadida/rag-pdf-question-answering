# 📄 RAG PDF Question Answering

A **Retrieval-Augmented Generation (RAG)** system that allows you to ask questions about your own PDF documents using AI. The model answers **only based on the provided documents** — no hallucination, no outside knowledge.

---

## 📌 Project Overview

| Item | Detail |
|---|---|
| **Task** | Document Question Answering |
| **Technique** | RAG (Retrieval-Augmented Generation) |
| **LLM** | GPT (OpenAI) |
| **Embedding** | text-embedding-3-small (OpenAI) |
| **Vector Store** | FAISS |
| **Framework** | LangChain |
| **Input** | PDF files |
| **Output** | Accurate answers grounded in your documents |

---

## 🌍 Real-World Applications

Before AI, finding specific information inside hundreds of pages of documents required humans to read everything manually — slow, expensive, and error-prone. This RAG system automates that process: you ask a question in plain language and get an accurate, cited answer instantly.

| Domain | Human Need | How This Project Helps |
|---|---|---|
| 🏢 **Enterprise** | Employees need to find information in internal documents, manuals, and policies quickly | Chatbot that answers questions about HR handbooks, SOPs, and company regulations instantly |
| ⚖️ **Legal** | Lawyers need to extract specific clauses from lengthy contracts and legal documents | AI that reads hundreds of pages and pinpoints the exact relevant clause in seconds |
| 🏥 **Healthcare** | Doctors need to reference medical research papers and clinical guidelines during consultations | Instant answers from medical literature without leaving the patient's side |
| 🎓 **Education** | Students need to find relevant content across multiple textbooks and lecture notes | AI study assistant that answers questions directly from course materials |
| 🏦 **Finance** | Analysts need to extract key figures from annual reports and financial statements | Automated extraction of specific financial data from hundreds of PDF reports |
| 🏭 **Manufacturing** | Engineers need to look up technical specifications in product manuals | Instant answers from complex technical documentation without manual searching |

> **The core insight:** A company may have thousands of internal documents. Before RAG, finding the right information required dedicated staff or hours of manual searching. This system lets anyone ask a question in plain language and get an accurate, document-grounded answer in seconds — while ensuring the AI **never makes up information** that is not in the source documents.

---

## 🗂️ Project Structure

```
rag-pdf-question-answering/
├── main.py                # RAG pipeline — load, embed, retrieve, answer
├── data/                  # Place your PDF files here
│   └── your_document.pdf
├── notebook.ipynb         # End-to-end walkthrough (Colab-ready)
├── dataset_description.md # How the system processes documents
├── project_summary.md     # Technical summary
├── requirements.txt       # Required packages
├── .env.example           # Environment variable template
├── .gitignore
└── README.md
```

---

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

---

## 🔑 Setup API Key

Create a `.env` file in the project root:

```bash
OPENAI_API_KEY=your_openai_api_key_here
```



---

## 📦 Add Your Documents

Place your PDF files inside the `data/` folder:

```
data/
├── company_handbook.pdf
├── legal_contract.pdf
└── research_paper.pdf
```

---

## 🚀 Usage

```bash
python main.py
```

Then type your question:

```
Question: What is the refund policy?
Answer: According to the document (source: company_handbook.pdf), the refund policy states that...
```

---

## 🧠 How It Works — RAG Pipeline

```
📁 PDF Files
    ↓
📖 Document Loader (LangChain UnstructuredFileLoader)
    ↓
✂️  Text Splitter (chunk_size=1200, overlap=200)
    ↓
🔢 Embedding Model (text-embedding-3-small)
    ↓
🗄️  FAISS Vector Store (similarity search)
    ↓
❓ User Question → Retrieve top-5 relevant chunks
    ↓
🤖 GPT (temperature=0) → Generate grounded answer
    ↓
✅ Answer with source citation
```

### Key Design Choices

| Choice | Reason |
|---|---|
| `chunk_size=1200` | Large enough to preserve context, small enough for precise retrieval |
| `chunk_overlap=200` | Prevents information loss at chunk boundaries |
| `score_threshold=0.3` | Only retrieve chunks with sufficient relevance |
| `temperature=0` | Deterministic answers — no creativity, maximum accuracy |
| Strict prompt rules | AI refuses to answer if information is not in the documents |

---

## 🛡️ Anti-Hallucination Design

The system prompt enforces strict rules:

```
1) Use ONLY the provided context to answer.
2) If the answer is not in the context → say "I don't know based on the provided documents."
3) Do NOT use outside knowledge or web information.
4) Cite sources as (source:page) where applicable.
```

This ensures the AI **never fabricates information** — critical for legal, medical, and financial use cases.

---

## 🛠️ Requirements

```
langchain
langchain-community
langchain-openai
langchain-text-splitters
faiss-cpu
openai
python-dotenv
unstructured
pypdf
```

---

## 📚 References

- [LangChain Documentation](https://docs.langchain.com/)
- [FAISS by Meta AI](https://github.com/facebookresearch/faiss)
- [OpenAI Embeddings](https://platform.openai.com/docs/guides/embeddings)
- [RAG — Lewis et al., 2020](https://arxiv.org/abs/2005.11401)
