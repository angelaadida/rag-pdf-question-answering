# Dataset Description — Document Processing in RAG

## Overview

Unlike traditional ML projects with fixed datasets, RAG works with **any PDF documents you provide**. The system processes them at runtime into a searchable vector database.

## Supported Input Format

| Property | Value |
|---|---|
| **File type** | PDF (.pdf) |
| **Location** | `./data/` folder |
| **Discovery** | Recursive — finds all PDFs in subfolders |
| **Language** | Any (English, Vietnamese, etc.) |

## Document Processing Pipeline

### Step 1 — Loading
```python
loader = DirectoryLoader(
    path="./data",
    glob="**/*.pdf",           # find all PDFs recursively
    loader_cls=UnstructuredFileLoader,
    use_multithreading=True    # faster loading for many files
)
docs = loader.load()
```

### Step 2 — Chunking
```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200,           # ~200-300 words per chunk
    chunk_overlap=200,         # overlap to preserve context at boundaries
    separators=["\n\n", "\n", ".", " ", ""]
)
splits = text_splitter.split_documents(docs)
```

**Why chunking?**
- LLMs have a limited context window — can't process entire PDFs at once
- Smaller chunks allow more precise retrieval of relevant content
- Overlap prevents important information from being split across chunk boundaries

### Step 3 — Embedding
```python
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)
```

Each chunk is converted to a **1536-dimensional vector** that captures its semantic meaning.

### Step 4 — Retrieval
```python
retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 5, "score_threshold": 0.3}
)
```

At query time:
- User question → converted to embedding vector
- FAISS finds **top-5 most similar chunks** (cosine similarity ≥ 0.3)
- Only relevant chunks are passed to the LLM

## Example Use Cases by Document Type

| Document Type | Example Questions |
|---|---|
| Company HR handbook | "What is the annual leave policy?" |
| Legal contract | "What are the termination conditions?" |
| Research paper | "What methodology was used in the study?" |
| Product manual | "How do I reset the device to factory settings?" |
| Financial report | "What was the net profit in Q3?" |
