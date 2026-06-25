# Agnostic Multi-Textbook RAG Engine 🏛️

A generalized, local Retrieval-Augmented Generation (RAG) pipeline designed to ingest arbitrary unstructured text libraries, index them semantically, and serve context-grounded factual answers via a local LLM. 

This platform features a decoupled architecture with **zero hardcoded dependencies or topic constraints**. You can drop any historical text, technical documentation, or textbook file into the library directory, and the system automatically updates its vector indexes, tracks source metadata, and strictly enforces factual context boundaries.

---

## 🏗️ System Architecture

The engine is built around clean separation of concerns, ensuring high scalability and modular data ingestion:

* **Dynamic Ingestion Layer (src/ingestor.py):** Automatically scans a physical file directory, parses plain-text files (.txt), extracts source file metadata, and dynamically generates overlapping semantic text chunks.
* **Vector Indexing Service (src/vector_service.py):** Utilizes HuggingFaceEmbeddings and a localized Chroma database to map text segments into mathematical vectors, isolating collections by file source.
* **Inference Guardrail Layer (src/llm_service.py):** Hooks into a local Llama 3 model via Ollama. It forces strict context-grounded prompt boundaries, prohibiting hallucinations or the leakage of pre-trained historical facts outside the retrieved source material.

---

## 🛠️ Project Directory Tree

* **library/** - Target directory for plain text documents (.txt)
* **data/database/** - Local Chroma binary storage files
* **src/config.py** - Environment mapping and model allocations
* **src/ingestor.py** - Agnostic directory parsing and text chunking
* **src/vector_service.py** - Local vector compilation and similarity matching
* **src/llm_service.py** - Prompt engineering and strict local inference
* **main.py** - End-to-end interactive simulation terminal
* **README.md**

---

## 🚀 Quick Start Guide

### 1. Prerequisites
Ensure you have Python 3.10+ installed along with Ollama running locally. Pull the local Llama 3 instance to your machine using:
* **ollama pull llama3**

### 2. Environment Setup
Clone the repository and install the required engineering libraries:
* **python -m venv venv**
* **.\venv\Scripts\activate**
* **pip install langchain langchain-chroma langchain-huggingface langchain-ollama sentence-transformers**

### 3. Load the Knowledge Base Library
Drop any arbitrary plain-text textbook file into the **library/** folder. Ensure the filename represents the topic (e.g., `french_revolution.txt`).

### 4. Execute the System
To run the end-to-end multi-book terminal interface, set your python path and run the main orchestration script from the root folder:
* **$env:PYTHONPATH="."**
* **python .\main.py**

---

## 📊 Evaluation & Boundary Safeguards

This engine features rigid factual guardrails. When the user asks a question, the local vector index isolates the exact text blocks relevant to the query and pipes them alongside specific instructional context to the LLM. 

### Factual Isolation Proof:
* **In-Context Queries:** If you ask "What were Jefferson Davis's flaws?", the system dynamically identifies the `civil_war.txt` fragments and returns a direct, bulleted extraction of the source data.
* **Out-of-Context Queries:** If you ask "Who won the Civil War?" but the text in `civil_war.txt` only covers the war up to the First Battle of Bull Run, the engine explicitly returns its built-in fallback indicator: "Therefore, I cannot find that specific detail in our primary textbook material."
  
This guarantees the local intelligence cannot act as a rogue search engine or invent facts outside your explicit document library.
