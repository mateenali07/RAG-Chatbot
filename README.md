# 🤖 Agentic AI RAG Chatbot

A powerful, robust Retrieval-Augmented Generation (RAG) chatbot built with **Streamlit**, **LangChain**, **ChromaDB**, and **Google Gemini Pro**.

This project was built to explore the capabilities of **Agentic AI** by allowing users to upload and intelligently interact with large PDF documents.

## 🚀 Features

- **Document Understanding**: Powered by `gemini-1.5-flash-latest` for deep reasoning.
- **Robust Ingestion**: Custom manual batching and throttling to strictly respect Gemini API (100 RPM) quotas.
- **High Efficiency**: Uses `gemini-embedding-001` for accurate and fast vector representation.
- **Persistent Memory**: Saves processed data locally (`chroma_db`) for instant loading on restart.
- **Progress Tracking**: Real-time progress bar for document ingestion.

## 🛠️ Tech Stack

- **Framework**: Streamlit
- **AI Orchestration**: LangChain (v1.0+)
- **Large Language Model (LLM)**: Google Gemini 1.5 Flash
- **Embeddings**: Google Gemini Embedding-001
- **Vector Database**: ChromaDB (Open-source)

## 📋 Installation & Use

1.  **Clone the Repository**:
    ```bash
    git clone <your-github-repo-link>
    cd <project-folder>
    ```

2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the App**:
    ```bash
    streamlit run app.py
    ```

4.  **Chat**:
    - Enter your **Gemini API Key** in the sidebar.
    - Wait for the document processing to complete.
    - Start asking questions about the document!

---
> Created as part of the **Saylani Mass IT Training (SMIT)** program.
