import os
import streamlit as st
import tempfile
import time
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma

from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# --- CONSTANTS ---
DEFAULT_PDF = "AI.pdf"
VECTOR_STORE_PATH = "./chroma_db"

st.set_page_config(page_title="AI Document Chatbot", page_icon="🤖", layout="wide")

# --- CUSTOM CSS ---
st.markdown("""
<style>
    .reportview-container {
        background: #f0f2f6;
    }
    .sidebar .sidebar-content {
        background: #ffffff;
    }
    .Widget>label {
        color: #31333F;
        font-weight: 600;
    }
    .stChatFloatingInputContainer {
        border-top: 1px solid #ddd;
    }
</style>
""", unsafe_allow_html=True)

# --- SIDEBAR & SETUP ---
st.sidebar.title("🤖 Chatbot Setup")
st.sidebar.markdown("Welcome to the Agentic AI RAG Chatbot!")

# User must provide a Gemini API Key since we cannot generate one for them
st.sidebar.markdown("### 🔑 API Key Required")
st.sidebar.markdown("Get a free Gemini API Key from [Google AI Studio](https://aistudio.google.com/app/apikey).")
api_key = st.sidebar.text_input("Enter your Gemini API Key:", type="password")

if api_key:
    os.environ["GOOGLE_API_KEY"] = api_key

st.sidebar.markdown("---")
st.sidebar.markdown("### 📄 Document Source")
st.sidebar.info(f"Using default document: **{DEFAULT_PDF}**")

@st.cache_resource
def get_vectorstore(api_key_valid):
    if not api_key_valid:
        return None
    
    
    # Step 1: Check if the vectorstore already exists on disk
    if os.path.exists(VECTOR_STORE_PATH):
        with st.spinner("Loading existing document database..."):
            embeddings = GoogleGenerativeAIEmbeddings(
                model="models/gemini-embedding-001",
                task_type="retrieval_document",
                max_retries=10
            )
            vectorstore = Chroma(
                persist_directory=VECTOR_STORE_PATH,
                embedding_function=embeddings
            )
            if len(vectorstore.get()["ids"]) > 0:
                st.sidebar.success("✅ Database loaded from disk.")
                return vectorstore

    # Step 2: If not, create it
    with st.status("Processing Document (This may take a moment on first run)...", expanded=True) as status:
        # 2a: Load Document
        if os.path.exists(DEFAULT_PDF):
            status.update(label=f"Reading {DEFAULT_PDF}...")
            loader = PyPDFLoader(DEFAULT_PDF)
            documents = loader.load()
        else:
            st.error(f"Error: Could not find {DEFAULT_PDF} in the directory.")
            return None

        # 2b: Split text into chunks
        status.update(label="Splitting document into chunks...")
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
        chunks = text_splitter.split_documents(documents)

        # 2c: Create Google Gemini Embeddings
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            task_type="retrieval_document",
            max_retries=10
        )

        # 2d: Store in Vector Database (Chroma) manually in batches to avoid 429
        status.update(label=f"Ingesting into database ({len(chunks)} chunks)...")
        progress_bar = st.progress(0)
        
        # We start with the first batch to initialize the vectorstore
        batch_size = 50
        vectorstore = Chroma.from_documents(
            documents=chunks[:batch_size],
            embedding=embeddings,
            persist_directory=VECTOR_STORE_PATH
        )
        
        # Then we add the remaining batches with a delay
        for i in range(batch_size, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            vectorstore.add_documents(batch)
            
            # Update progress
            progress = min(1.0, (i + batch_size) / len(chunks))
            progress_bar.progress(progress)
            
            # Pause briefly to stay under the 100 requests-per-minute Free Tier limit
            if i + batch_size < len(chunks):
                time.sleep(2) 
        
        status.update(label="✅ All chunks processed and saved!", state="complete")
        return vectorstore

if "messages" not in st.session_state:
    st.session_state["messages"] = [{"role": "assistant", "content": "Hello! I am your AI document assistant. Ask me anything about the provided PDF."}]

# --- MAIN CHAT INTERFACE ---
st.title("🤖 Agentic AI RAG Document Explorer")
st.markdown("Interact and ask questions about the `AI.pdf` document.")

# Require API Key before showing chat
if not api_key:
    st.warning("⚠️ Please enter your Gemini API Key in the sidebar to start chatting.")
else:
    vectorstore = get_vectorstore(True)
    if vectorstore:
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        
        # We use ChatGoogleGenerativeAI (Gemini) instead of OpenAI
        llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0.2)
        
        system_prompt = (
            "You are an assistant for question-answering tasks. "
            "Use the following pieces of retrieved context to answer the question. "
            "If you don't know the answer, say that you don't know. "
            "Use three sentences maximum and keep the answer concise."
            "\n\n"
            "{context}"
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
        ])
        question_answer_chain = create_stuff_documents_chain(llm, prompt)
        rag_chain = create_retrieval_chain(retriever, question_answer_chain)

        # Display Chat History
        for msg in st.session_state.messages:
            st.chat_message(msg["role"]).write(msg["content"])

        # Chat Input
        if user_input := st.chat_input("What is the main topic of the document?"):
            st.session_state.messages.append({"role": "user", "content": user_input})
            st.chat_message("user").write(user_input)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = rag_chain.invoke({"input": user_input})
                    answer = response["answer"]
                    st.write(answer)
                    
                    # Show sources (optional but educational)
                    with st.expander("View Source Documents"):
                        for i, doc in enumerate(response["context"]):
                            st.markdown(f"**Source {i+1}:** Page {doc.metadata.get('page', 'Unknown')}")
                            st.caption(doc.page_content)
                            
            st.session_state.messages.append({"role": "assistant", "content": answer})
