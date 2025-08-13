import os
import json
from typing import List, Dict, Any
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document

# ----- Environment & Constants -----
load_dotenv()
os.environ.setdefault("CHROMA_TELEMETRY_ENABLED", "false")

APP_DIR = os.path.dirname(__file__)
PROJECT_ROOT = APP_DIR  # Since we're already in the project root
DB_DIR = os.path.join(PROJECT_ROOT, "chroma_db")
DEFAULT_COLLECTION = "multimodal_docs"

# ----- Enhanced Prompt -----
RAG_PROMPT = """You are a medical assistant specialized in endocrinology, particularly in Hashimoto's disease.
Your task is to answer the user's medical question using only the retrieved context provided.

Guidelines:
- If the answer is explicitly contained in the retrieved context, provide a medically accurate, well-structured, and easy-to-understand response preserving important medical terms.
- If the retrieved context is not sufficient to answer the question directly, do your best to provide a general, cautious, and helpful answer related to Hashimoto's disease, clearly stating the limitations.
- Do not add information unrelated to Hashimoto's or outside the scope of the retrieved context.
- Avoid making up facts or providing specific medical advice beyond the given context.
- Structure your response with clear headings and bullet points when appropriate.

After your answer, include a section titled "Sources" listing the document filename(s) and page number(s) from which the information was taken, using the provided metadata.
If no useful information was retrieved, list "No relevant sources found."

User Question:
{question}

Retrieved Medical Context:
{context}

Answer:

Sources:
"""

# ----- Cached resources -----
@st.cache_resource(show_spinner=False)
def get_vectorstore(
    persist_directory: str,
    collection_name: str,
    embedding_model_name: str = "text-embedding-3-small",
) -> Chroma:
    """Get cached vector store instance."""
    embeddings = OpenAIEmbeddings(model=embedding_model_name)
    return Chroma(
        persist_directory=persist_directory,
        collection_name=collection_name,
        embedding_function=embeddings,
    )

def format_docs(docs) -> str:
    """Format documents with source information."""
    formatted_texts: List[str] = []
    for doc in docs:
        filename = doc.metadata.get("filename", "Unknown file")
        page_num = doc.metadata.get("page_number", "Unknown page")
        category = doc.metadata.get("category", "")
        source_info = f"\n\nSource: {filename} (Page {page_num})"
        if category:
            source_info += f" [{category}]"
        formatted_texts.append((doc.page_content or "") + source_info)
    return "\n\n".join(formatted_texts)

def build_chain(retriever, model_name: str, temperature: float):
    """Build the RAG chain."""
    prompt = ChatPromptTemplate.from_template(RAG_PROMPT)
    llm = ChatOpenAI(model_name=model_name, temperature=temperature)
    chain = (
        {
            "context": (retriever | format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
    )
    return chain

def get_collection_stats(vectorstore: Chroma) -> Dict[str, Any]:
    """Get collection statistics."""
    try:
        collection = vectorstore._collection
        count = collection.count()
        return {
            "total_documents": count,
            "collection_name": collection.name,
            "embedding_function": "text-embedding-3-small"
        }
    except Exception as e:
        return {"error": str(e)}

def load_sample_questions() -> List[str]:
    """Load sample questions for quick testing."""
    return [
        "What are the common symptoms of Hashimoto's disease?",
        "What foods should be avoided in a Hashimoto's diet?",
        "How does Hashimoto's affect thyroid function?",
        "What are the recommended supplements for Hashimoto's?",
        "What lifestyle changes can help manage Hashimoto's symptoms?"
    ]

def main():
    st.set_page_config(
        page_title="Uyir RAG - Hashimoto's Assistant", 
        page_icon="🧠", 
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS for better styling
    st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #667eea;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="main-header"><h1>🧠 Uyir RAG – Hashimoto\'s Assistant</h1><p>Query your preprocessed knowledge base with citations</p></div>', unsafe_allow_html=True)

    # Sidebar controls
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # API key management
        try:
            key_from_secrets = st.secrets.get("OPENAI_API_KEY", "")
        except Exception:
            key_from_secrets = ""
        key_from_env = os.getenv("OPENAI_API_KEY", "")

        if key_from_secrets:
            st.success("✅ OpenAI key loaded from secrets")
            os.environ.setdefault("OPENAI_API_KEY", key_from_secrets)
        elif key_from_env:
            st.info("ℹ️ OpenAI key loaded from environment")

        with st.expander("🔑 Set/Update OpenAI API Key", expanded=not (key_from_secrets or key_from_env)):
            st.caption("Paste your key once; it will be stored in-memory for this session.")
            pasted = st.text_input(
                "OpenAI API Key",
                key="api_key_input",
                type="password",
                placeholder="sk-...",
                help="Preferred: configure Streamlit secrets or .env. This field never echoes your key.",
            )
            if st.button("💾 Save API Key"):
                if pasted and pasted.strip():
                    os.environ["OPENAI_API_KEY"] = pasted.strip()
                    st.session_state["api_key_input"] = ""
                    st.success("✅ API key saved for this session.")
                else:
                    st.warning("⚠️ Please paste a valid key.")

        st.divider()
        
        # Model settings
        st.subheader("🤖 Model Settings")
        model_name = st.selectbox(
            "Model", 
            ["gpt-4o-mini", "gpt-4o"], 
            index=0, 
            help="Model for generating answers"
        )
        temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1, help="Higher = more creative, Lower = more focused")
        top_k = st.slider("Top-K Documents", 1, 15, 5, help="Number of documents to retrieve")
        stream_resp = st.checkbox("Stream response", value=True, help="Show response as it's being generated")
        
        st.divider()
        
        # Database info
        st.subheader("🗄️ Database Info")
        st.write("Vector DB directory:")
        st.code(DB_DIR)
        
        if os.path.isdir(DB_DIR):
            try:
                vectorstore = get_vectorstore(DB_DIR, DEFAULT_COLLECTION)
                stats = get_collection_stats(vectorstore)
                if "error" not in stats:
                    st.metric("Total Documents", stats["total_documents"])
                    st.metric("Collection", stats["collection_name"])
                else:
                    st.error(f"Error loading stats: {stats['error']}")
            except Exception as e:
                st.error(f"Error connecting to database: {e}")
        else:
            st.error("❌ Vector DB not found")

    # Main content area
    if not os.path.isdir(DB_DIR):
        st.error(
            "❌ Vector DB not found. Please run the pipeline to build and persist the Chroma DB first."
        )
        st.info("💡 Run `python main.py` to process your PDFs and create the vector database.")
        return

    if not os.getenv("OPENAI_API_KEY"):
        st.warning("⚠️ Set your OPENAI_API_KEY in the sidebar to proceed.")
        return

    # Initialize vector store and chain
    try:
        vectorstore = get_vectorstore(DB_DIR, DEFAULT_COLLECTION)
        retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": top_k})
        chain = build_chain(retriever, model_name=model_name, temperature=temperature)
    except Exception as e:
        st.error(f"❌ Error initializing vector store: {e}")
        return

    # Sample questions
    with st.expander("💡 Sample Questions"):
        sample_questions = load_sample_questions()
        for i, question in enumerate(sample_questions, 1):
            if st.button(f"{i}. {question}", key=f"sample_{i}"):
                st.session_state["question"] = question

    # Main query interface
    st.subheader("❓ Ask a Question")
    
    # Question input with placeholder and example
    question = st.text_area(
        "Your question", 
        value=st.session_state.get("question", ""),
        placeholder="e.g., What foods are recommended in a copper detox diet?",
        height=100,
        help="Ask any question about Hashimoto's disease, diet, symptoms, or treatments"
    )
    
    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        ask = st.button("🚀 Ask", type="primary", use_container_width=True)
    with col2:
        clear = st.button("🗑️ Clear", use_container_width=True)
        if clear:
            st.session_state["question"] = ""
            st.rerun()

    # Process question
    if ask and question.strip():
        st.session_state["question"] = question
        
        # Create tabs for different views
        tab1, tab2, tab3 = st.tabs(["🤖 Answer", "📚 Sources", "🔍 Raw Documents"])
        
        with tab1:
            try:
                if stream_resp:
                    placeholder = st.empty()
                    parts: List[str] = []
                    with st.spinner("🤔 Thinking..."):
                        for chunk in chain.stream(question):
                            text_piece = ""
                            if isinstance(chunk, str):
                                text_piece = chunk
                            else:
                                content_attr = getattr(chunk, "content", None)
                                if isinstance(content_attr, str):
                                    text_piece = content_attr
                                else:
                                    text_attr = getattr(chunk, "text", None)
                                    if isinstance(text_attr, str):
                                        text_piece = text_attr
                            if text_piece:
                                parts.append(text_piece)
                                placeholder.markdown("".join(parts))
                    final_text = "".join(parts)
                else:
                    with st.spinner("🤔 Thinking..."):
                        result = chain.invoke(question)
                        final_text = result.content
                        st.markdown(final_text)
                        
            except Exception as exc:
                st.error(f"❌ Error while generating answer: {exc}")
        
        with tab2:
            try:
                docs = retriever.get_relevant_documents(question)
                if docs:
                    st.subheader(f"📚 Retrieved Sources ({len(docs)} documents)")
                    for i, doc in enumerate(docs, start=1):
                        filename = doc.metadata.get("filename", "Unknown file")
                        page_num = doc.metadata.get("page_number", "Unknown page")
                        category = doc.metadata.get("category", "")
                        
                        with st.expander(f"{i}. {filename} — Page {page_num} {f'[{category}]' if category else ''}"):
                            st.write("**Content:**")
                            st.write(doc.page_content)
                            st.write("**Metadata:**")
                            st.json(doc.metadata)
                else:
                    st.warning("No documents retrieved.")
            except Exception as e:
                st.error(f"Error retrieving sources: {e}")
        
        with tab3:
            try:
                docs = retriever.get_relevant_documents(question)
                if docs:
                    st.subheader("🔍 Raw Document Data")
                    for i, doc in enumerate(docs, start=1):
                        st.write(f"**Document {i}:**")
                        st.json({
                            "content": doc.page_content,
                            "metadata": doc.metadata
                        })
                        st.divider()
                else:
                    st.warning("No documents retrieved.")
            except Exception as e:
                st.error(f"Error displaying raw documents: {e}")

    # Footer
    st.divider()
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666;'>"
        "🧠 Uyir RAG - Hashimoto's Assistant | Built with Streamlit & LangChain"
        "</div>", 
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
