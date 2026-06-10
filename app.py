# app.py
import streamlit as st
import os
from dotenv import load_dotenv
from src.pipeline import FreeProductionRAG

# Load environment configurations
load_dotenv()

# Configure web browser window title and visual style layout
st.set_page_config(
    page_title="Cospas-Sarsat SAR Assistant",
    page_icon="🛸",
    layout="wide"
)

# -------------------------------------------------------------
# CACHE THE ENGINE TO PREVENT RELOADING MODELS ON RE-RENDERS
# -------------------------------------------------------------
@st.cache_resource
def load_rag_pipeline():
    """Initializes and caches the pipeline so it only loads once."""
    try:
        return FreeProductionRAG()
    except Exception as e:
        st.error(f"❌ Initialization Failed. Verify your .env keys. Error: {str(e)}")
        return None

# Instantiate pipeline instance
pipeline = load_rag_pipeline()

# -------------------------------------------------------------
# GRAPHICAL SIDEBAR LAYOUT
# -------------------------------------------------------------
with st.sidebar:
    st.title("🛸 System Metrics Dashboard")
    st.markdown("---")
    st.subheader("Current Settings")
    st.info(f"🧬 **LLM Model:** `llama-3.1-8b-instant`  \n🛰️ **Vector Store:** Qdrant Cloud Free")
    st.markdown("---")
    st.subheader("Operational SLA Target")
    st.warning("⚠️ **Max Latency Allowed:** `4500 ms`  \n🔒 **Citation Boundary:** Enforced Strict")
    st.markdown("---")
    if st.button("🧹 Clear Conversation History"):
        st.session_state.messages = []
        st.rerun()

# -------------------------------------------------------------
# MAIN APP WEB PAGE CONTENT
# -------------------------------------------------------------
st.title("🛰️ Cospas-Sarsat Search & Rescue")
st.subheader("\"Ask My Docs\" Mission Support Automation Platform")
st.markdown("##### *Hybrid Retrieval System (BM25 + Dense Vectors)*")
st.markdown("---")

# Initialize stateful conversation memory if it doesn't exist yet
if "messages" not in st.session_state:
    st.session_state.messages = []

# Redraw persistent historical text logs inside browser viewport
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "latency" in msg:
            st.caption(f"⏱️ Generation speed: {msg['latency']:.2f} ms")

# -------------------------------------------------------------
# INTERACTIVE CHAT INTAKE COMPONENT LOGIC
# -------------------------------------------------------------
if user_query := st.chat_input("Enter your mission planning or technical documentation query..."):
    
    # 1. Output human user text bubble immediately
    with st.chat_message("user"):
        st.markdown(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})

    # 2. Trigger backend process using a reactive visual loading spinner
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        metrics_placeholder = st.caption("📡 Querying hybrid indices...")
        
        with st.spinner("Processing documents and applying citation constraints..."):
            if pipeline:
                # Fire query into your optimized backend
                result = pipeline.run(user_query)
                answer = result["answer"]
                latency = result["latency_ms"]
                
                # Render results to UI viewport
                response_placeholder.markdown(answer)
                metrics_placeholder.markdown(f"⏱️ Complete transaction processing speed: **{latency:.2f} ms**")
                
                # Append to memory matrix to persist across visual frame updates
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "latency": latency
                })
            else:
                st.error("RAG pipeline engine is uninitialized.")
