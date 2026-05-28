import streamlit as st
import time

st.set_page_config(page_title="System Metrics", layout="wide")
st.title("⚙️ RAG System Metrics")

if "rag_chain" in st.session_state and st.session_state.rag_chain is not None:
    st.success("Vector Database Status: **Active**")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(label="Embedding Model", value="Text-Embedding-3")
        st.caption("Dimensionality: High")
        
    with col2:
        st.metric(label="LLM Engine", value="DeepSeek-V3")
        st.caption("Temperature: 0.1")
        
    with col3:
        st.metric(label="Retrieval K-Value", value="5 Chunks")
        st.caption("Strategy: Semantic Search")
        
    st.divider()
    
    st.markdown("### Simulated Generation Latency Test")
    if st.button("Run Latency Ping Test"):
        start_time = time.time()
        with st.spinner("Pinging LLM..."):
            # A simple fast prompt to test speed
            st.session_state.rag_chain.invoke("Say 'Pong' and nothing else.")
        end_time = time.time()
        
        st.info(f"⏱️ Generation Latency: **{round(end_time - start_time, 2)} seconds**")
        st.progress(100)

else:
    st.warning("System offline. Please upload and index a file on the main page to initialize the vector database.")