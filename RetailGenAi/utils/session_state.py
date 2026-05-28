import streamlit as st

def initialize_session_state():

    defaults = {
        "messages": [],
        "rag_chain": None,
        "df": None,
        "processed_file": None,
        "vectordb": None,
        "file_processed": False,
        "summary": None,
        "recommendations": None
    }

    for key, value in defaults.items():

        if key not in st.session_state:

            st.session_state[key] = value