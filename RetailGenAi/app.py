import os
import time
import tempfile
import streamlit as st

from utils.session_state import (
    initialize_session_state
)

from utils.file_processor import (
    process_file
)

from utils.rag_pipeline import (
    create_rag_chain
)

from utils.prompts import (
    SUMMARY_PROMPT,
    RECOMMENDATION_PROMPT
)

# -----------------------------------
# Initialize
# -----------------------------------

initialize_session_state()

# -----------------------------------
# Page Config
# -----------------------------------

st.set_page_config(
    page_title="RetailGenAi",
    layout="wide"
)

st.title("🤖 AI Document & Data Analyst")

st.markdown(
    "Upload a **CSV, JSON, PDF, or TXT** file "
    "to generate summaries and insights."
)

# -----------------------------------
# Sidebar
# -----------------------------------

with st.sidebar:

    st.header("1. Upload Data")

    upload_file = st.file_uploader(
        "Upload File",
        type=["csv", "pdf", "json", "txt"]
    )

    if st.session_state.processed_file:

        st.success(
            f"Current Uploaded File: "
            f"{st.session_state.processed_file}"
        )

    if upload_file is not None:

        st.success(
            f"Uploaded: {upload_file.name}"
        )

        if st.button(
            "Process & Index File",
            type="primary"
        ):

            st.session_state.summary = None

            st.session_state.recommendations = None

            st.session_state.messages = []

            ext = upload_file.name.split('.')[-1]

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=f".{ext}"
            ) as temp_file:

                temp_file.write(
                    upload_file.getbuffer()
                )

                temp_file_path = temp_file.name

            st.session_state.processed_file = (
                upload_file.name
            )

            with st.spinner(
                f"Indexing {upload_file.name}..."
            ):

                vectordb = process_file(
                    upload_file,
                    temp_file_path
                )

                retriever = vectordb.as_retriever(
                    search_kwargs={"k": 5}
                )

                st.session_state.rag_chain = (
                    create_rag_chain(
                        retriever
                    )
                )

                st.session_state.file_processed = True

            st.success(
                "Indexing Complete!"
            )

# -----------------------------------
# Main Section
# -----------------------------------

if st.session_state.rag_chain:

    # -----------------------------------
    # Summary
    # -----------------------------------

    if st.button(
        "📝 Generate Executive Summary"
    ):

        with st.spinner(
            "Generating summary..."
        ):

            start_time = time.time()

            st.session_state.summary = (
                st.session_state.rag_chain.invoke(
                    SUMMARY_PROMPT
                )
            )

            end_time = time.time()

            st.success(
                f"Summary generated in "
                f"{round(end_time-start_time,2)} sec"
            )

    if st.session_state.summary:

        st.subheader(
            "📄 Executive Summary"
        )

        st.info(
            st.session_state.summary
        )

        # -----------------------------------
        # Recommendations
        # -----------------------------------

        if st.button(
            "📌 Generate AI Recommendations"
        ):

            with st.spinner(
                "Generating recommendations..."
            ):

                start_time = time.time()

                st.session_state.recommendations = (
                    st.session_state.rag_chain.invoke(
                        RECOMMENDATION_PROMPT
                    )
                )

                end_time = time.time()

                st.success(
                    f"Recommendations generated in "
                    f"{round(end_time-start_time,2)} sec"
                )

        if st.session_state.recommendations:

            st.subheader(
                "📌 AI Recommendations"
            )

            st.info(
                st.session_state.recommendations
            )

    # -----------------------------------
    # Chat
    # -----------------------------------

    st.divider()

    st.subheader(
        "💬 Ask Questions about the Data"
    )

    for message in st.session_state.messages:

        with st.chat_message(
            message["role"]
        ):

            st.markdown(
                message["content"]
            )

    if prompt := st.chat_input(
        "Ask a question..."
    ):

        st.session_state.messages.append(
            {
                "role": "user",
                "content": prompt
            }
        )

        with st.chat_message("user"):

            st.markdown(prompt)

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                response = (
                    st.session_state.rag_chain.invoke(
                        prompt
                    )
                )

                st.markdown(response)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": response
            }
        )

else:

    st.info(
        "👈 Upload and process a file to begin."
    )