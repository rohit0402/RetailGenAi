import json
import pandas as pd
import streamlit as st

from pdfminer.high_level import extract_text

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from langchain_chroma import Chroma

from utils.llm_config import embedding_model

# -----------------------------------
# Format Docs
# -----------------------------------

def format_docs(docs):

    return "\n\n".join(
        doc.page_content for doc in docs
    )

# -----------------------------------
# Process File
# -----------------------------------

def process_file(file, temp_path):

    ext = file.name.split('.')[-1].lower()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    # -----------------------------------
    # PDF
    # -----------------------------------

    if ext == "pdf":

        raw_text = extract_text(temp_path)

        chunks = text_splitter.split_text(
            raw_text
        )

    # -----------------------------------
    # CSV
    # -----------------------------------

    elif ext == "csv":

        df = pd.read_csv(temp_path)

        st.session_state.df = df

        raw_text = df.to_string(index=False)

        chunks = text_splitter.split_text(
            raw_text
        )

    # -----------------------------------
    # JSON
    # -----------------------------------

    elif ext == "json":

        with open(temp_path, 'r') as f:

            data = json.load(f)

        raw_text = json.dumps(
            data,
            indent=2
        )

        chunks = text_splitter.split_text(
            raw_text
        )

        try:

            st.session_state.df = pd.read_json(
                temp_path
            )

        except:

            st.session_state.df = None

    # -----------------------------------
    # TXT
    # -----------------------------------

    elif ext == "txt":

        with open(
            temp_path,
            "r",
            encoding="utf-8"
        ) as f:

            raw_text = f.read()

        chunks = text_splitter.split_text(
            raw_text
        )

    # -----------------------------------
    # Vector DB
    # -----------------------------------

    vectordb = Chroma.from_texts(
        chunks,
        embedding_model,
        persist_directory="chroma_db"
    )

    return vectordb