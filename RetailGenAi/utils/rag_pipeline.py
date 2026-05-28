from langchain_core.prompts import (
    ChatPromptTemplate
)

from langchain_core.runnables import (
    RunnablePassthrough
)

from langchain_core.output_parsers import (
    StrOutputParser
)

from utils.prompts import RAG_TEMPLATE
from utils.file_processor import format_docs
from utils.llm_config import llm

# -----------------------------------
# Create RAG Chain
# -----------------------------------

def create_rag_chain(retriever):

    prompt = ChatPromptTemplate.from_template(
        RAG_TEMPLATE
    )

    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain