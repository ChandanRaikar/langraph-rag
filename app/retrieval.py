from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from app.config import (
    VECTORSTORE_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    RETRIEVAL_K,
)


def get_vectorstore():
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=OpenAIEmbeddings(model=EMBEDDING_MODEL),
        persist_directory=str(VECTORSTORE_PATH),
    )


def get_retriever():
    return get_vectorstore().as_retriever(
        search_type="similarity",
        search_kwargs={"k": RETRIEVAL_K},
    )


def retrieve_documents(query: str):
    return get_retriever().invoke(query)
