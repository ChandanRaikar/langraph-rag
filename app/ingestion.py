import hashlib
from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

from app.config import (
    DOCUMENT_PATH,
    VECTORSTORE_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)


LOADERS = {
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".txt": TextLoader,
}


def load_documents():
    documents = []

    for file_path in Path(DOCUMENT_PATH).rglob("*"):
        if not file_path.is_file():
            continue

        loader_class = LOADERS.get(file_path.suffix.lower())
        if loader_class is None:
            continue

        try:
            docs = loader_class(str(file_path)).load()
            for doc in docs:
                # Keep a relative path so files with identical names are distinguishable.
                doc.metadata["source"] = str(file_path.relative_to(DOCUMENT_PATH))
            documents.extend(docs)
        except Exception as exc:
            print(f"Could not load {file_path}: {exc}")

    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    return splitter.split_documents(documents)


def get_embeddings():
    return OpenAIEmbeddings(model=EMBEDDING_MODEL)


def create_vectorstore(chunks):
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(VECTORSTORE_PATH),
    )

    ids = []
    for chunk in chunks:
        identity = "|".join([
            chunk.metadata.get("source", ""),
            str(chunk.metadata.get("page", "")),
            str(chunk.metadata.get("start_index", "")),
            chunk.page_content,
        ])
        ids.append(hashlib.sha256(identity.encode("utf-8")).hexdigest())

    # Chroma upserts by ID, making repeat ingestion of unchanged chunks idempotent.
    vectorstore.add_documents(documents=chunks, ids=ids)
    return vectorstore


def ingest():
    documents = load_documents()
    if not documents:
        print(f"No PDF, DOCX, or TXT documents found in: {DOCUMENT_PATH}")
        return None

    chunks = split_documents(documents)
    create_vectorstore(chunks)

    print(f"Loaded document pages/files: {len(documents)}")
    print(f"Created chunks: {len(chunks)}")
    print("Ingestion completed.")
    return len(chunks)


if __name__ == "__main__":
    ingest()
