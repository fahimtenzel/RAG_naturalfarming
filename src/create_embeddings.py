from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from src.load_data import load_documents, split_documents
import os

def build_vectorstore():
    os.makedirs("embeddings", exist_ok=True)
    documents = load_documents("data")
    chunks = split_documents(documents)

    print(f"Loaded {len(documents)} documents, split into {len(chunks)} chunks.")

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    vectorstore = Chroma.from_documents(chunks, embedding=embeddings, persist_directory="embeddings")
    vectorstore.persist()
    print("✅ Vectorstore created and saved!")

if __name__ == "__main__":
    build_vectorstore()
