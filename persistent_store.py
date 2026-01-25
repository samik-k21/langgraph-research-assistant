from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
import os

load_dotenv()

PERSIST_DIR = "chroma_db"

def get_vectorstore():
    """Get or create a persistent vector store"""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    # Check if vector store already exists
    if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
        print("📂 Loading existing vector store...")
        vectorstore = Chroma(
            persist_directory=PERSIST_DIR,
            embedding_function=embeddings
        )
    else:
        print("🆕 Creating new vector store...")
        from document_loader import load_documents, split_documents
        
        docs = load_documents()
        chunks = split_documents(docs)
        
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=PERSIST_DIR
        )
    
    return vectorstore

def add_to_vectorstore(vectorstore, documents):
    """Add new documents to existing vector store"""
    vectorstore.add_documents(documents)
    print(f"💾 Added {len(documents)} new documents to vector store")
    return vectorstore

if __name__ == "__main__":
    # Test it
    vs = get_vectorstore()
    print(f"Vector store has documents")