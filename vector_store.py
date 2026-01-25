from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from document_loader import load_documents, split_documents
from dotenv import load_dotenv
import os

load_dotenv()

def create_vector_store(chunks, persist_directory="chroma_db"):
    """Create a vector store from document chunks"""
    
    # OpenAI's embedding model converts text to vectors
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    # Create ChromaDB vector store
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    
    print(f"Created vector store with {len(chunks)} chunks")
    return vectorstore

def search_vector_store(vectorstore, query, k=3):
    """Search the vector store for relevant chunks"""
    
    results = vectorstore.similarity_search(query, k=k)
    
    print(f"\nFound {len(results)} relevant chunks for: '{query}'")
    return results

if __name__ == "__main__":
    print("Loading and splitting documents...")
    docs = load_documents()
    chunks = split_documents(docs)
    
    print("\nCreating vector store...")
    vectorstore = create_vector_store(chunks)
    
    # Test search
    query = "What can AI do in software development?"
    results = search_vector_store(vectorstore, query)
    
    print("\nMost relevant chunk:")
    print("-" * 50)
    print(results[0].page_content)
    print("-" * 50)