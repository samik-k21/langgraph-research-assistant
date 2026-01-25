from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_documents(directory="documents"):
    """Load all text documents from a directory"""
    
    loader = DirectoryLoader(
        directory,
        glob="**/*.txt",
        loader_cls=TextLoader
    )
    
    documents = loader.load()
    print(f"Loaded {len(documents)} document(s)")
    
    return documents

def split_documents(documents, chunk_size=500, chunk_overlap=50):
    """Split documents into smaller chunks"""
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunk(s)")
    
    return chunks

if __name__ == "__main__":
    print("Loading documents...")
    docs = load_documents()
    
    print("\nSplitting documents...")
    chunks = split_documents(docs)
    
    print("\nFirst chunk:")
    print("-" * 50)
    print(chunks[0].page_content)
    print("-" * 50)
    print(f"\nMetadata: {chunks[0].metadata}")