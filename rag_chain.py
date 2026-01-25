from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from vector_store import create_vector_store, search_vector_store
from document_loader import load_documents, split_documents
from dotenv import load_dotenv

load_dotenv()

# Initialize LLM
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

# Create prompt template
template = """You are a helpful research assistant. Answer the question based on the context provided.
If you cannot answer based on the context, say so.

Context:
{context}

Question: {question}

Answer with citations (mention which parts of the context you used):"""

prompt = ChatPromptTemplate.from_template(template)

def answer_question(vectorstore, question):
    """Answer a question using RAG"""
    
    # Step 1: Retrieve relevant chunks
    print(f"\n🔍 Searching for: '{question}'")
    relevant_chunks = search_vector_store(vectorstore, question, k=3)
    
    # Step 2: Combine chunks into context
    context = "\n\n".join([
        f"[Source {i+1}]: {chunk.page_content}" 
        for i, chunk in enumerate(relevant_chunks)
    ])
    
    # Step 3: Generate answer with LLM
    print("\n🤖 Generating answer...")
    messages = prompt.format_messages(context=context, question=question)
    response = llm.invoke(messages)
    
    return response.content, relevant_chunks

if __name__ == "__main__":
    # Load documents and create vector store
    print("Setting up knowledge base...")
    docs = load_documents()
    chunks = split_documents(docs)
    vectorstore = create_vector_store(chunks)
    
    # Test questions
    questions = [
        "What can AI do in software development?",
        "What are AI agents?",
        "What is quantum computing?"  # This should say "not in context"
    ]
    
    for q in questions:
        answer, sources = answer_question(vectorstore, q)
        
        print("\n" + "="*70)
        print(f"Q: {q}")
        print(f"\nA: {answer}")
        print("="*70)