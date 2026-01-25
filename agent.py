from typing import TypedDict, Annotated, Sequence
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from tavily import TavilyClient
from persistent_store import get_vectorstore, add_to_vectorstore
import os
import operator

# Define the agent's state
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    question: str
    has_answer: bool
    answer: str
    sources: list
    needs_saving: bool
    conversation_history: list

def check_knowledge_base(state: AgentState):
    """Node: Check if we have the answer in our knowledge base"""
    from langchain_openai import ChatOpenAI
    from langchain_core.prompts import ChatPromptTemplate
    
    print("\n📚 Checking knowledge base...")
    
    # Use persistent vector store instead of recreating
    vectorstore = get_vectorstore()
    
    # Build context-aware query
    conversation_context = ""
    if state.get("conversation_history") and len(state["conversation_history"]) > 0:
        # Get last 2 exchanges for context
        recent = state["conversation_history"][-4:]  # Last 2 Q&A pairs
        conversation_context = "\n".join([
            f"{'User' if i % 2 == 0 else 'Assistant'}: {msg}"
            for i, msg in enumerate(recent)
        ])
    
    # Search with current question (could enhance with context later)
    results = vectorstore.similarity_search(state["question"], k=3)
    
    print(f"Found {len(results)} chunks")
    
    # Use LLM to determine if results are actually relevant
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    
    context = "\n\n".join([chunk.page_content for chunk in results])
    
    relevance_prompt = ChatPromptTemplate.from_template(
        """Given this context and conversation history, can you answer the question? Respond with only 'YES' or 'NO'.

Conversation History:
{conversation_history}

Context:
{context}

Question: {question}

Can you answer this question based on the context?"""
    )
    
    messages = relevance_prompt.format_messages(
        conversation_history=conversation_context if conversation_context else "None",
        context=context,
        question=state["question"]
    )
    relevance_check = llm.invoke(messages)
    
    if "YES" in relevance_check.content.upper():
        state["has_answer"] = True
        state["sources"] = results
        print("✅ Found relevant information in knowledge base")
    else:
        state["has_answer"] = False
        print("❌ Context not relevant to question")
    
    return state

def search_web(state: AgentState):
    """Node: Search the web for information"""
    print("\n🌐 Searching the web...")
    
    tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    
    # Search the web
    response = tavily.search(query=state["question"], max_results=3)
    
    # Convert results to a format similar to our document chunks
    web_results = []
    for result in response['results']:
        class WebResult:
            def __init__(self, content, url):
                self.page_content = f"{content}\n\nSource: {url}"
        
        web_results.append(WebResult(result['content'], result['url']))
    
    state["sources"] = web_results
    state["has_answer"] = True
    state["needs_saving"] = True
    print(f"✅ Found {len(web_results)} web results")
    
    return state

def save_web_results(state: AgentState):
    """Node: Save web search results to knowledge base for future use"""
    from langchain_core.documents import Document
    
    print("\n💾 Saving web results to knowledge base...")
    
    # Convert web results to documents
    docs_to_save = []
    for source in state["sources"]:
        doc = Document(
            page_content=source.page_content,
            metadata={"source": "web_search", "question": state["question"]}
        )
        docs_to_save.append(doc)
    
    # Add to vector store
    vectorstore = get_vectorstore()
    add_to_vectorstore(vectorstore, docs_to_save)
    
    print("✅ Web results saved for future queries")
    
    return state

def should_save_results(state: AgentState):
    # Only save if we just did a web search
    if state.get("needs_saving", False):
        return "save"
    return "end"

def generate_answer(state: AgentState):
    """Node: Generate answer from retrieved sources"""
    from langchain_openai import ChatOpenAI
    from langchain_core.prompts import ChatPromptTemplate
    
    print("\n🤖 Generating answer from sources...")
    
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    
    # Build conversation context
    conversation_context = ""
    if state.get("conversation_history") and len(state["conversation_history"]) > 0:
        recent = state["conversation_history"][-4:]
        conversation_context = "\n".join([
            f"{'User' if i % 2 == 0 else 'Assistant'}: {msg}"
            for i, msg in enumerate(recent)
        ])
    
    template = """Answer the question based on the context provided and conversation history.

Conversation History:
{conversation_history}

Context:
{context}

Question: {question}

Answer with citations:"""
    
    prompt = ChatPromptTemplate.from_template(template)
    
    context = "\n\n".join([
        f"[Source {i+1}]: {chunk.page_content}" 
        for i, chunk in enumerate(state["sources"])
    ])
    
    messages = prompt.format_messages(
        conversation_history=conversation_context if conversation_context else "None",
        context=context,
        question=state["question"]
    )
    response = llm.invoke(messages)
    
    state["answer"] = response.content
    
    # Update conversation history
    if "conversation_history" not in state:
        state["conversation_history"] = []
    state["conversation_history"].append(state["question"])
    state["conversation_history"].append(response.content)
    
    return state

def should_generate_answer(state: AgentState):
    """Conditional edge: decide next step based on whether we have sources"""
    if state["has_answer"]:
        return "generate"
    else:
        return "no_answer"

def no_answer_node(state: AgentState):
    """Node: Handle when we don't have the answer"""
    state["answer"] = "I don't have enough information in my knowledge base to answer this question."
    return state

# Build the graph
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("check_kb", check_knowledge_base)
workflow.add_node("search_web", search_web)
workflow.add_node("generate", generate_answer)
workflow.add_node("save_results", save_web_results)

# Set entry point
workflow.set_entry_point("check_kb")

# Add conditional edges from check_kb
workflow.add_conditional_edges(
    "check_kb",
    should_generate_answer,
    {
        "generate": "generate",
        "no_answer": "search_web"
    }
)

# After web search, generate answer
workflow.add_edge("search_web", "generate")

workflow.add_conditional_edges(
    "generate",
    should_save_results,
    {
        "save": "save_results",
        "end": END
    }
)

workflow.add_edge("save_results", END)

# Compile the graph
agent = workflow.compile()

if __name__ == "__main__":
    print("🤖 Research Assistant with Memory")
    print("Ask questions, and I'll remember the context!")
    print("Type 'quit' to exit\n")
    
    # Initialize conversation state
    conversation_state = {
        "messages": [],
        "question": "",
        "has_answer": False,
        "answer": "",
        "sources": [],
        "needs_saving": False,
        "conversation_history": []
    }
    
    while True:
        # Get user input
        user_question = input("\n💬 You: ").strip()
        
        if user_question.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Goodbye!")
            break
        
        if not user_question:
            continue
        
        # Update state with new question
        conversation_state["question"] = user_question
        conversation_state["has_answer"] = False
        conversation_state["answer"] = ""
        conversation_state["sources"] = []
        conversation_state["needs_saving"] = False
        
        # Run the agent
        result = agent.invoke(conversation_state)
        
        # Update conversation state
        conversation_state = result
        
        # Print answer
        print(f"\n🤖 Assistant: {result['answer']}")