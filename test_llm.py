from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()

# Verify API key is loaded
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    print("ERROR: OPENAI_API_KEY not found in .env file")
    exit(1)

print("API key loaded successfully!")

# Initialize the LLM
llm = ChatOpenAI(
    model="gpt-3.5-turbo",  # Cheaper for testing
    temperature=0.7
)

# Test it
print("\nTesting LLM connection...")
response = llm.invoke("Say 'Hello! I'm working!' if you can read this.")

print(f"\nResponse: {response.content}")
print("\n✅ LLM connection successful!")