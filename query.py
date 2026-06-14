"""
SchoolMind AI — Single-Query Runner
Run a single query from the command line and get the structured JSON output.
Usage:
  venv\\Scripts\\python.exe query.py "Your query here"
"""

import os
os.environ["PYTHONWARNINGS"] = "ignore"
os.environ["ANONYMIZED_TELEMETRY"] = "False"
import warnings
warnings.showwarning = lambda *args, **kwargs: None
import logging
logging.getLogger("chromadb").setLevel(logging.CRITICAL)
logging.getLogger("posthog").setLevel(logging.CRITICAL)
logging.getLogger("langchain").setLevel(logging.CRITICAL)
logging.getLogger("langchain_core").setLevel(logging.CRITICAL)
import sys
import json
from dotenv import load_dotenv

# Load env variables from root .env if present, overriding any shell defaults
load_dotenv(override=True)

def main():
    if len(sys.argv) < 2:
        print("Usage: venv\\Scripts\\python.exe query.py \"<your question here>\"")
        sys.exit(1)
        
    query_text = sys.argv[1].strip()
    if not query_text:
        print("[x] Error: Query cannot be empty.")
        sys.exit(1)

    # 1. Fetch API Key
    key = os.getenv("GEMINI_API_KEY")
    if not key or key == "your-gemini-api-key-here":
        print("[x] Error: GEMINI_API_KEY not found in .env or environment variables.")
        sys.exit(1)

    # 2. Initialize chatbot
    try:
        from chatbot import SchoolChatbot
        chatbot = SchoolChatbot(api_key=key)
    except Exception as e:
        print(f"[x] Failed to initialize chatbot: {e}")
        sys.exit(1)

    # 3. Query chatbot
    try:
        response_dict = chatbot.query(query_text)
        print(f"\nBot: {response_dict['answer']}")
    except Exception as e:
        print(f"[x] Error executing query: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
