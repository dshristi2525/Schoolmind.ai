"""
SchoolMind AI — Standalone Chatbot Main Entry Point
Checks setup, prompts for API Key, and starts the terminal-based interactive chat loop.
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


def check_setup():
    # 1. Verify CSV datasets exist
    data_path = os.path.join(os.path.dirname(__file__), "data", "students.csv")
    if not os.path.exists(data_path):
        print("[x] Error: Datasets not found in the 'data/' directory.")
        print("    Please ensure students.csv, attendance.csv, homework.csv, test_scores.csv, and timetable.csv are present.")
        sys.exit(1)

    # 2. Check/Index ChromaDB
    chroma_path = os.path.join(os.path.dirname(__file__), "chroma_db")
    if not os.path.exists(chroma_path):
        print("[!] Vector store index not found. Triggering database ingestion...")
        import ingest
        ingest.run_ingestion()


def get_api_key() -> str:
    key = os.getenv("GEMINI_API_KEY")
    if not key or key == "your-gemini-api-key-here":
        print("\n[!] Google Gemini API Key was not found in your environment or .env file.")
        key = input("🔑 Please enter your GEMINI_API_KEY: ").strip()
        if not key:
            print("[x] Error: API key is required to run the chatbot.")
            sys.exit(1)
        os.environ["GEMINI_API_KEY"] = key
    return key


def main():
    print("=========================================================")
    print("🏫 SchoolMind AI — Standalone ERP Assistant Chatbot Booting")
    print("=========================================================")
    
    # Run setup validation
    check_setup()

    # Get API key
    api_key = get_api_key()

    # Initialize chatbot
    try:
        from chatbot import SchoolChatbot
        chatbot = SchoolChatbot(api_key=api_key)
    except Exception as e:
        print(f"\n[x] Failed to initialize chatbot: {e}")
        sys.exit(1)

    print("\n=========================================================")
    print("✅ Chatbot Engine is Ready!")
    print("=========================================================")
    print("Ask any questions about students, attendance, homework,")
    print("test marks, timetables, or academic performance.")
    print("\nType 'clear' to clear conversation memory.")
    print("Type 'exit' or 'quit' to terminate the session.")
    print("=========================================================\n")

    while True:
        try:
            user_input = input("User: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n[+] Exiting. Goodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit"):
            print("[+] Exiting. Goodbye!")
            break

        if user_input.lower() == "clear":
            chatbot.clear_memory()
            continue

        print("[*] Retrieving context and generating response...")
        response_dict = chatbot.query(user_input)

        # Print plain English response
        print(f"\nBot: {response_dict['answer']}")
        print("=" * 57 + "\n")


if __name__ == "__main__":
    main()
