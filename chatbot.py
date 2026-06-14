"""
SchoolMind AI — Standalone Chatbot Engine
Manages conversational memory, rephrases follow-up queries, retrieves database context from ChromaDB,
and generates structured JSON responses using Gemini 2.5 Pro.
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
import json
import re
from pydantic import BaseModel, Field
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate

CHROMA_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")


class StructuredChatResponse(BaseModel):
    query: str = Field(description="The user's original query")
    student_name: str = Field(description="The full name of the student queried, or 'N/A' if no specific student is mentioned")
    answer: str = Field(description="The direct answer based only on retrieved context. Use 'The requested information is not available in the database.' if context is insufficient.")


REPHRASE_PROMPT_TEMPLATE = """You are an AI assistant helping query a school database. Given the conversation history and the user's question, rephrase the question to be a clean, direct, and concise standalone query (in English) focused strictly on the core entities (student name, class section, date) and the specific question asked.

CRITICAL INSTRUCTIONS:
1. Resolve all relative time terms (e.g., "today", "yesterday", "tomorrow", "this week", "last week") to absolute dates or date ranges.
2. The reference current date (today) is Wednesday, June 4, 2025 (2025-06-04).
   - "today" -> 2025-06-04
   - "yesterday" -> 2025-06-03
   - "tomorrow" -> 2025-06-05
   - "this week" -> the week containing 2025-06-04 (June 1, 2025 to June 7, 2025)
   - "yesterday's attendance" -> attendance on 2025-06-03
3. Resolve all pronouns (he, she, they, him, her, their, its) to the specific student name or class name mentioned in the chat history.
4. DO NOT add generic search terms, expansions, or synonyms like "student profile", "staff details", "academic records", "enrollment status", "role in school", etc. Keep the query direct (e.g., "Who is Rahul Joshi?" or "Rahul Joshi attendance on 2025-06-03" or "Class 6A homework on 2025-06-04").
5. Output only the final standalone question/query without any introduction or formatting.

Chat History:
{chat_history}

User Question: {question}

Standalone Search Query:"""


ANSWER_PROMPT_TEMPLATE = """You are an intelligent School ERP AI Assistant Chatbot. Your goal is to answer natural language questions about students, attendance, homework, timetables, test scores, and academic performance using ONLY the retrieved context below.

IMPORTANT RULES:
1. Answer ONLY using the retrieved database context below.
2. Do NOT hallucinate, assume, or extrapolate any information not explicitly found in the context.
3. If the retrieved context does not contain enough information to answer the question, your answer MUST be EXACTLY: "The requested information is not available in the database."
4. Current school date context: The current school date for queries is June 4, 2025 (2025-06-04). If the user asks about "today", "yesterday", or "tomorrow", evaluate relative to 2025-06-04.
5. Keep answers clear, accurate, and structured.

Retrieved Database Context:
{context}

User Question: {question}

Provide a helpful, accurate, natural language answer based on the rules above."""


class SchoolChatbot:
    def __init__(self, api_key: str):
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required to initialize the chatbot.")
        
        # 1. Initialize local embeddings and ChromaDB vector store
        print("[*] Loading local sentence-transformer embeddings...")
        self.embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
        
        print("[*] Connecting to local ChromaDB vector store...")
        if not os.path.exists(CHROMA_DIR):
            raise FileNotFoundError("ChromaDB directory not found. Please run ingest.py first.")
            
        from chromadb.config import Settings
        self.vectorstore = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=self.embeddings,
            client_settings=Settings(
                is_persistent=True,
                persist_directory=CHROMA_DIR,
                anonymized_telemetry=False
            )
        )
        
        # 2. Initialize Gemini model via LangChain (defaulting to .env config)
        model_name = os.getenv("LLM_MODEL", "gemini-1.5-flash")
        print(f"[*] Connecting to Gemini API (model: {model_name})...")
        self.llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=0.1,
            model_kwargs={"response_mime_type": "application/json"}
        )
        
        # 3. Conversational Memory State
        self.history = []  # List of tuples: (user_query, bot_response)

        # 4. Load student names and class sections for heuristic re-ranking
        self.student_names = []
        self.student_to_class = {}
        students_csv = os.path.join(os.path.dirname(__file__), "data", "students.csv")
        if os.path.exists(students_csv):
            try:
                import pandas as pd
                df_stud = pd.read_csv(students_csv)
                self.student_names = df_stud["student_name"].tolist()
                for _, r in df_stud.iterrows():
                    self.student_to_class[r["student_name"].lower()] = f"{r['class']}{r['section']}"
            except Exception as e:
                print(f"[!] Warning: Failed to load students list for re-ranking: {e}")
        self.class_sections = [f"{c}{s}" for c in ["6", "7", "8", "9", "10"] for s in ["A", "B"]]

    def _get_chat_history_str(self) -> str:
        history_lines = []
        for u, b in self.history[-5:]:  # Keep last 5 turns
            history_lines.append(f"User: {u}")
            history_lines.append(f"Assistant: {b}")
        return "\n".join(history_lines)

    def rephrase_query(self, question: str) -> str:
        """Use Gemini to rephrase queries and resolve relative dates based on reference date 2025-06-04."""
        history_str = self._get_chat_history_str() if self.history else "No history."
        prompt = REPHRASE_PROMPT_TEMPLATE.format(
            chat_history=history_str,
            question=question
        )
        
        try:
            response = self.llm.invoke(prompt)
            rephrased = response.content.strip()
            if rephrased.startswith("```"):
                rephrased = rephrased.replace("```", "").strip()
            return rephrased
        except Exception as e:
            print(f"[!] Rephrasing error: {e}")
            return question

    def query(self, question: str) -> dict:
        """Main RAG query processor: rephrase, retrieve, generate response."""
        # Step 1: Rephrase the question using memory if history exists, and resolve relative dates
        search_query = self.rephrase_query(question)
        print(f"[*] Rephrased standalone query: '{search_query}'")
        
        # Step 2: Retrieve records from ChromaDB using targeted metadata filters
        retrieved_docs = []
        try:
            # Detect entities in query
            mentioned_student = None
            for name in self.student_names:
                first_name = name.split()[0]
                if name.lower() in search_query.lower() or name.lower() in question.lower():
                    mentioned_student = name
                    break
                elif f" {first_name.lower()} " in f" {search_query.lower()} " or f" {first_name.lower()} " in f" {question.lower()} ":
                    mentioned_student = name
                    break
                    
            mentioned_class = None
            for cs in self.class_sections:
                if cs.lower() in search_query.lower() or cs.lower() in question.lower():
                    mentioned_class = cs
                    break
            # If a student is mentioned, we can also map to their class section
            if mentioned_student and not mentioned_class:
                mentioned_class = self.student_to_class.get(mentioned_student.lower())
                
            dates = re.findall(r"\d{4}-\d{2}-\d{2}", search_query) + re.findall(r"\d{4}-\d{2}-\d{2}", question)
            mentioned_date = dates[0] if dates else None
            
            # Construct ChromaDB filter and query
            chroma_filter = None
            query_k = 10
            
            if mentioned_date:
                # Filter by date to get all daily logs for that date
                chroma_filter = {"date": mentioned_date}
                query_k = 25
            elif mentioned_student:
                # Filter by student name to get profile/summaries
                chroma_filter = {"student_name": mentioned_student}
                query_k = 8
            elif mentioned_class:
                # Filter by class section
                chroma_filter = {"class_section": mentioned_class}
                query_k = 15
                
            # Perform similarity search with score
            if chroma_filter:
                docs_with_scores = self.vectorstore.similarity_search_with_score(
                    search_query, k=query_k, filter=chroma_filter
                )
            else:
                docs_with_scores = self.vectorstore.similarity_search_with_score(
                    search_query, k=query_k
                )
                
            # Python re-ranking to prioritize exact class/student matches
            scored_docs = []
            for doc, score in docs_with_scores:
                doc_text = doc.page_content.lower()
                doc_score = 1.0 / (1.0 + score)
                
                if mentioned_student and mentioned_student.lower() in doc_text:
                    doc_score += 15.0
                if mentioned_class:
                    doc_class_sec = doc.metadata.get("class_section", "")
                    if doc_class_sec and doc_class_sec.lower() == mentioned_class.lower():
                        doc_score += 8.0
                    elif f"class {mentioned_class.lower()}" in doc_text or f"class: {mentioned_class.lower()}" in doc_text:
                        doc_score += 8.0
                if mentioned_date:
                    doc_date = doc.metadata.get("date", "")
                    if doc_date and doc_date == mentioned_date:
                        doc_score += 10.0
                        
                scored_docs.append((doc, doc_score))
                
            # Sort by boosted score descending
            scored_docs.sort(key=lambda x: x[1], reverse=True)
            
            # Select top 8 documents
            retrieved_docs = [x[0] for x in scored_docs[:8]]
            context = "\n--531--\n".join([doc.page_content for doc in retrieved_docs])
        except Exception as e:
            print(f"[!] Retrieval error: {e}")
            context = "No database records retrieved."

        # Step 3: Format answer prompt and generate response
        prompt = ANSWER_PROMPT_TEMPLATE.format(
            context=context,
            question=question
        )
        # Instruct the model about the expected JSON format
        prompt += (
            "\n\nYou must return a JSON object. Ensure the JSON strictly matches this schema:\n"
            "{\n"
            "  \"query\": \"original user query\",\n"
            "  \"student_name\": \"name of student or N/A\",\n"
            "  \"answer\": \"your detailed answer\"\n"
            "}"
        )
        
        try:
            # Invoke model in native JSON mode
            response = self.llm.invoke(prompt)
            content = response.content.strip()
            # Clean markdown blocks if LLM outputs ```json ... ```
            if content.startswith("```"):
                content = content.replace("```json", "").replace("```", "").strip()
            result = json.loads(content)
            
            # Ensure required keys exist
            if "query" not in result:
                result["query"] = question
            if "student_name" not in result:
                result["student_name"] = "N/A"
            if "answer" not in result:
                result["answer"] = "The requested information is not available in the database."
        except Exception as e:
            print(f"[!] JSON output parsing error: {e}")
            result = {
                "query": question,
                "student_name": "N/A",
                "answer": "The requested information is not available in the database."
            }

        # Step 4: Save turn to memory
        self.history.append((question, result["answer"]))
        
        return result

    def clear_memory(self):
        self.history = []
        print("[+] Conversational memory cleared.")
