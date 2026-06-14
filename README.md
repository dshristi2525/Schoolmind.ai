# 🏫 SchoolMind AI — Standalone ERP Assistant Chatbot

An enterprise-grade standalone AI chatbot engine that acts as a school ERP assistant. It answers natural language questions about students, attendance, homework, timetables, test scores, and academic performance using RAG (Retrieval-Augmented Generation) with ChromaDB and Gemini 2.5 Pro.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   Terminal-Based CLI (main.py)              │
│                 Continuous Interactive User Loop            │
└──────────────────────────────┬──────────────────────────────┘
                               │ User Query
┌──────────────────────────────▼──────────────────────────────┐
│                    Chatbot Engine (chatbot.py)               │
│  - Rephrases queries based on conversational history        │
│  - Fetches context from local ChromaDB vector database      │
│  - Prompts Gemini 2.5 Pro to return structured JSON         │
└──────────────┬──────────────────────────────▲───────────────┘
               │ Query                        │ Context Docs
┌──────────────▼──────────────┐      ┌────────┴──────────────┐
│       ChromaDB Index        │      │    Gemini 2.5 Pro     │
│   (Vector Store - chroma_db)│      │    (LLM via API)      │
└─────────────────────────────┘      └───────────────────────┘
```

---

## ⚡ Quick Start

### 1. Prerequisites
- Python 3.10+
- A Google Gemini API Key

### 2. Setup Env & Run
1. Open a terminal in the root of the project.
2. Run the chatbot:
   ```bash
   powershell -Command "$env:PYTHONPATH='backend'; venv\Scripts\python main.py"
   ```
   *(Or activate the virtual environment and run `python main.py` directly).*
3. **API Key**: If the script does not find `GEMINI_API_KEY` in your environment or `.env` file, it will prompt you to enter it in the terminal.

---

## 📂 Project Structure

- **`main.py`**: Chatbot boot manager and CLI chat loop. Automatically triggers data generation and ChromaDB indexing if they are missing.
- **`chatbot.py`**: Handles memory rephrasing, vector retrieval, and structured JSON output using Gemini.
- **`data_generator.py`**: Automatically generates realistic synthetic CSV datasets for 50 students.
- **`ingest.py`**: Computes profiles and summaries from CSVs and indexes them into local ChromaDB.
- **`requirements.txt`**: Dependency versions for local execution.
- **`data/`**: Directory containing generated student, attendance, homework, test score, and timetable CSV files.
- **`chroma_db/`**: Directory containing the persistent ChromaDB collection files.

---

## 📊 CSV Datasets Information

- **Students (`students.csv`)**: 50 students across classes 6A to 10B.
- **Attendance (`attendance.csv`)**: 15,650 logs spanning 1 January 2025 to 31 December 2025.
- **Homework (`homework.csv`)**: Daily homework records across 10 subjects.
- **Test Scores (`test_scores.csv`)**: Marks for all students and subjects across Class Tests, Unit Tests, Mid-Terms, and Final Exams.
- **Timetable (`timetable.csv`)**: Complete weekly timetable slots.

---

## 💬 Sample Queries to Try

### Student Demographics
- *"Show details of student Rahul Sharma"*
- *"Who is Priya Gupta?"*
- *"Show contact details for S005's parent"*

### Attendance
- *"What is Rahul Sharma's attendance percentage?"*
- *"Show me students with attendance below 75%"*
- *"Was Rahul present on 2025-06-04?"*
- *"List all students absent in Class 8A on 2025-06-04"*

### Homework
- *"What homework does Class 8A have on 2025-06-04?"*
- *"Show Mathematics homework assigned on 2025-07-12"*
- *"What homework is due tomorrow?"*

### Timetable
- *"Show weekly timetable for Class 8A"*
- *"Who teaches Mathematics in Class 9B?"*
- *"What periods does Class 10A have on Monday?"*

### Academic Performance & Analytics
- *"Show test marks of Rahul Sharma"*
- *"Compare Unit Test 1 and Unit Test 2 scores for Rahul Sharma"*
- *"Who are the top 10 performing students in Final Exam?"*
- *"Which students in Class 8A scored below 40% in Final Exam?"*
- *"Show average Final Exam score for Class 8A"*

---

## 📦 Output Format

All chatbot responses are returned as structured JSON matching this schema:

```json
{
  "query": "What is Rahul Sharma's attendance percentage?",
  "student_name": "Rahul Sharma",
  "answer": "Rahul Sharma has an overall attendance percentage of 93.18% for the academic year 2025, with 205 days present, 10 days absent, 4 days late, and 1 half-day."
}
```
If the requested information is not available in the database, the chatbot will safely answer:
```json
{
  "query": "Is Rahul present on 2024-01-01?",
  "student_name": "Rahul Sharma",
  "answer": "The requested information is not available in the database."
}
```
