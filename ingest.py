"""
SchoolMind AI — Standalone Ingestion & ChromaDB Indexer
Loads CSV datasets, pre-computes summaries, and stores them in a local ChromaDB vector store.
"""

import pandas as pd
import os
import shutil
from datetime import datetime
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain.docstore.document import Document

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
CHROMA_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")

# Configuration Constants
CLASSES = ["6", "7", "8", "9", "10"]
SECTIONS = ["A", "B"]
CLASS_SECTIONS = [f"{c}{s}" for c in CLASSES for s in SECTIONS]
SUBJECTS = [
    "Mathematics", "Science", "English", "Hindi", "Social Science",
    "Computer Science", "General Knowledge", "Drawing", "Sanskrit", "Physical Education"
]
TEST_TYPES = ["Class Test", "Unit Test 1", "Unit Test 2", "Mid-Term Exam", "Final Exam"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]



def load_data():
    students = pd.read_csv(os.path.join(DATA_DIR, "students.csv"), encoding="utf-8")
    attendance = pd.read_csv(os.path.join(DATA_DIR, "attendance.csv"), encoding="utf-8")
    homework = pd.read_csv(os.path.join(DATA_DIR, "homework.csv"), encoding="utf-8")
    test_scores = pd.read_csv(os.path.join(DATA_DIR, "test_scores.csv"), encoding="utf-8")
    timetable = pd.read_csv(os.path.join(DATA_DIR, "timetable.csv"), encoding="utf-8")
    return students, attendance, homework, test_scores, timetable


def build_documents(students, attendance, homework, test_scores, timetable):
    print("[*] Pre-computing records and summaries for RAG indexing...")
    docs = []

    # Map student_id to name, class, section, roll
    student_map = {}
    for _, s in students.iterrows():
        student_map[s["student_id"]] = {
            "name": s["student_name"],
            "roll": s["roll_number"],
            "class_sec": f"{s['class']}{s['section']}",
            "gender": s["gender"],
            "parent_name": s["parent_name"],
            "parent_contact": s["parent_contact"]
        }

    # 1. Student Profiles
    for _, s in students.iterrows():
        text = (
            f"Student Profile:\n"
            f"Name: {s['student_name']}\n"
            f"Roll Number: {s['roll_number']}\n"
            f"Gender: {s['gender']}\n"
            f"Class: {s['class']}\n"
            f"Section: {s['section']}\n"
            f"Date of Birth: {s['date_of_birth']}\n"
            f"Parent Name: {s['parent_name']}\n"
            f"Parent Contact Number: {s['parent_contact']}"
        )
        docs.append(Document(
            page_content=text,
            metadata={"type": "student_profile", "student_name": s["student_name"], "roll_number": s["roll_number"]}
        ))

    # 2. Student Attendance Summaries
    print("[*] Computing student attendance summaries...")
    att_grouped = attendance.groupby("student_id")
    low_attendance_students = []  # To track students below 75% for school-wide summary
    
    for sid, group in att_grouped:
        s_info = student_map[sid]
        total_days = len(group)
        counts = group["status"].value_counts()
        present = counts.get("Present", 0)
        absent = counts.get("Absent", 0)
        late = counts.get("Late", 0)
        half_day = counts.get("Half-Day", 0)
        
        # Calculate attendance percentage
        # Present and Late count as full days; Half-Day counts as 0.5
        attendance_pct = round(((present + late + 0.5 * half_day) / total_days) * 100, 2)
        
        if attendance_pct < 75.0:
            low_attendance_students.append(f"- {s_info['name']} (Class {s_info['class_sec']}, Roll: {s_info['roll']}): {attendance_pct}%")

        text = (
            f"Attendance Summary for {s_info['name']} (Roll: {s_info['roll']}, Class: {s_info['class_sec']}):\n"
            f"Total School Days: {total_days}\n"
            f"Present Days: {present}\n"
            f"Absent Days: {absent}\n"
            f"Late Days: {late}\n"
            f"Half-Day Days: {half_day}\n"
            f"Attendance Percentage: {attendance_pct}%\n"
            f"Attendance Status: {'Good (Above 75%)' if attendance_pct >= 75.0 else 'Critical (Below 75%)'}"
        )
        docs.append(Document(
            page_content=text,
            metadata={"type": "attendance_summary", "student_name": s_info["name"], "roll_number": s_info["roll"]}
        ))

    # 3. Student Academic Performance Summaries
    print("[*] Computing student test summaries...")
    test_grouped = test_scores.groupby("student_id")
    student_final_averages = {}  # student_id -> final_avg

    for sid, group in test_grouped:
        s_info = student_map[sid]
        
        # Group by test type
        test_types_data = {}
        for ttype in TEST_TYPES:
            t_sub = group[group["test_type"] == ttype]
            if not t_sub.empty:
                avg_pct = round((t_sub["obtained_marks"].sum() / t_sub["max_marks"].sum()) * 100, 2)
                marks_detail = []
                for _, r in t_sub.iterrows():
                    marks_detail.append(f"  - {r['subject']}: {r['obtained_marks']}/{r['max_marks']}")
                test_types_data[ttype] = {
                    "avg": avg_pct,
                    "details": "\n".join(marks_detail)
                }

        # Compare UT1 & UT2
        ut1_avg = test_types_data.get("Unit Test 1", {}).get("avg", 0)
        ut2_avg = test_types_data.get("Unit Test 2", {}).get("avg", 0)
        trend = "Improving" if ut2_avg >= ut1_avg else "Declining"

        final_avg = test_types_data.get("Final Exam", {}).get("avg", 0)
        student_final_averages[sid] = final_avg

        text = (
            f"Academic Performance Summary for {s_info['name']} (Roll: {s_info['roll']}, Class: {s_info['class_sec']}):\n"
        )
        for ttype, data in test_types_data.items():
            text += f"\n{ttype} Marks (Average: {data['avg']}%):\n{data['details']}\n"
            
        text += (
            f"\nTest Comparison:\n"
            f"- Unit Test 1 Average: {ut1_avg}%\n"
            f"- Unit Test 2 Average: {ut2_avg}%\n"
            f"- Progress from UT1 to UT2: {trend} (Difference: {round(ut2_avg - ut1_avg, 2)}%)\n"
            f"- Final Exam overall average score: {final_avg}%"
        )
        docs.append(Document(
            page_content=text,
            metadata={"type": "academic_summary", "student_name": s_info["name"], "roll_number": s_info["roll"]}
        ))

    # 4. Class Performance Summaries
    print("[*] Computing class-wise performance summaries...")
    for class_sec in CLASS_SECTIONS:
        cls_char = class_sec[:-1]
        sec_char = class_sec[-1]
        
        # Get students in this class
        cls_students = students[(students["class"] == int(cls_char)) & (students["section"] == sec_char)]
        cls_student_ids = cls_students["student_id"].tolist()
        
        if not cls_student_ids:
            continue
            
        # Group by test type
        for ttype in TEST_TYPES:
            cls_marks = test_scores[(test_scores["student_id"].isin(cls_student_ids)) & (test_scores["test_type"] == ttype)]
            if cls_marks.empty:
                continue
                
            # Class average
            class_avg = round((cls_marks["obtained_marks"].sum() / cls_marks["max_marks"].sum()) * 100, 2)
            
            # Subject averages
            subj_avg = []
            for subj in SUBJECTS:
                subj_marks = cls_marks[cls_marks["subject"] == subj]
                if not subj_marks.empty:
                    s_avg = round((subj_marks["obtained_marks"].sum() / subj_marks["max_marks"].sum()) * 100, 2)
                    subj_avg.append(f"  - {subj}: {s_avg}%")

            # Rank students in class
            student_pcts = []
            for sid in cls_student_ids:
                s_marks = cls_marks[cls_marks["student_id"] == sid]
                if not s_marks.empty:
                    pct = round((s_marks["obtained_marks"].sum() / s_marks["max_marks"].sum()) * 100, 2)
                    student_pcts.append((student_map[sid]["name"], pct))
                    
            student_pcts.sort(key=lambda x: x[1], reverse=True)
            
            # Top performing
            top_performers = [f"  {idx+1}. {name} ({pct}%)" for idx, (name, pct) in enumerate(student_pcts[:3])]
            
            # Weak students (below 40%)
            weak_students = [f"  - {name} ({pct}%)" for name, pct in student_pcts if pct < 40.0]
            weak_str = "\n".join(weak_students) if weak_students else "  - None"

            text = (
                f"Class {class_sec} Academic Performance Summary for {ttype}:\n"
                f"Overall Class Average: {class_avg}%\n"
                f"Top Performers:\n" + "\n".join(top_performers) + f"\n"
                f"Students Scoring Below 40% (Needing Attention):\n{weak_str}\n"
                f"Subject-wise Averages:\n" + "\n".join(subj_avg)
            )
            docs.append(Document(
                page_content=text,
                metadata={"type": "class_performance_summary", "class_section": class_sec, "test_type": ttype}
            ))

    # 5. Class Timetables
    print("[*] Computing weekly timetables...")
    for class_sec in CLASS_SECTIONS:
        cls_char = class_sec[:-1]
        sec_char = class_sec[-1]
        
        cls_tt = timetable[(timetable["class"] == int(cls_char)) & (timetable["section"] == sec_char)]
        if cls_tt.empty:
            continue
            
        text = f"Weekly Timetable for Class {class_sec}:\n"
        for day in DAYS:
            day_tt = cls_tt[cls_tt["day"] == day].sort_values("period")
            text += f"\n{day}:\n"
            if day_tt.empty:
                text += "  No classes scheduled.\n"
                continue
            for _, r in day_tt.iterrows():
                text += f"  - Period {r['period']} ({r['start_time']} - {r['end_time']}): {r['subject']} (Teacher: {r['teacher_name']})\n"
                
        docs.append(Document(
            page_content=text,
            metadata={"type": "timetable", "class_section": class_sec}
        ))

    # 6. Daily Homeworks
    print("[*] Computing daily homework schedules...")
    hw_dates = homework["date"].unique()
    for class_sec in CLASS_SECTIONS:
        cls_char = class_sec[:-1]
        sec_char = class_sec[-1]
        
        for hdate in hw_dates:
            cls_hw = homework[
                (homework["class"] == int(cls_char)) &
                (homework["section"] == sec_char) &
                (homework["date"] == hdate)
            ]
            if cls_hw.empty:
                continue
                
            text = f"Homework assigned to Class {class_sec} on {hdate}:\n"
            for _, r in cls_hw.iterrows():
                text += (
                    f"- Subject: {r['subject']}\n"
                    f"  Description: {r['homework_description']}\n"
                    f"  Submission Date: {r['submission_date']}\n"
                )
            docs.append(Document(
                page_content=text,
                metadata={"type": "homework", "class_section": class_sec, "date": hdate}
            ))

    # 7. Daily Attendance Records & Summaries
    print("[*] Computing daily attendance summaries...")
    att_dates = attendance["date"].unique()
    for class_sec in CLASS_SECTIONS:
        cls_char = class_sec[:-1]
        sec_char = class_sec[-1]
        cls_students = students[(students["class"] == int(cls_char)) & (students["section"] == sec_char)]
        cls_student_ids = cls_students["student_id"].tolist()
        
        if not cls_student_ids:
            continue
            
        for adate in att_dates:
            cls_att = attendance[(attendance["student_id"].isin(cls_student_ids)) & (attendance["date"] == adate)]
            if cls_att.empty:
                continue
                
            total_studs = len(cls_att)
            present = len(cls_att[cls_att["status"] == "Present"])
            late = len(cls_att[cls_att["status"] == "Late"])
            half_day = len(cls_att[cls_att["status"] == "Half-Day"])
            absent = len(cls_att[cls_att["status"] == "Absent"])
            
            rate = round(((present + late + 0.5 * half_day) / total_studs) * 100, 1)
            
            # Get absent list
            absent_studs = cls_att[cls_att["status"] == "Absent"]["student_id"].tolist()
            absent_names = [student_map[sid]["name"] for sid in absent_studs]
            absent_str = ", ".join(absent_names) if absent_names else "None"
            
            # Get late list
            late_studs = cls_att[cls_att["status"] == "Late"]
            late_details = [f"{student_map[r['student_id']]['name']} (In: {r['in_time']})" for _, r in late_studs.iterrows()]
            late_str = ", ".join(late_details) if late_details else "None"

            text = (
                f"Daily Attendance Summary for Class {class_sec} on {adate}:\n"
                f"Total Students: {total_studs}\n"
                f"Present Count: {present}\n"
                f"Absent Count: {absent}\n"
                f"Late Count: {late}\n"
                f"Half-Day Count: {half_day}\n"
                f"Attendance Rate: {rate}%\n"
                f"List of Absent Students: {absent_str}\n"
                f"List of Late Students: {late_str}"
            )
            docs.append(Document(
                page_content=text,
                metadata={"type": "daily_attendance_summary", "class_section": class_sec, "date": adate}
            ))

    # 8. School-wide Summaries
    print("[*] Computing school-wide summaries...")
    
    # 8a. School-wide Academic Performance Summary (Final Exam)
    student_rankings = []
    for sid, name in [(sid, info["name"]) for sid, info in student_map.items()]:
        avg = student_final_averages.get(sid, 0)
        student_rankings.append((name, student_map[sid]["class_sec"], student_map[sid]["roll"], avg))
        
    student_rankings.sort(key=lambda x: x[3], reverse=True)
    
    top_10 = [f"  {idx+1}. {name} (Class {cls_sec}, Roll: {roll}): {avg}%" for idx, (name, cls_sec, roll, avg) in enumerate(student_rankings[:10])]
    weak_overall = [f"  - {name} (Class {cls_sec}, Roll: {roll}): {avg}%" for name, cls_sec, roll, avg in student_rankings if avg < 40.0]
    weak_overall_str = "\n".join(weak_overall) if weak_overall else "  - None"

    school_perf_text = (
        f"School-wide Academic Performance Summary (Final Exam - Academic Year 2025):\n"
        f"Overall Top 10 Best Performing Students in School:\n" + "\n".join(top_10) + "\n\n"
        f"Overall Weak Students in School (Average Below 40%):\n{weak_overall_str}"
    )
    docs.append(Document(
        page_content=school_perf_text,
        metadata={"type": "school_performance_summary"}
    ))

    # 8b. School-wide Attendance Summary (Below 75% list)
    low_att_str = "\n".join(low_attendance_students) if low_attendance_students else "  - None"
    school_att_text = (
        f"School-wide Attendance Summary (Academic Year 2025):\n"
        f"Students with attendance below critical threshold (75%):\n{low_att_str}"
    )
    docs.append(Document(
        page_content=school_att_text,
        metadata={"type": "school_attendance_summary"}
    ))

    return docs


def run_ingestion():
    print("\n=== Start Ingestion & Indexing ===")
    
    # Load data
    students, attendance, homework, test_scores, timetable = load_data()
    
    # Build RAG docs
    docs = build_documents(students, attendance, homework, test_scores, timetable)
    print(f"[+] Total documents computed: {len(docs)}")
    
    # Re-create Chroma DB folder
    if os.path.exists(CHROMA_DIR):
        print("[-] Cleaning existing Chroma DB directory...")
        shutil.rmtree(CHROMA_DIR)
        
    print("[*] Initializing local SentenceTransformerEmbeddings model...")
    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    
    print("[*] Creating ChromaDB collection and writing documents (this may take a minute)...")
    
    # Batch write documents to prevent Chroma batch size limits
    batch_size = 400
    for i in range(0, len(docs), batch_size):
        batch = docs[i:i + batch_size]
        Chroma.from_documents(
            documents=batch,
            embedding=embeddings,
            persist_directory=CHROMA_DIR
        )
        print(f"[+] Indexed batch {i // batch_size + 1}/{len(docs) // batch_size + 1}...")

    print("=== Finished Indexing and Seeding ChromaDB ===\n")


if __name__ == "__main__":
    run_ingestion()
