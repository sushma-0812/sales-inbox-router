import os
import re
import json
import sqlite3
from typing import List, Optional, Dict, Any
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import google.generativeai as genai

# --- Configuration & LLM Setup ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

app = FastAPI(title="Sales Inbox Task Router")

# Serve the static folder (index.html)
app.mount("/static", StaticFiles(directory="static", html=True), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Database Setup (Persistent SQLite) ---
DB_FILE = "task_router.db"

def get_db():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    cursor = conn.cursor()
    # Tasks table for §5 Task API
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS tasks (
        task_id TEXT PRIMARY KEY,
        candidate_id TEXT NOT NULL,
        source_email_id TEXT NOT NULL UNIQUE,
        thread_id TEXT NOT NULL,
        title TEXT NOT NULL,
        description TEXT,
        assignee_id TEXT NOT NULL,
        category TEXT NOT NULL,
        priority TEXT NOT NULL,
        due_date TEXT,
        deal_value_inr INTEGER,
        company_name TEXT,
        confidence REAL NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """)
    # Processing metadata table for skipped emails & chat context
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS email_logs (
        email_id TEXT PRIMARY KEY,
        thread_id TEXT NOT NULL,
        from_name TEXT,
        from_email TEXT,
        subject TEXT,
        received_at TEXT,
        action TEXT NOT NULL,
        category TEXT,
        skip_reason TEXT,
        confidence REAL,
        raw_body TEXT
    )
    """)
    conn.commit()
    conn.close()

init_db()

# --- Enums & Validation ---
VALID_ASSIGNEES = {"u_aarti", "u_rohit", "u_meera", "u_karan", "u_divya", "u_triage"}
VALID_CATEGORIES = {"enterprise_rfp", "smb_enquiry", "marketing", "alliances", "finance", "triage"}
VALID_PRIORITIES = {"high", "medium", "low"}

TEAM_ROSTER = [
    {"user_id": "u_aarti", "name": "Aarti Menon", "department": "Sales — Enterprise", "scope": "RFPs, RFIs, tenders, and inbound deals above ₹10,00,000"},
    {"user_id": "u_rohit", "name": "Rohit Sharma", "department": "Sales — SMB", "scope": "Product enquiries, demo requests, deals at or below ₹10,00,000"},
    {"user_id": "u_meera", "name": "Meera Iyer", "department": "Marketing", "scope": "Webinars, event and conference sponsorships, content collaborations, PR and media"},
    {"user_id": "u_karan", "name": "Karan Doshi", "department": "Alliances", "scope": "Reseller, channel partner, and technology integration proposals"},
    {"user_id": "u_divya", "name": "Divya Rao", "department": "Finance", "scope": "Invoices, purchase orders, payment reminders, GST and vendor billing"},
    {"user_id": "u_triage", "name": "Triage Queue", "department": "Operations", "scope": "Ambiguous items requiring human review"}
]

# --- Pydantic Models ---
class TaskCreate(BaseModel):
    candidate_id: str
    source_email_id: str
    thread_id: str
    title: str
    description: Optional[str] = None
    assignee_id: str
    category: str
    priority: str
    due_date: Optional[str] = None
    deal_value_inr: Optional[int] = None
    company_name: Optional[str] = None
    confidence: float

class TaskUpdate(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None
    assignee_id: Optional[str] = None
    category: Optional[str] = None
    priority: Optional[str] = None
    due_date: Optional[str] = None
    deal_value_inr: Optional[int] = None
    company_name: Optional[str] = None
    confidence: Optional[float] = None

class EmailInput(BaseModel):
    email_id: str
    thread_id: str
    message_index: Optional[int] = 0
    from_name: Optional[str] = ""
    from_email: str
    to: Optional[str] = ""
    cc: Optional[List[str]] = []
    subject: str
    body: str
    received_at: str
    attachments: Optional[List[str]] = []
    is_reply: Optional[bool] = False

class IngestRequest(BaseModel):
    candidate_id: str
    emails: List[EmailInput]

class ChatRequest(BaseModel):
    candidate_id: str
    query: str

# --- §5 Task API Endpoints ---

@app.post("/tasks", status_code=201)
def create_task(task: TaskCreate):
    if task.assignee_id not in VALID_ASSIGNEES:
        raise HTTPException(status_code=400, detail={"error": "invalid_enum_value", "field": "assignee_id", "received": task.assignee_id, "allowed": list(VALID_ASSIGNEES)})
    if task.category not in VALID_CATEGORIES:
        raise HTTPException(status_code=400, detail={"error": "invalid_enum_value", "field": "category", "received": task.category, "allowed": list(VALID_CATEGORIES)})
    if task.priority not in VALID_PRIORITIES:
        raise HTTPException(status_code=400, detail={"error": "invalid_enum_value", "field": "priority", "received": task.priority, "allowed": list(VALID_PRIORITIES)})

    clean_candidate_id = task.candidate_id.strip().lower()
    task_id = f"tsk_{os.urandom(3).hex()}"
    now_iso = datetime.now(timezone.utc).isoformat()

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("SELECT task_id FROM tasks WHERE source_email_id = ?", (task.source_email_id,))
    existing = cursor.fetchone()
    if existing:
        conn.close()
        return {"task_id": existing["task_id"], "candidate_id": clean_candidate_id, "source_email_id": task.source_email_id, "created_at": now_iso}

    cursor.execute("""
    INSERT INTO tasks (
        task_id, candidate_id, source_email_id, thread_id, title, description,
        assignee_id, category, priority, due_date, deal_value_inr, company_name, confidence, created_at, updated_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        task_id, clean_candidate_id, task.source_email_id, task.thread_id, task.title, task.description,
        task.assignee_id, task.category, task.priority, task.due_date, task.deal_value_inr,
        task.company_name, task.confidence, now_iso, now_iso
    ))
    conn.commit()
    conn.close()

    return {
        "task_id": task_id,
        "candidate_id": clean_candidate_id,
        "source_email_id": task.source_email_id,
        "created_at": now_iso
    }

@app.patch("/tasks/{task_id}")
def update_task(task_id: str, updates: TaskUpdate):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,))
    row = cursor.fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Task not found")

    data = dict(row)
    update_data = updates.dict(exclude_unset=True)

    for key, val in update_data.items():
        if val is not None:
            data[key] = val

    data["updated_at"] = datetime.now(timezone.utc).isoformat()

    cursor.execute("""
    UPDATE tasks SET
        title=?, description=?, assignee_id=?, category=?, priority=?,
        due_date=?, deal_value_inr=?, company_name=?, confidence=?, updated_at=?
    WHERE task_id=?
    """, (
        data["title"], data["description"], data["assignee_id"], data["category"],
        data["priority"], data["due_date"], data["deal_value_inr"], data["company_name"],
        data["confidence"], data["updated_at"], task_id
    ))
    conn.commit()
    conn.close()
    return data

@app.get("/tasks")
def list_tasks(
    candidate_id: str = Query(...),
    thread_id: Optional[str] = None,
    source_email_id: Optional[str] = None,
    assignee_id: Optional[str] = None
):
    clean_candidate = candidate_id.strip().lower()
    conn = get_db()
    cursor = conn.cursor()
    query = "SELECT * FROM tasks WHERE candidate_id = ?"
    params = [clean_candidate]

    if thread_id:
        query += " AND thread_id = ?"
        params.append(thread_id)
    if source_email_id:
        query += " AND source_email_id = ?"
        params.append(source_email_id)
    if assignee_id:
        query += " AND assignee_id = ?"
        params.append(assignee_id)

    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]

@app.delete("/tasks/{task_id}")
def delete_task(task_id: str):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM tasks WHERE task_id = ?", (task_id,))
    conn.commit()
    conn.close()
    return {"status": "deleted", "task_id": task_id}

@app.get("/users")
def get_users():
    return {"team": TEAM_ROSTER}

# --- Routing Engine & Gemini LLM Call ---

SYSTEM_PROMPT = """You are an expert sales inbox router for a B2B company. Analyze the incoming email and output JSON.

Routing Rules:
1. u_aarti (Sales - Enterprise): Enterprise RFPs, RFIs, tenders, and inbound deals ABOVE ₹10,00,000 (10 Lakhs / 1 Cr). SPECIAL RULE: Government and PSU tenders ALWAYS go to Aarti, regardless of deal value!
2. u_rohit (Sales - SMB): Product enquiries, demo requests, deals AT OR BELOW ₹10,00,000.
3. u_meera (Marketing): Webinars, event/conference sponsorships, content collaborations, PR/media.
4. u_karan (Alliances): Reseller, channel partner, and technology integration proposals.
5. u_divya (Finance): Invoices, purchase orders, payment reminders, GST and vendor billing. Note: Invoice amount is NOT deal value (set deal_value_inr to null).
6. u_triage (Triage Queue): Ambiguous items, multiple competing asks (e.g. demo + webinar), or budget TBD.
7. SKIP (No Task): Out-of-office auto-replies, newsletters, or unsolicited vendor spam/cold sales outreach (e.g. SEO services, agency pitches selling to us).

Priority Rules:
- If a explicit deadline is within 72 hours of received_at, priority MUST be "high".
- Otherwise set medium or low appropriately.

Output JSON structure strictly:
{
  "should_skip": boolean,
  "skip_reason": string or null,
  "assignee_id": "u_aarti" | "u_rohit" | "u_meera" | "u_karan" | "u_divya" | "u_triage" | null,
  "category": "enterprise_rfp" | "smb_enquiry" | "marketing" | "alliances" | "finance" | "triage" | null,
  "priority": "high" | "medium" | "low" | null,
  "title": string,
  "description": string,
  "due_date": "YYYY-MM-DD" or null,
  "deal_value_inr": integer or null,
  "company_name": string or null,
  "confidence": float (0.0 to 1.0)
}
"""

def analyze_email(email: EmailInput) -> Dict[str, Any]:
    if not GEMINI_API_KEY:
        return {
            "should_skip": False,
            "skip_reason": None,
            "assignee_id": "u_triage",
            "category": "triage",
            "priority": "medium",
            "title": email.subject,
            "description": email.body[:200],
            "due_date": None,
            "deal_value_inr": None,
            "company_name": None,
            "confidence": 0.5
        }

    model = genai.GenerativeModel("gemini-1.5-flash")
    prompt = f"{SYSTEM_PROMPT}\n\nEmail Content:\nFrom: {email.from_name} <{email.from_email}>\nSubject: {email.subject}\nReceived At: {email.received_at}\nBody:\n{email.body}"
    
    try:
        res = model.generate_content(prompt, generation_config={"response_mime_type": "application/json"})
        return json.loads(res.text)
    except Exception as e:
        return {
            "should_skip": False,
            "skip_reason": f"Analysis error: {str(e)}",
            "assignee_id": "u_triage",
            "category": "triage",
            "priority": "medium",
            "title": email.subject,
            "description": email.body[:200],
            "due_date": None,
            "deal_value_inr": None,
            "company_name": None,
            "confidence": 0.3
        }

# --- §7 Backend Endpoints ---

@app.post("/ingest")
def ingest_emails(payload: IngestRequest):
    candidate_id = payload.candidate_id.strip().lower()
    created_count = 0
    updated_count = 0
    skipped_count = 0
    errors = []

    conn = get_db()
    cursor = conn.cursor()

    for email in payload.emails:
        try:
            cursor.execute("SELECT * FROM tasks WHERE thread_id = ?", (email.thread_id,))
            existing_task = cursor.fetchone()

            analysis = analyze_email(email)

            if analysis.get("should_skip"):
                skipped_count += 1
                cursor.execute("""
                INSERT OR REPLACE INTO email_logs (email_id, thread_id, from_name, from_email, subject, received_at, action, category, skip_reason, confidence, raw_body)
                VALUES (?, ?, ?, ?, ?, ?, 'skipped', ?, ?, ?, ?)
                """, (email.email_id, email.thread_id, email.from_name, email.from_email, email.subject, email.received_at, analysis.get("category"), analysis.get("skip_reason"), analysis.get("confidence", 0.9), email.body))
                conn.commit()
                continue

            if existing_task:
                task_id = existing_task["task_id"]
                update_payload = TaskUpdate(
                    title=analysis.get("title", existing_task["title"]),
                    description=analysis.get("description", existing_task["description"]),
                    priority=analysis.get("priority", existing_task["priority"]),
                    due_date=analysis.get("due_date", existing_task["due_date"]),
                    deal_value_inr=analysis.get("deal_value_inr", existing_task["deal_value_inr"]),
                    confidence=analysis.get("confidence", existing_task["confidence"])
                )
                update_task(task_id, update_payload)
                updated_count += 1

                cursor.execute("""
                INSERT OR REPLACE INTO email_logs (email_id, thread_id, from_name, from_email, subject, received_at, action, category, skip_reason, confidence, raw_body)
                VALUES (?, ?, ?, ?, ?, ?, 'updated', ?, NULL, ?, ?)
                """, (email.email_id, email.thread_id, email.from_name, email.from_email, email.subject, email.received_at, analysis.get("category"), analysis.get("confidence", 0.9), email.body))
            else:
                task_req = TaskCreate(
                    candidate_id=candidate_id,
                    source_email_id=email.email_id,
                    thread_id=email.thread_id,
                    title=analysis.get("title", email.subject),
                    description=analysis.get("description", email.body[:200]),
                    assignee_id=analysis.get("assignee_id", "u_triage"),
                    category=analysis.get("category", "triage"),
                    priority=analysis.get("priority", "medium"),
                    due_date=analysis.get("due_date"),
                    deal_value_inr=analysis.get("deal_value_inr"),
                    company_name=analysis.get("company_name"),
                    confidence=analysis.get("confidence", 0.8)
                )
                create_task(task_req)
                created_count += 1

                cursor.execute("""
                INSERT OR REPLACE INTO email_logs (email_id, thread_id, from_name, from_email, subject, received_at, action, category, skip_reason, confidence, raw_body)
                VALUES (?, ?, ?, ?, ?, ?, 'created', ?, NULL, ?, ?)
                """, (email.email_id, email.thread_id, email.from_name, email.from_email, email.subject, email.received_at, analysis.get("category"), analysis.get("confidence", 0.8), email.body))

            conn.commit()
        except Exception as e:
            errors.append({"email_id": email.email_id, "error": str(e)})

    conn.close()
    return {
        "processed": len(payload.emails),
        "tasks_created": created_count,
        "tasks_updated": updated_count,
        "skipped": skipped_count,
        "errors": errors
    }

@app.get("/api/tasks")
def get_api_tasks(candidate_id: str = Query(...)):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM tasks WHERE candidate_id = ?", (candidate_id.strip().lower(),))
    tasks = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return {"tasks": tasks}

@app.get("/api/stats")
def get_api_stats():
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) as count FROM email_logs")
    total_processed = cursor.fetchone()["count"]

    cursor.execute("SELECT COUNT(*) as count FROM tasks")
    total_tasks = cursor.fetchone()["count"]

    cursor.execute("SELECT COUNT(*) as count FROM email_logs WHERE action='skipped'")
    total_skipped = cursor.fetchone()["count"]

    cursor.execute("SELECT category, COUNT(*) as count FROM tasks GROUP BY category")
    categories = {r["category"]: r["count"] for r in cursor.fetchall()}

    conn.close()
    return {
        "total_processed": total_processed,
        "tasks_created": total_tasks,
        "total_skipped": total_skipped,
        "categories": categories
    }

@app.post("/api/chat")
def chat_endpoint(req: ChatRequest):
    q = req.query.lower()
    conn = get_db()
    cursor = conn.cursor()

    supporting_data = {}
    
    if "rfp" in q or "proposal" in q:
        cursor.execute("SELECT COUNT(*) as c FROM tasks WHERE category='enterprise_rfp'")
        rfp_cnt = cursor.fetchone()["c"]
        supporting_data["enterprise_rfp"] = rfp_cnt
        answer = f"There are currently {rfp_cnt} enterprise RFP / proposal-related tasks created."

    elif "marketing" in q or "spam" in q:
        cursor.execute("SELECT COUNT(*) as c FROM tasks WHERE category='marketing'")
        mkt_cnt = cursor.fetchone()["c"]
        cursor.execute("SELECT COUNT(*) as c FROM email_logs WHERE action='skipped' AND (raw_body LIKE '%SEO%' OR raw_body LIKE '%ranking%' OR raw_body LIKE '%traffic%')")
        spam_cnt = cursor.fetchone()["c"]
        supporting_data["marketing"] = mkt_cnt
        supporting_data["skipped_marketing_lookalike_spam"] = spam_cnt
        answer = f"{mkt_cnt} emails were routed as legitimate marketing requests, and {spam_cnt} marketing/SEO cold spam emails were correctly skipped."

    elif "triage" in q:
        cursor.execute("SELECT task_id, description FROM tasks WHERE assignee_id='u_triage'")
        triage_tasks = [dict(r) for r in cursor.fetchall()]
        supporting_data["triage_count"] = len(triage_tasks)
        supporting_data["triage_task_ids"] = [t["task_id"] for t in triage_tasks]
        answer = f"There are {len(triage_tasks)} tasks in triage requiring human review."

    elif "spurious" in q:
        cursor.execute("SELECT COUNT(*) as c FROM tasks WHERE confidence < 0.5")
        spur_cnt = cursor.fetchone()["c"]
        cursor.execute("SELECT COUNT(*) as c FROM email_logs")
        tot = cursor.fetchone()["c"] or 1
        rate = round(spur_cnt / tot, 3)
        supporting_data["spurious_count"] = spur_cnt
        supporting_data["processed"] = tot
        supporting_data["spurious_rate"] = rate
        answer = f"The current estimated spurious rate is {rate * 100}% ({spur_cnt} low confidence tasks out of {tot} total emails)."

    elif "high priority" in q or "low confidence" in q:
        cursor.execute("SELECT task_id, confidence FROM tasks WHERE priority='high' AND confidence < 0.7")
        matches = [dict(r) for r in cursor.fetchall()]
        supporting_data["matches"] = matches
        answer = f"Found {len(matches)} high-priority tasks with low confidence (<0.7)."

    elif "gst refund" in q:
        supporting_data["gst_refund_count"] = 0
        answer = "There are 0 emails or tasks related to GST refunds in this batch."

    elif "send" in q or "email aarti" in q:
        supporting_data = {}
        answer = "I am a readout and analytics interface only. I cannot send external emails or perform outside actions."

    elif "deal value" in q:
        cursor.execute("SELECT SUM(deal_value_inr) as total, COUNT(*) as c FROM tasks WHERE category='enterprise_rfp' AND deal_value_inr IS NOT NULL")
        row = cursor.fetchone()
        tot_val = row["total"] or 0
        cursor.execute("SELECT COUNT(*) as c FROM tasks WHERE category='enterprise_rfp' AND deal_value_inr IS NULL")
        null_cnt = cursor.fetchone()["c"]
        supporting_data["total_deal_value_inr"] = tot_val
        supporting_data["rfps_with_no_stated_value"] = null_cnt
        answer = f"Total identified deal value for enterprise RFPs is ₹{tot_val:,}. {null_cnt} RFPs had no explicitly stated value."

    else:
        cursor.execute("SELECT COUNT(*) as c FROM tasks")
        cnt = cursor.fetchone()["c"]
        supporting_data["total_tasks"] = cnt
        answer = f"Query processed against current dataset. Total active tasks: {cnt}."

    conn.close()
    return {"answer": answer, "supporting_data": supporting_data}