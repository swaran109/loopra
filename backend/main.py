import os
from dotenv import load_dotenv
load_dotenv()
import json
import sqlite3
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:
    from google import genai
except ImportError:
    genai = None

from ml_engine import (
    auto_detect_gaps,
    get_embedding,
    build_ml_matches,
    find_three_way_loops,
)

# ---------- App Setup ----------
app = FastAPI(title="Loopra API", version="2.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DB_PATH = os.path.join(os.path.dirname(__file__), "loopra.db")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
genai_client = genai.Client(api_key=GEMINI_API_KEY) if (genai and GEMINI_API_KEY) else None


# ---------- Database Init ----------
def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS profiles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            industry TEXT NOT NULL,
            city TEXT NOT NULL,
            offer TEXT NOT NULL,
            need TEXT NOT NULL,
            gap_source TEXT DEFAULT 'ai-auto',
            phone TEXT DEFAULT '',
            pin TEXT DEFAULT '',
            offer_embedding TEXT,
            need_embedding TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS match_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            seeker TEXT NOT NULL,
            provider TEXT NOT NULL,
            score INTEGER,
            action TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS match_interests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            seeker TEXT NOT NULL,
            provider TEXT NOT NULL,
            status TEXT NOT NULL,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(seeker, provider)
        )
    """)

    # Safe migrations for existing loopra.db
    cur.execute("PRAGMA table_info(profiles)")
    cols = {row["name"] for row in cur.fetchall()}
    if "offer_embedding" not in cols:
        cur.execute("ALTER TABLE profiles ADD COLUMN offer_embedding TEXT")
    if "need_embedding" not in cols:
        cur.execute("ALTER TABLE profiles ADD COLUMN need_embedding TEXT")
    if "gap_source" not in cols:
        cur.execute("ALTER TABLE profiles ADD COLUMN gap_source TEXT DEFAULT 'ai-auto'")
    if "pin" not in cols:
        cur.execute("ALTER TABLE profiles ADD COLUMN pin TEXT DEFAULT ''")

    conn.commit()
    conn.close()


init_db()


# ---------- Schemas ----------
class ProfileIn(BaseModel):
    name: str
    industry: str
    city: str
    offer: str
    need: Optional[str] = ""
    phone: Optional[str] = ""
    pin: Optional[str] = ""


class EventIn(BaseModel):
    seeker: str
    provider: str
    score: Optional[int] = 0
    action: str


class InterestIn(BaseModel):
    seeker: str
    provider: str
    status: str  # 'interested' or 'skipped'


# ---------- Helpers ----------
def row_to_profile(row, include_embeddings: bool = False):
    data = {
        "name": row["name"],
        "industry": row["industry"],
        "city": row["city"],
        "offer": row["offer"],
        "need": row["need"],
        "gap_source": row["gap_source"] or "ai-auto",
        "has_phone": bool((row["phone"] or "").strip()),
        "has_pin": bool((row["pin"] or "").strip()),
    }
    if include_embeddings:
        data["phone"] = row["phone"] or ""
        data["offer_embedding"] = json.loads(row["offer_embedding"]) if row["offer_embedding"] else None
        data["need_embedding"] = json.loads(row["need_embedding"]) if row["need_embedding"] else None
    return data


def load_all_profiles(include_embeddings: bool = False):
    conn = get_conn()
    rows = conn.execute("SELECT * FROM profiles ORDER BY id DESC").fetchall()
    conn.close()
    return [row_to_profile(r, include_embeddings=include_embeddings) for r in rows]


def load_interests_map():
    conn = get_conn()
    rows = conn.execute("SELECT seeker, provider, status FROM match_interests").fetchall()
    conn.close()
    return {(r["seeker"], r["provider"]): r["status"] for r in rows}


def decorate_matches_with_optin(matches):
    interests = load_interests_map()
    decorated = []
    for m in matches:
        s, p = m["seeker"], m["provider"]
        my_status = interests.get((s, p), "pending")
        rev_status = interests.get((p, s), "pending")
        is_mutual = (my_status == "interested" and rev_status == "interested")
        # Privacy: Phone number sirf mutual interest hone par hi reveal hoga
        safe_match = dict(m)
        safe_match["interest_status"] = my_status
        safe_match["is_mutual"] = is_mutual
        if not is_mutual:
            safe_match["provider_phone"] = ""
        decorated.append(safe_match)
    return decorated


# ---------- Endpoints ----------
@app.get("/")
def health():
    return {
        "status": "ok",
        "service": "Loopra API",
        "version": "2.1.0",
        "engine": "gemini-ai" if genai_client else "universal-fallback",
    }


@app.get("/profiles")
def get_profiles():
    return {"profiles": load_all_profiles(include_embeddings=False)}


@app.post("/profiles")
def create_profile(profile: ProfileIn):
    raw_need = (profile.need or "").strip()
    if raw_need:
        final_need = raw_need
        gap_source = "manual"
    else:
        final_need = auto_detect_gaps(
            name=profile.name.strip(),
            industry=profile.industry.strip(),
            offer=profile.offer.strip(),
            city=profile.city.strip(),
            genai_client=genai_client,
        )
        gap_source = "ai-auto"

    offer_vec = get_embedding(profile.offer, genai_client)
    need_vec = get_embedding(final_need, genai_client)

    conn = get_conn()
    try:
        conn.execute(
            """
            INSERT INTO profiles (name, industry, city, offer, need, gap_source, phone, pin, offer_embedding, need_embedding)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                profile.name.strip(),
                profile.industry.strip(),
                profile.city.strip(),
                profile.offer.strip(),
                final_need,
                gap_source,
                (profile.phone or "").strip(),
                (profile.pin or "").strip(),
                json.dumps(offer_vec) if offer_vec else None,
                json.dumps(need_vec) if need_vec else None,
            ),
        )
        conn.commit()
    except sqlite3.IntegrityError:
        conn.close()
        raise HTTPException(status_code=400, detail=f"Business '{profile.name}' already exists.")
    conn.close()

    all_profiles = load_all_profiles(include_embeddings=True)
    all_matches = decorate_matches_with_optin(build_ml_matches(all_profiles, min_score=35))
    my_name = profile.name.strip().lower()
    my_matches = [m for m in all_matches if m["seeker"].lower() == my_name][:5]

    return {
        "message": "Business added",
        "detected_gap": final_need,
        "gap_source": gap_source,
        "top_matches": my_matches,
        "embedding_generated": bool(offer_vec and need_vec),
    }


@app.put("/profiles/{original_name}")
def update_profile(original_name: str, profile: ProfileIn):
    conn = get_conn()
    existing = conn.execute("SELECT pin FROM profiles WHERE name = ?", (original_name,)).fetchone()
    if not existing:
        conn.close()
        raise HTTPException(status_code=404, detail="Business not found.")

    saved_pin = (existing["pin"] or "").strip()
    given_pin = (profile.pin or "").strip()
    if saved_pin and given_pin != saved_pin:
        conn.close()
        raise HTTPException(status_code=403, detail="Invalid 4-digit owner PIN.")

    raw_need = (profile.need or "").strip()
    if raw_need:
        final_need = raw_need
        gap_source = "manual"
    else:
        final_need = auto_detect_gaps(
            name=profile.name.strip(),
            industry=profile.industry.strip(),
            offer=profile.offer.strip(),
            city=profile.city.strip(),
            genai_client=genai_client,
        )
        gap_source = "ai-auto"

    offer_vec = get_embedding(profile.offer, genai_client)
    need_vec = get_embedding(final_need, genai_client)

    new_pin = given_pin if given_pin else saved_pin
    conn.execute(
        """
        UPDATE profiles
        SET name = ?, industry = ?, city = ?, offer = ?, need = ?, gap_source = ?, phone = ?, pin = ?,
            offer_embedding = ?, need_embedding = ?
        WHERE name = ?
        """,
        (
            profile.name.strip(),
            profile.industry.strip(),
            profile.city.strip(),
            profile.offer.strip(),
            final_need,
            gap_source,
            (profile.phone or "").strip(),
            new_pin,
            json.dumps(offer_vec) if offer_vec else None,
            json.dumps(need_vec) if need_vec else None,
            original_name,
        ),
    )
    conn.commit()
    conn.close()

    all_profiles = load_all_profiles(include_embeddings=True)
    all_matches = decorate_matches_with_optin(build_ml_matches(all_profiles, min_score=35))
    my_name = profile.name.strip().lower()
    my_matches = [m for m in all_matches if m["seeker"].lower() == my_name][:5]

    return {
        "message": "Business updated",
        "detected_gap": final_need,
        "gap_source": gap_source,
        "top_matches": my_matches,
        "embedding_generated": bool(offer_vec and need_vec),
    }


@app.delete("/profiles/{name}")
def delete_profile(name: str, pin: Optional[str] = ""):
    conn = get_conn()
    existing = conn.execute("SELECT pin FROM profiles WHERE name = ?", (name,)).fetchone()
    if not existing:
        conn.close()
        raise HTTPException(status_code=404, detail="Business not found.")

    saved_pin = (existing["pin"] or "").strip()
    if saved_pin and (pin or "").strip() != saved_pin:
        conn.close()
        raise HTTPException(status_code=403, detail="Invalid 4-digit owner PIN.")

    conn.execute("DELETE FROM profiles WHERE name = ?", (name,))
    conn.execute("DELETE FROM match_interests WHERE seeker = ? OR provider = ?", (name, name))
    conn.commit()
    conn.close()
    return {"message": f"Deleted '{name}'"}


@app.get("/matches")
def get_matches():
    profiles = load_all_profiles(include_embeddings=True)
    raw_matches = build_ml_matches(profiles, min_score=35)
    matches = decorate_matches_with_optin(raw_matches)
    engine_label = "gemini-ai" if any(m.get("engine") == "embedding-ml" for m in raw_matches) else "universal-fallback"
    return {
        "matches": matches,
        "count": len(matches),
        "engine": engine_label,
    }


@app.post("/matches/interest")
def set_match_interest(payload: InterestIn):
    if payload.status not in ("interested", "skipped"):
        raise HTTPException(status_code=400, detail="Status must be 'interested' or 'skipped'.")
    conn = get_conn()
    conn.execute(
        """
        INSERT INTO match_interests (seeker, provider, status)
        VALUES (?, ?, ?)
        ON CONFLICT(seeker, provider) DO UPDATE SET status = excluded.status, updated_at = CURRENT_TIMESTAMP
        """,
        (payload.seeker, payload.provider, payload.status),
    )
    rev = conn.execute(
        "SELECT status FROM match_interests WHERE seeker = ? AND provider = ?",
        (payload.provider, payload.seeker),
    ).fetchone()
    conn.commit()
    conn.close()
    is_mutual = (payload.status == "interested" and rev is not None and rev["status"] == "interested")
    return {"status": payload.status, "is_mutual": is_mutual}


@app.get("/loops")
def get_loops():
    profiles = load_all_profiles(include_embeddings=True)
    matches = build_ml_matches(profiles, min_score=35)
    loops = find_three_way_loops(matches)
    return {
        "loops": loops,
        "count": len(loops),
    }


@app.get("/stats")
def get_stats():
    conn = get_conn()
    intros = conn.execute("SELECT COUNT(*) FROM match_events WHERE action IN ('copied_pitch', 'whatsapp_clicked')").fetchone()[0]
    interests = conn.execute("SELECT COUNT(*) FROM match_interests WHERE status = 'interested'").fetchone()[0]
    conn.close()
    return {"intros_sent": intros, "interested_clicks": interests}


@app.post("/events")
def log_event(event: EventIn):
    conn = get_conn()
    conn.execute(
        "INSERT INTO match_events (seeker, provider, score, action) VALUES (?, ?, ?, ?)",
        (event.seeker, event.provider, event.score, event.action),
    )
    conn.commit()
    conn.close()
    return {"status": "logged"}