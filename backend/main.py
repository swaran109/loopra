from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai
import sqlite3
import os
import re
import json

# Load .env from backend directory
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BACKEND_DIR, ".env"))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
ai_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

app = FastAPI(title="Loopra API", version="2.5")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(BACKEND_DIR)
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "loopra.db")
os.makedirs(DATA_DIR, exist_ok=True)


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS profiles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            industry TEXT NOT NULL,
            city TEXT NOT NULL,
            offer TEXT NOT NULL,
            need TEXT NOT NULL,
            phone TEXT DEFAULT ''
        )
    """)
    conn.commit()
    conn.close()


init_db()


class BusinessProfile(BaseModel):
    name: str
    industry: str
    city: str
    offer: str
    need: str
    phone: str = ""


STOPWORDS = {
    "we", "need", "want", "looking", "for", "a", "an", "the", "and", "or", "in",
    "of", "to", "with", "our", "is", "are", "that", "who", "can", "provide",
    "offer", "services", "service", "business", "local", "best", "good", "help"
}


def extract_keywords(text: str) -> set:
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return {w for w in words if len(w) > 2 and w not in STOPWORDS}


def fetch_all_profiles():
    conn = get_db()
    rows = conn.execute(
        "SELECT name, industry, city, offer, need, phone FROM profiles ORDER BY id DESC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.get("/")
def root():
    return {
        "status": "ok",
        "service": "Loopra API v2.5",
        "database": "sqlite",
        "ai_enabled": ai_client is not None,
    }


@app.get("/profiles")
def get_profiles():
    profiles = fetch_all_profiles()
    return {"profiles": profiles, "total": len(profiles)}


@app.post("/profiles")
def add_profile(profile: BusinessProfile):
    conn = get_db()
    try:
        conn.execute(
            "INSERT INTO profiles (name, industry, city, offer, need, phone) VALUES (?, ?, ?, ?, ?, ?)",
            (
                profile.name.strip(),
                profile.industry.strip(),
                profile.city.strip(),
                profile.offer.strip(),
                profile.need.strip(),
                profile.phone.strip(),
            ),
        )
        conn.commit()
    except sqlite3.IntegrityError:
        conn.close()
        raise HTTPException(status_code=400, detail=f"Business '{profile.name}' already exists.")
    conn.close()
    return {"message": "Profile saved", "profile": profile.dict()}


@app.put("/profiles/{name}")
def update_profile(name: str, profile: BusinessProfile):
    conn = get_db()
    cur = conn.execute(
        """
        UPDATE profiles
        SET name = ?, industry = ?, city = ?, offer = ?, need = ?, phone = ?
        WHERE name = ?
        """,
        (
            profile.name.strip(),
            profile.industry.strip(),
            profile.city.strip(),
            profile.offer.strip(),
            profile.need.strip(),
            profile.phone.strip(),
            name,
        ),
    )
    conn.commit()
    conn.close()
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="Business not found")
    return {"message": "Profile updated", "profile": profile.dict()}


@app.delete("/profiles/{name}")
def delete_profile(name: str):
    conn = get_db()
    cur = conn.execute("DELETE FROM profiles WHERE name = ?", (name,))
    conn.commit()
    conn.close()
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="Business not found")
    return {"message": f"Deleted '{name}'"}


def build_matches_keyword(profiles):
    matches = []
    for seeker in profiles:
        need_kw = extract_keywords(seeker["need"])
        if not need_kw:
            continue
        for provider in profiles:
            if seeker["name"] == provider["name"]:
                continue
            offer_kw = extract_keywords(provider["offer"])
            common = need_kw.intersection(offer_kw)
            if common:
                score = min(98, max(55, int((len(common) / max(1, len(need_kw))) * 100) + 40))
                matched_str = ", ".join(sorted(common))
                pitch = (
                    f"Hi {provider['name']} team! We noticed you offer {provider['offer']}. "
                    f"{seeker['name']} ({seeker['city']}) is currently looking for {seeker['need']} "
                    f"(key match: {matched_str}). Would you like to connect for a quick mutual intro?"
                )
                matches.append({
                    "seeker": seeker["name"],
                    "seeker_industry": seeker["industry"],
                    "provider": provider["name"],
                    "provider_industry": provider["industry"],
                    "city": provider["city"],
                    "need": seeker["need"],
                    "offer": provider["offer"],
                    "score": score,
                    "matched_on": sorted(list(common)),
                    "pitch": pitch,
                    "provider_phone": provider.get("phone", ""),
                })
    matches.sort(key=lambda x: x["score"], reverse=True)
    return matches


def build_matches_ai(profiles):
    if not ai_client or len(profiles) < 2:
        return build_matches_keyword(profiles)

    profile_map = {p["name"]: p for p in profiles}
    simplified = [
        {
            "name": p["name"],
            "industry": p["industry"],
            "city": p["city"],
            "offer": p["offer"],
            "need": p["need"],
        }
        for p in profiles
    ]

    prompt = f"""
You are a B2B matchmaking engine for local businesses.
Given these business profiles, find genuine matches where one business's NEED can be fulfilled by another business's OFFER (understand meaning, not just exact keywords).
Do NOT match a business with itself. Only include matches with score >= 60.

Profiles:
{json.dumps(simplified, ensure_ascii=False)}

Return ONLY a valid JSON array of objects (no markdown fences, no extra text) with these exact keys:
- "seeker": exact name of business that has the need
- "provider": exact name of business whose offer fulfills the need
- "score": integer 60 to 99
- "matched_on": array of 1 to 3 short keywords/concepts explaining the match
- "pitch": warm, concise WhatsApp-ready introduction message (2 sentences) from Loopra introducing seeker to provider
"""

    try:
        response = ai_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        raw = (response.text or "").strip()
        raw = re.sub(r"^```json\s*|^```\s*|```$", "", raw, flags=re.MULTILINE).strip()
        items = json.loads(raw)

        matches = []
        for item in items:
            s_name = item.get("seeker")
            p_name = item.get("provider")
            if s_name not in profile_map or p_name not in profile_map or s_name == p_name:
                continue
            s = profile_map[s_name]
            p = profile_map[p_name]
            matches.append({
                "seeker": s["name"],
                "seeker_industry": s["industry"],
                "provider": p["name"],
                "provider_industry": p["industry"],
                "city": p["city"],
                "need": s["need"],
                "offer": p["offer"],
                "score": int(item.get("score", 70)),
                "matched_on": item.get("matched_on", []),
                "pitch": item.get("pitch", ""),
                "provider_phone": p.get("phone", ""),
            })
        matches.sort(key=lambda x: x["score"], reverse=True)
        return matches if matches else build_matches_keyword(profiles)
    except Exception:
        return build_matches_keyword(profiles)


@app.get("/matches")
def get_matches():
    profiles = fetch_all_profiles()
    matches = build_matches_ai(profiles)
    return {
        "matches": matches,
        "total": len(matches),
        "engine": "gemini-ai" if ai_client else "keyword",
    }


@app.get("/loops")
def get_loops():
    profiles = fetch_all_profiles()
    matches = build_matches_ai(profiles)

    adj = {}
    for m in matches:
        adj.setdefault(m["seeker"], set()).add(m["provider"])

    seen_cycles = set()
    loops = []

    for a in adj:
        for b in adj.get(a, []):
            if b == a:
                continue
            for c in adj.get(b, []):
                if c in (a, b):
                    continue
                if a in adj.get(c, []):
                    canonical = min((a, b, c), (b, c, a), (c, a, b))
                    if canonical not in seen_cycles:
                        seen_cycles.add(canonical)
                        chain = [a, b, c, a]
                        loops.append({"chain": chain, "summary": " -> ".join(chain)})

    return {"loops": loops, "total_loops": len(loops)}