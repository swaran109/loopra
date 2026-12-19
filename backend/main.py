from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import sqlite3
import os
import re

app = FastAPI(title="Loopra API", version="2.0")

# Allow frontend to connect from local file or live domains
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "loopra.db")
os.makedirs(DATA_DIR, exist_ok=True)


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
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
    rows = conn.execute("SELECT name, industry, city, offer, need, phone FROM profiles ORDER BY id DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.get("/")
def root():
    return {"status": "ok", "service": "Loopra API v2.0", "database": "sqlite"}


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


def build_matches(profiles):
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
                    "provider_phone": provider.get("phone", "")
                })
    matches.sort(key=lambda x: x["score"], reverse=True)
    return matches


@app.get("/matches")
def get_matches():
    profiles = fetch_all_profiles()
    matches = build_matches(profiles)
    return {"matches": matches, "total": len(matches)}


@app.get("/loops")
def get_loops():
    profiles = fetch_all_profiles()
    matches = build_matches(profiles)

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
                    cycle_nodes = (a, b, c)
                    canonical = min(
                        (a, b, c),
                        (b, c, a),
                        (c, a, b),
                    )
                    if canonical not in seen_cycles:
                        seen_cycles.add(canonical)
                        chain = [a, b, c, a]
                        loops.append({
                            "chain": chain,
                            "summary": " -> ".join(chain)
                        })

    return {"loops": loops, "total_loops": len(loops)}