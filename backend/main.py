from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import json
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Loopra — Universal Gap Matcher API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "profiles.json")

DEFAULT_PROFILES = [
    {
        "name": "Brew & Bite Cafe",
        "industry": "Food & Beverage",
        "city": "Vadodara",
        "offer": "Corporate snacks, coffee, and event catering",
        "need": "Instagram reels, social media, and local marketing"
    },
    {
        "name": "PixelCraft Studio",
        "industry": "Digital Marketing",
        "city": "Vadodara",
        "offer": "Instagram reels, social media, and local marketing",
        "need": "Website development, SEO, and landing pages"
    },
    {
        "name": "CodeNest Agency",
        "industry": "Tech & Software",
        "city": "Ahmedabad",
        "offer": "Website development, SEO, and landing pages",
        "need": "Corporate snacks, coffee, and event catering"
    },
    {
        "name": "FreshPack Solutions",
        "industry": "Packaging",
        "city": "Vadodara",
        "offer": "Eco-friendly food packaging and custom boxes",
        "need": "Cafe, bakery, and restaurant clients"
    }
]


def load_profiles() -> List[dict]:
    if not os.path.exists(DATA_FILE):
        save_profiles(DEFAULT_PROFILES)
        return list(DEFAULT_PROFILES)
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_profiles(profiles: List[dict]) -> None:
    os.makedirs(os.path.dirname(DATA_FILE), exist_ok=True)
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(profiles, f, indent=2, ensure_ascii=False)


class BusinessProfile(BaseModel):
    name: str
    industry: str
    city: str
    offer: str
    need: str
    phone: str = ""


@app.get("/")
def root():
    return {"status": "Loopra API is running"}


@app.get("/profiles")
def get_profiles():
    return {"profiles": load_profiles()}


@app.post("/profiles")
def add_profile(profile: BusinessProfile):
    profiles = load_profiles()
    profiles.append(profile.model_dump())
    save_profiles(profiles)
    return {"message": "Profile saved permanently", "total": len(profiles)}


@app.delete("/profiles/{name}")
def delete_profile(name: str):
    profiles = load_profiles()
    updated = [p for p in profiles if p["name"].lower() != name.lower()]
    if len(updated) == len(profiles):
        return {"message": "Profile not found", "deleted": False}
    save_profiles(updated)
    return {"message": "Profile deleted", "deleted": True, "total": len(updated)}


@app.get("/matches")
def get_matches():
    profiles = load_profiles()
    matches = []
    stop_words = {"&", "and", "for", "the", "in", "of", "to", "a"}
    for seeker in profiles:
        for provider in profiles:
            if seeker["name"] == provider["name"]:
                continue
            s_words = set(w.strip(",.") for w in seeker["need"].lower().split()) - stop_words
            p_words = set(w.strip(",.") for w in provider["offer"].lower().split()) - stop_words
            common = s_words.intersection(p_words)
            if common:
                score = min(98, 55 + len(common) * 15)
                pitch = (
                    f"Hi {seeker['name']} team, we noticed you need '{seeker['need']}'. "
                    f"{provider['name']} ({provider['city']}) offers '{provider['offer']}'. "
                    f"Would you like a quick introduction to explore a collaboration?"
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
    return {"matches": matches}


@app.get("/loops")
def get_loops():
    profiles = load_profiles()
    stop_words = {"&", "and", "for", "the", "in", "of", "to", "a"}

    def matches_need(seeker, provider):
        if seeker["name"] == provider["name"]:
            return False
        s_words = set(w.strip(",.") for w in seeker["need"].lower().split()) - stop_words
        p_words = set(w.strip(",.") for w in provider["offer"].lower().split()) - stop_words
        return len(s_words.intersection(p_words)) > 0

    graph = {p["name"]: [] for p in profiles}
    for seeker in profiles:
        for provider in profiles:
            if matches_need(seeker, provider):
                graph[seeker["name"]].append(provider["name"])

    loops = []
    seen = set()

    for a in graph:
        for b in graph[a]:
            if b == a:
                continue
            for c in graph[b]:
                if c in (a, b):
                    continue
                if a in graph[c]:
                    cycle_key = tuple(sorted([a, b, c]))
                    if cycle_key not in seen:
                        seen.add(cycle_key)
                        loops.append({
                            "chain": [a, b, c, a],
                            "summary": f"{a} -> {b} -> {c} -> {a}"
                        })

    return {"loops": loops, "total_loops": len(loops)}