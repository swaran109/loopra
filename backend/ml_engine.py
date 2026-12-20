import math
from typing import List, Dict, Optional

# Universal B2B Growth Pillars (sirf tab use honge jab Gemini API key na ho)
UNIVERSAL_GROWTH_PILLARS = [
    "digital marketing",
    "social media reels",
    "event photography",
    "product shoots",
    "custom packaging",
    "printed labels",
    "eco-friendly boxes",
    "website development",
    "branding",
    "accounting",
    "GST compliance",
    "logistics",
    "corporate catering",
    "event catering",
    "workspace",
    "local B2B referrals",
    "lead generation",
    "staffing",
    "interior design",
    "IT support",
]


def _is_relevant_gap(pillar: str, industry_low: str, offer_low: str) -> bool:
    """Check karta hai ki suggested gap business ki khud ki service ya industry toh nahi hai."""
    p_low = pillar.lower()
    if p_low in offer_low or p_low in industry_low:
        return False
    # Word-level check taaki 'packaging' wale ko 'custom packaging' na mile
    stop = {"custom", "local", "eco-friendly", "for", "and", "the"}
    pillar_words = [w for w in p_low.replace("-", " ").split() if len(w) > 3 and w not in stop]
    for w in pillar_words:
        if w in industry_low or w in offer_low:
            return False
    return True


def auto_detect_gaps(name: str, industry: str, offer: str, city: str, genai_client=None) -> str:
    """
    Universal AI Gap Discovery:
    - Gemini AI active ho toh exact, non-redundant growth gaps nikalta hai.
    - Fallback mode mein business ki industry aur offer ko exclude karke
      sirf genuinely missing growth pillars select karta hai.
    """
    clean_industry = (industry or "Business").strip()
    clean_offer = (offer or "").strip()
    ind_low = clean_industry.lower()
    off_low = clean_offer.lower()

    if genai_client:
        prompt = (
            f"You are a B2B growth strategist. A business named '{name}' in '{city}' "
            f"in the '{clean_industry}' industry offers: '{clean_offer}'. "
            f"List 3 to 4 specific services or B2B partnerships they genuinely NEED to grow "
            f"(DO NOT list '{clean_industry}' or anything they already offer like '{clean_offer}'). "
            f"Reply ONLY as a clean comma-separated phrase (max 16 words), no bullets, no quotes."
        )
        try:
            resp = genai_client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            text = (resp.text or "").strip().strip('"').strip("'")
            if text:
                return text
        except Exception:
            pass

    # Smart Universal Fallback (never repeats business's own industry or offer)
    missing = [p for p in UNIVERSAL_GROWTH_PILLARS if _is_relevant_gap(p, ind_low, off_low)]
    # Pick 4 distinct gaps based on business name hash so every business gets tailored results
    if not missing:
        return "lead generation, website development, branding, local B2B referrals"
    start_idx = sum(ord(c) for c in (name + clean_industry)) % max(1, len(missing) - 3)
    selected = missing[start_idx:start_idx + 4]
    if len(selected) < 4:
        selected = missing[:4]
    return ", ".join(selected)


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Do numeric vectors ke beech semantic similarity (0.0 to 1.0) nikalta hai."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def get_embedding(text: str, genai_client=None) -> Optional[List[float]]:
    """Gemini Embedding API se text ka numeric vector banata hai."""
    if not genai_client or not (text or "").strip():
        return None
    try:
        resp = genai_client.models.embed_content(
            model="text-embedding-004",
            contents=text.strip(),
        )
        return resp.embeddings[0].values
    except Exception:
        return None


def token_overlap_fallback(need_text: str, offer_text: str) -> float:
    """Recall-friendly token overlap (embedding unavailable hone par)."""
    stop = {"and", "the", "for", "with", "local", "b2b", "your", "that", "from", "custom", "services"}
    set_need = {w.strip(".,!?;:-").lower() for w in (need_text or "").split() if len(w) > 2 and w.lower() not in stop}
    set_offer = {w.strip(".,!?;:-").lower() for w in (offer_text or "").split() if len(w) > 2 and w.lower() not in stop}
    if not set_need or not set_offer:
        return 0.0
    overlap = len(set_need & set_offer)
    return min(1.0, overlap / max(1, min(len(set_need), len(set_offer))))


def score_pair(seeker: Dict, provider: Dict) -> Dict:
    """Hybrid ML + Universal Strength-Gap Score (0-99)."""
    if seeker.get("need_embedding") and provider.get("offer_embedding"):
        sim = cosine_similarity(seeker["need_embedding"], provider["offer_embedding"])
        engine_used = "embedding-ml"
    else:
        sim = token_overlap_fallback(seeker.get("need", ""), provider.get("offer", ""))
        engine_used = "token-fallback"

    # 1. Semantic Similarity (55% weight)
    sim_score = sim * 55

    # 2. Location Proximity (25% weight)
    same_city = seeker.get("city", "").strip().lower() == provider.get("city", "").strip().lower()
    loc_score = 25 if same_city else 10

    # 3. Direct 2-Way Reciprocity Check (15% weight)
    if provider.get("need_embedding") and seeker.get("offer_embedding"):
        rev_sim = cosine_similarity(provider["need_embedding"], seeker["offer_embedding"])
        is_two_way = rev_sim >= 0.60
    else:
        is_two_way = token_overlap_fallback(provider.get("need", ""), seeker.get("offer", "")) >= 0.20
    rec_score = 15 if is_two_way else 5

    # 4. Profile Completeness (5% weight)
    comp_score = 5 if (len(seeker.get("need", "")) > 8 and len(provider.get("offer", "")) > 8) else 2

    final_score = round(min(99, sim_score + loc_score + rec_score + comp_score))

    return {
        "seeker": seeker["name"],
        "provider": provider["name"],
        "seeker_industry": seeker.get("industry", ""),
        "provider_industry": provider.get("industry", ""),
        "city": seeker.get("city", ""),
        "need": seeker.get("need", ""),
        "gap_source": seeker.get("gap_source", "ai-auto"),
        "offer": provider.get("offer", ""),
        "score": final_score,
        "semantic_similarity": round(sim, 3),
        "is_two_way": is_two_way,
        "engine": engine_used,
        "provider_phone": provider.get("phone", ""),
        "pitch": (
            f"Hi {provider['name']} team! I'm reaching out from {seeker['name']} ({seeker.get('city', '')}). "
            f"Loopra identified '{seeker.get('need', '')}' as a growth gap for us, and your offering looks like a strong fit. "
            f"Would you be open to a quick 10-minute intro call?"
        ),
    }


def build_ml_matches(profiles: List[Dict], min_score: int = 35) -> List[Dict]:
    matches = []
    for seeker in profiles:
        for provider in profiles:
            if seeker["name"] == provider["name"]:
                continue
            m = score_pair(seeker, provider)
            if m["score"] >= min_score:
                matches.append(m)
    return sorted(matches, key=lambda x: x["score"], reverse=True)


def find_three_way_loops(matches: List[Dict]) -> List[Dict]:
    adj = {}
    for m in matches:
        adj.setdefault(m["seeker"], set()).add(m["provider"])

    loops, seen = [], set()
    for a in adj:
        for b in adj.get(a, []):
            if b == a:
                continue
            for c in adj.get(b, []):
                if c in (a, b):
                    continue
                if a in adj.get(c, []):
                    key = min((a, b, c), (b, c, a), (c, a, b))
                    if key not in seen:
                        seen.add(key)
                        loops.append({
                            "chain": [a, b, c, a],
                            "summary": f"{a} → {b} → {c} → {a}",
                        })
    return loops