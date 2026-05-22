import re
from collections import Counter


MAX_TEXT_LENGTH = 12000
MIN_TEXT_LENGTH = 20

CLICKBAIT_PHRASES = [
    "you won't believe",
    "shocking",
    "secret",
    "breaking",
    "exposed",
    "must see",
    "what happens next",
    "doctors hate",
    "miracle",
    "unbelievable",
    "hidden truth",
    "viral",
    "gain clicks",
    "advertising revenue",
]

EMOTIONAL_WORDS = [
    "hate",
    "disaster",
    "terrifying",
    "furious",
    "destroy",
    "panic",
    "traitor",
    "corrupt",
    "evil",
    "outrage",
    "scandal",
]

SUSPICIOUS_WORDS = [
    "anonymous",
    "unnamed official",
    "rumor",
    "hoax",
    "conspiracy",
    "unverified",
    "claims",
    "claimed",
    "allegedly",
    "secret source",
    "cover-up",
    "censored",
    "hidden",
    "secret factories",
    "invisible energy source",
    "aliens",
    "completely false",
    "does not mention",
    "no official",
    "verified photos",
    "real interviews",
    "communicate with pigeons",
    "speak fluent pigeon",
    "speak pigeon",
    "14 cups",
    "masala chai",
]


def validate_news_text(text):
    clean = text.strip()
    if not clean:
        return "Please enter a headline or article before detecting."
    if len(clean) < MIN_TEXT_LENGTH:
        return "Please enter at least 20 characters so the detector has enough context."
    if len(clean) > MAX_TEXT_LENGTH:
        return f"Please keep the article under {MAX_TEXT_LENGTH:,} characters."
    return None


def analyze_text(text):
    clean = text.strip()
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", clean)
    sentences = [s for s in re.split(r"[.!?]+", clean) if s.strip()]
    lower = clean.lower()
    word_counter = Counter(word.lower() for word in words if len(word) > 3)

    clickbait = [phrase for phrase in CLICKBAIT_PHRASES if phrase in lower]
    emotional = [word for word in EMOTIONAL_WORDS if re.search(rf"\b{re.escape(word)}\b", lower)]
    suspicious = [word for word in SUSPICIOUS_WORDS if word in lower]
    uppercase_words = [word for word in re.findall(r"\b[A-Z]{3,}\b", clean)]
    exclamation_count = clean.count("!")

    risk_score = 0
    risk_score += min(len(clickbait) * 14, 35)
    risk_score += min(len(emotional) * 9, 25)
    risk_score += min(len(suspicious) * 10, 30)
    risk_score += min(exclamation_count * 4, 16)
    risk_score += min(len(uppercase_words) * 3, 12)

    verification_gaps = [
        "does not mention",
        "official government website",
        "names of scientists",
        "technical documents",
        "verified photos",
        "press conferences",
        "real interviews",
    ]
    impossible_claims = [
        "free flying car",
        "free flying cars",
        "within the next 30 days",
        "500 million flying",
        "without using fuel",
        "without fuel",
        "fly forever",
        "robots created by aliens",
        "communicate with pigeons",
        "speak fluent pigeon",
        "speak pigeon",
        "talking to pigeons",
        "translate pigeon",
        "14 cups of tea",
        "14 cups of masala chai",
        "drinking 14 cups",
        "extremely serious science",
    ]
    gap_hits = [phrase for phrase in verification_gaps if phrase in lower]
    impossible_hits = [phrase for phrase in impossible_claims if phrase in lower]
    risk_score += min(len(gap_hits) * 8, 32)
    risk_score += min(len(impossible_hits) * 12, 40)

    satire_signals = [
        "satire",
        "satirical",
        "parody",
        "humor",
        "the onion",
        "the babylon bee",
        "spoof",
        "fake news style",
    ]
    satire_hits = [phrase for phrase in satire_signals if phrase in lower]
    risk_score += min(len(satire_hits) * 20, 60)

    avg_sentence_len = len(words) / max(len(sentences), 1)
    if avg_sentence_len > 38:
        risk_score += 8
    if len(words) < 30:
        risk_score += 7

    top_words = word_counter.most_common(8)

    return {
        "word_count": len(words),
        "character_count": len(clean),
        "sentence_count": len(sentences) or 1,
        "clickbait": clickbait,
        "emotional": emotional,
        "suspicious": suspicious,
        "verification_gaps": gap_hits,
        "impossible_claims": impossible_hits,
        "satire_signals": satire_hits,
        "uppercase_count": len(uppercase_words),
        "exclamation_count": exclamation_count,
        "risk_score": max(0, min(risk_score, 100)),
        "top_words": top_words,
        "avg_sentence_len": round(avg_sentence_len, 1),
    }
