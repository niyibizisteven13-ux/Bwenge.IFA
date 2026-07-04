import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BRAIN_DIR = ROOT / "ifa_brain"


def tokenize(text):
    return re.findall(r"[a-z0-9$.,%-]+", text.lower())


def search(query, limit=5):
    query_tokens = set(tokenize(query))
    matches = []

    for path in BRAIN_DIR.rglob("*.md"):
        text = path.read_text(encoding="utf-8")
        score = sum(1 for token in tokenize(text) if token in query_tokens and len(token) > 2)
        if score:
            matches.append({
                "file": str(path.relative_to(BRAIN_DIR)),
                "score": score,
                "preview": " ".join(text.split())[:500]
            })

    return sorted(matches, key=lambda item: item["score"], reverse=True)[:limit]


if __name__ == "__main__":
    for result in search("market pricing customer validation"):
        print(f"{result['score']} {result['file']}")
        print(result["preview"])
        print()
