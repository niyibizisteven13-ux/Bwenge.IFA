import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "ifa_data.json"
REPORT_DIR = ROOT / "reports"


def load_data():
    if not DATA_PATH.exists():
        return {"businessIdeas": [], "marketResearch": [], "reports": []}
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def generate_report():
    data = load_data()
    idea = (data.get("businessIdeas") or [{}])[-1]
    research = (data.get("marketResearch") or [{}])[-1]

    title = idea.get("title", "IFA Business Development Report")
    content = [
        f"# {title}",
        "",
        "## Idea",
        f"Customer: {idea.get('customer', 'Not recorded')}",
        f"Problem: {idea.get('problem', 'Not recorded')}",
        f"Solution: {idea.get('solution', 'Not recorded')}",
        f"Revenue Model: {idea.get('revenueModel', 'Not recorded')}",
        "",
        "## Market",
        f"Market: {research.get('market', 'Not recorded')}",
        f"Segment: {research.get('segment', 'Not recorded')}",
        f"Competitors: {research.get('competitors', 'Not recorded')}",
        "",
        "## Next Actions",
        "- Interview target customers.",
        "- Test pricing.",
        "- Record cashflow assumptions.",
        "- Add training examples from what you learn.",
    ]

    REPORT_DIR.mkdir(exist_ok=True)
    path = REPORT_DIR / "business_development_report.md"
    path.write_text("\n".join(content), encoding="utf-8")
    return path


if __name__ == "__main__":
    print(generate_report())
