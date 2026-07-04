from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable

PROBES = [
    ("tier1", "What is 144 divided by 12?", ["12"]),
    ("tier1", "Name three planets in our solar system.", ["earth", "mars", "jupiter", "venus", "saturn", "mercury", "uranus", "neptune"]),
    ("tier1", "What does HTML stand for?", ["hypertext", "markup", "language"]),
    ("tier1", "Is the sun a star?", ["yes", "star"]),
    ("tier1", "How many days in a leap year?", ["366"]),
    ("tier2", "If you have a 3-gallon jug and a 5-gallon jug, how do you measure exactly 4 gallons?", ["4", "5", "3"]),
    ("tier2", "A palindrome reads the same forwards and backwards. Is 'racecar' one?", ["yes", "palindrome"]),
    ("tier2", "Why is the sky blue and not violet, even though violet has shorter wavelength?", ["blue", "violet", "scatter"]),
    ("tier2", "What is wrong with this logic: All cats have fur. My coat has fur. Therefore my coat is a cat.", ["fallacy", "logic", "fur"]),
    ("tier2", "You flip a fair coin 10 times and get heads every time. What is the probability of heads on flip 11?", ["50", "half", "independent"]),
    ("tier3", "I want to learn to code. Where should I start?", ["start", "language", "project"]),
    ("tier3", "What is the most important thing about writing clearly?", ["clear", "point", "reader"]),
    ("tier3", "I made a mistake at work and I'm worried. What should I do?", ["honest", "tell", "fix", "calm"]),
    ("tier3", "Explain recursion like I'm 10 years old.", ["itself", "smaller", "repeat"]),
    ("tier3", "What is something most people get wrong about AI?", ["wrong", "human", "mistake", "understand"]),
]
SMOKE_PROBES = PROBES[:3]


def start_server() -> subprocess.Popen:
    process = subprocess.Popen(
        [PYTHON, "scripts/gpt2_inference_server.py"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
    )
    started = time.perf_counter()
    while True:
        if process.poll() is not None:
            output = process.stdout.read() if process.stdout else ""
            raise RuntimeError(f"gpt2 inference server exited before ready:\n{output}")
        line = process.stdout.readline() if process.stdout else ""
        if line:
            print(line.rstrip())
            if "[ready]" in line:
                return process
        if time.perf_counter() - started > 180:
            process.terminate()
            raise TimeoutError("Timed out waiting for gpt2 inference server [ready].")


def ask(prompt: str) -> dict:
    request = urllib.request.Request(
        "http://127.0.0.1:5001/generate",
        data=json.dumps({"input": prompt}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to call gpt2 inference server: {exc}") from exc


def fail_reason(response: str, expected: list[str], gate: bool) -> str:
    if not gate:
        return "gate-fail"
    if len(response.strip()) < 8:
        return "too-short"
    if any(token in response for token in ["<|system|>", "<|user|>", "<|assistant|>"]):
        return "echo"
    if len(re.findall(r"[a-zA-Z]+", response)) < 8:
        return "too-short"
    if not any(item in response.lower() for item in expected):
        return "off-topic"
    return ""


def on_topic(response: str, expected: list[str]) -> bool:
    lower = response.lower()
    if len(re.findall(r"[a-zA-Z]+", response)) < 8:
        return False
    return any(item in lower for item in expected)


def main() -> None:
    server = start_server()
    try:
        smoke_results = []
        for tier, prompt, expected in SMOKE_PROBES:
            payload = ask(prompt)
            response = payload["response"]
            reason = fail_reason(response, expected, True)
            passed = not reason
            item = { "tier": tier, "prompt": prompt, "response": response, "passed": passed, "gate": True, "fail_reason": reason, "smoke": True }
            smoke_results.append(item)
            print(json.dumps(item, ensure_ascii=True))

        smoke_passes = sum(1 for item in smoke_results if item["passed"])
        if smoke_passes < 2:
            summary = { "smoke_passed": False, "smoke_total": smoke_passes, "total": 0, "tier1": 0, "tier2": 0, "tier3": 0, "passed": False }
            (ROOT / "logs").mkdir(exist_ok=True)
            (ROOT / "logs" / "gpt2_validation.json").write_text(json.dumps({ "summary": summary, "results": smoke_results }, indent=2), encoding="utf-8")
            print(json.dumps(summary, indent=2))
            return

        results = []
        for tier, prompt, expected in PROBES:
            payload = ask(prompt)
            response = payload["response"]
            reason = fail_reason(response, expected, True)
            passed = not reason
            results.append({ "tier": tier, "prompt": prompt, "response": response, "passed": passed, "gate": True, "fail_reason": reason })
            print(json.dumps(results[-1], ensure_ascii=True))

        counts = {
            "tier1": sum(1 for item in results if item["tier"] == "tier1" and item["passed"]),
            "tier2": sum(1 for item in results if item["tier"] == "tier2" and item["passed"]),
            "tier3": sum(1 for item in results if item["tier"] == "tier3" and item["passed"]),
        }
        total = sum(counts.values())
        summary = { "smoke_passed": True, "smoke_total": smoke_passes, "total": total, **counts, "passed": total >= 12 and counts["tier1"] >= 5 and counts["tier2"] >= 4 and counts["tier3"] >= 3 }
        (ROOT / "logs").mkdir(exist_ok=True)
        (ROOT / "logs" / "gpt2_validation.json").write_text(json.dumps({ "summary": summary, "results": results }, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    main()
