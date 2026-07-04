import json
import os
import re
from pathlib import Path
from typing import Optional

import torch

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
except Exception:  # pragma: no cover - optional dependency fallback
    AutoModelForCausalLM = None
    AutoTokenizer = None
    pipeline = None

from scripts.data_bridge import get_business_context


ROOT = Path(__file__).resolve().parents[1]
MODEL_FILE = ROOT / "models" / "ifa_brain_v1" / "tiny_brain.json"
MARKET_FILE = ROOT / "data" / "local_market.json"
MODEL_ID = os.getenv("BRAIN_MODEL_ID", "gpt2")
_ENGINE_INSTANCE = None


class DynamicBrainEngine:
    def __init__(self, model_id: str):
        print(f"[Brain Sync] Loading CPU-Optimized Model Engine: {model_id}...")
        self.model_id = model_id
        self.tokenizer = None
        self.model = None
        self.generator = None
        self.enabled = False
        self._load()

    def _load(self) -> None:
        if pipeline is None or AutoTokenizer is None or AutoModelForCausalLM is None:
            return
        try:
            # Pull tokenizer explicitly ensuring chat template support flags remain intact
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
            # Hard anchor execution to CPU using float32 precision
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                device_map=None,
                torch_dtype=torch.float32,
                trust_remote_code=True,
            ).to("cpu")
            self.generator = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                device=-1,
            )
            self.enabled = True
            print("[Brain Sync] System online. Local reasoning active.")
        except Exception as exc:
            print(f"[Brain Sync] Local model unavailable, using deterministic fallback: {exc}")

    def run_inference(self, question: str, business_context: str, market_context: str) -> str:
        if self.enabled and self.generator is not None:
            system_instruction = build_system_instruction(question, business_context, market_context)
            has_chat_template = bool(getattr(self.tokenizer, "chat_template", None))
            if not has_chat_template:
                print("[Brain Sync] Tokenizer lacks chat template; using deterministic fallback.")
                return build_fallback_response(question, business_context, market_context)
            try:
                messages = [
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": question},
                ]
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                outputs = self.generator(
                    prompt,
                    max_new_tokens=120,
                    do_sample=True,
                    temperature=0.2,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
                generated_text = outputs[0]["generated_text"]
                if prompt in generated_text:
                    return generated_text.replace(prompt, "").strip()
                return generated_text.strip()
            except Exception as exc:
                print(f"[Brain Sync] Generation failed, using fallback: {exc}")
        return build_fallback_response(question, business_context, market_context)


def get_real_context() -> str:
    if not MARKET_FILE.exists():
        return "No local market data found."
    data = json.loads(MARKET_FILE.read_text(encoding="utf-8"))
    stance = "above" if float(data.get("btc_price", 0)) >= float(data.get("200_ema", 0)) else "below"
    btc = float(data.get("btc_price", 0))
    eth = float(data.get("eth_price", 0))
    ema = float(data.get("200_ema", 0))
    return (
        f"Local sync {data.get('last_updated')}: BTC is at ${btc:,.0f}, "
        f"ETH is at ${eth:,.0f}, RSI is {data.get('macro_rsi')}, "
        f"and BTC is {stance} the 200-day EMA at ${ema:,.0f}."
    )


def build_system_instruction(question: str, business_context: str, market_context: str) -> str:
    return (
        "You are a sophisticated Independent Financial Agent context engine.\n"
        "Analyze the user's request using the live operational context below.\n\n"
        f"[LIVE OPERATIONAL CONTEXT]\n{business_context}\n\n"
        f"[MARKET INDICATORS]\n{market_context}\n\n"
        "[CRITICAL EVALUATION RULES]\n"
        "- If runway is under 12 months, prioritize defense. Avoid chasing speculative long trades.\n"
        "- If runway is under 8 months, do not add high-beta exposure. Explicitly recommend preserving cash, reducing risk, and waiting for a pullback or clearer confirmation before acting.\n"
        "- Enforce a strict 1-2% position sizing ceiling across all responses.\n"
        f"User question: {question}"
    )


def build_fallback_response(question: str, business_context: str, market_context: str) -> str:
    runway = _extract_runway_months(business_context)
    q = question.lower()
    market_hint = market_context

    if runway is not None and runway < 8:
        return (
            "Do not chase new BTC exposure right now. Preserve cash, reduce risk, and wait for a pullback or clearer confirmation before acting. "
            f"Your current operational runway is {runway:.1f} months, placing the business in a high-sensitivity risk tier. "
            f"Prioritize defense until cash reserves stabilize. {market_hint}"
        )

    if runway is not None and runway < 12:
        return (
            f"Runway is {runway:.1f} months, so keep exposure conservative and avoid unnecessary leverage. "
            f"{market_hint}"
        )

    if "btc" in q and ("outlook" in q or "market" in q):
        return (
            "The market setup is constructive only if the 200-day EMA remains intact; otherwise, stay disciplined with small risk and wait for confirmation. "
            f"{market_hint}"
        )

    if "risk" in q:
        return "Risk only 1-2% of capital per trade. Position size equals account risk amount divided by entry minus stop loss."

    if "200-day" in q or "200 day" in q:
        return "The 200-day EMA is the macro trend filter. Hold discipline and confirm with the broader trend before adding risk."

    if "rsi" in q:
        return "RSI is only a signal, not a complete decision. Use it with trend confirmation and keep risk small."

    return "Use the current market and business context to stay conservative, preserve cash, and wait for confirmation before adding risk."


def _extract_runway_months(business_context: str) -> Optional[float]:
    if not business_context or "No local business data found" in business_context:
        return None
    match = re.search(r"runway is ([0-9]+(?:\.[0-9]+)?) months", business_context, re.IGNORECASE)
    if match:
        return float(match.group(1))
    return None


def ask_ifa(question: str) -> str:
    global _ENGINE_INSTANCE
    business_context = get_business_context()
    market_context = get_real_context()

    if _ENGINE_INSTANCE is None:
        _ENGINE_INSTANCE = DynamicBrainEngine(MODEL_ID)

    return _ENGINE_INSTANCE.run_inference(question, business_context, market_context)


if __name__ == "__main__":
    print(ask_ifa("What is the market outlook for BTC?"))
