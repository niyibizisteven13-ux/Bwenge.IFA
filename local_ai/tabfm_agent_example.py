"""Optional TabFM-based decision agent example for IFA.

This module demonstrates how IFA can use a TabFM-style classifier for
business decisions such as credit approvals, risk flags, or workflow routing.

It prefers the real TabFM backend when the optional dependency is available,
but it automatically falls back to a deterministic policy so the example still
runs in a lightweight local environment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List

import numpy as np
import pandas as pd

try:
    from tabfm import TabFMClassifier  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    TabFMClassifier = None  # type: ignore

try:
    from tabfm import tabfm_v1_0_0_pytorch as tabfm_v1_0_0  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    tabfm_v1_0_0 = None  # type: ignore


@dataclass
class DecisionResult:
    decision: str
    confidence: List[float]


class TabFMDecisionAgent:
    """A small wrapper around TabFM for business-rule style classification."""

    def __init__(self, use_fallback: bool = True) -> None:
        self._backend = "fallback"
        self._fit_complete = False
        self._business_rules_df: pd.DataFrame | None = None
        self._business_decisions: np.ndarray | None = None
        self._model: Any = None

        if TabFMClassifier is not None and tabfm_v1_0_0 is not None:
            try:
                print("Loading TabFM foundation weights...")
                foundation_model = tabfm_v1_0_0.load()
                self._model = TabFMClassifier(model=foundation_model)
                self._backend = "tabfm"
            except Exception as exc:  # pragma: no cover - runtime dependency
                print(f"TabFM backend unavailable; using fallback policy: {exc}")
        elif use_fallback:
            print("TabFM dependency not installed; using deterministic fallback policy.")

    def fit(self, context_df: pd.DataFrame, decisions: np.ndarray) -> "TabFMDecisionAgent":
        if self._backend == "tabfm" and self._model is not None:
            self._model.fit(context_df, decisions)
        else:
            self._business_rules_df = context_df.copy()
            self._business_decisions = np.asarray(decisions)
        self._fit_complete = True
        return self

    def predict(self, request_df: pd.DataFrame) -> np.ndarray:
        if not self._fit_complete:
            raise RuntimeError("The agent must be fitted before prediction.")
        if self._backend == "tabfm" and self._model is not None:
            return np.asarray(self._model.predict(request_df))
        return np.asarray([self._fallback_decision(row) for _, row in request_df.iterrows()])

    def predict_proba(self, request_df: pd.DataFrame) -> np.ndarray:
        if not self._fit_complete:
            raise RuntimeError("The agent must be fitted before prediction.")
        if self._backend == "tabfm" and self._model is not None:
            return np.asarray(self._model.predict_proba(request_df))
        return np.asarray([self._fallback_confidence(row) for _, row in request_df.iterrows()])

    def _fallback_decision(self, row: pd.Series) -> str:
        annual_income = float(row.get("annual_income", 0.0))
        credit_score = float(row.get("credit_score", 0.0))
        employment = str(row.get("employment", "")).strip().lower()

        if credit_score < 600 or annual_income < 40000 or employment == "unemployed":
            return "Deny"
        return "Approve"

    def _fallback_confidence(self, row: pd.Series) -> List[float]:
        decision = self._fallback_decision(row)
        if decision == "Deny":
            return [0.18, 0.82]
        return [0.82, 0.18]


def build_demo_inputs() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    business_rules_df = pd.DataFrame(
        {
            "annual_income": [45000, 120000, 30000, 85000],
            "credit_score": [600, 750, 520, 680],
            "employment": ["Self", "Employed", "Unemployed", "Employed"],
        }
    )
    business_decisions = np.array(["Approve", "Approve", "Deny", "Approve"])
    new_application = pd.DataFrame(
        {
            "annual_income": [32000],
            "credit_score": [580],
            "employment": ["Employed"],
        }
    )
    return business_rules_df, business_decisions, new_application


def run_demo() -> DecisionResult:
    business_rules_df, business_decisions, new_application = build_demo_inputs()
    agent = TabFMDecisionAgent()
    agent.fit(business_rules_df, business_decisions)

    decision = agent.predict(new_application)[0]
    confidence = agent.predict_proba(new_application)[0].tolist()

    print("--- Agent Action Triggered ---")
    print(f"Incoming Application Decision: {decision}")
    print(f"Confidence Level: {confidence}")

    if decision == "Deny":
        print("Action: Sending automated rejection email and logging to CRM.")
    else:
        print("Action: Routing to manual review or next-step automation.")

    return DecisionResult(decision=str(decision), confidence=confidence)


if __name__ == "__main__":
    run_demo()
