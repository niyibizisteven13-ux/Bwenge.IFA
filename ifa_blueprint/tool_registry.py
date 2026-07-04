import json
from datetime import datetime
from pathlib import Path


class IFATools:
    """Local tool registry using only Python standard library modules."""

    def __init__(self, db_path="ifa_ledger.json"):
        self.db_path = Path(db_path)
        self._init_store()

    def _init_store(self):
        if not self.db_path.exists():
            self._save({"ledger": [], "trades": []})

    def _load(self):
        return json.loads(self.db_path.read_text(encoding="utf-8"))

    def _save(self, store):
        self.db_path.write_text(json.dumps(store, indent=2), encoding="utf-8")

    def _next_id(self, rows):
        return max([row.get("id", 0) for row in rows], default=0) + 1

    def add_journal_entry(self, debit, credit, amount, desc, agent="Accounting-Agent"):
        """Perform a local double-entry bookkeeping record."""
        store = self._load()
        store["ledger"].append({
            "id": self._next_id(store["ledger"]),
            "timestamp": datetime.now().isoformat(),
            "account_debit": debit,
            "account_credit": credit,
            "amount": float(amount),
            "description": desc,
            "agent_id": agent
        })
        self._save(store)
        return f"Logged: {amount} from {credit} to {debit}"

    def get_financial_summary(self):
        """Generate a local summary of ledger totals by debit account."""
        store = self._load()
        if not store["ledger"]:
            return "No transactions recorded."

        totals = {}
        for row in store["ledger"]:
            account = row["account_debit"]
            totals[account] = totals.get(account, 0) + float(row["amount"])

        return "\n".join(f"{account}: {amount:.2f}" for account, amount in sorted(totals.items()))

    def execute_trade_action(self, symbol, side, price, qty):
        """Simulate a trade execution with a local compliance check."""
        total = float(qty) * float(price)
        if total > 10000:
            return "ERROR: Compliance check rejected trade. Trade size exceeds local risk limits."

        store = self._load()
        store["trades"].append({
            "id": self._next_id(store["trades"]),
            "timestamp": datetime.now().isoformat(),
            "symbol": symbol.upper(),
            "side": side.upper(),
            "price": float(price),
            "quantity": float(qty),
            "outcome": "EXECUTED"
        })
        self._save(store)

        self.add_journal_entry(
            "Assets:Securities",
            "Assets:Cash",
            total,
            f"Trade of {qty} {symbol.upper()}",
            "Quant-Agent"
        )

        return f"Successfully recorded {side.upper()} of {qty} units of {symbol.upper()} at ${price}"


TOOLS = IFATools()

TOOL_REGISTRY = {
    "add_journal_entry": TOOLS.add_journal_entry,
    "get_summary": TOOLS.get_financial_summary,
    "execute_trade": TOOLS.execute_trade_action
}
