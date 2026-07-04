import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEDGER_PATH = ROOT / "ifa_data.json"
DEFAULT_PRICE_PATH = ROOT / "data" / "local_market.json"
DEFAULT_CONFIG_PATH = ROOT / "config_tools.json"


class IFAContextLoader:
    def __init__(
        self,
        ledger_path: Path = DEFAULT_LEDGER_PATH,
        price_path: Path = DEFAULT_PRICE_PATH,
        config_path: Path = DEFAULT_CONFIG_PATH,
    ) -> None:
        self.ledger_path = ledger_path
        self.price_path = price_path
        self.config_path = config_path

    def get_latest_context(self, ledger_limit: int = 10, trade_limit: int = 10) -> str:
        store = self._read_json(self.ledger_path, {})
        prices = self._read_json(self.price_path, {})
        config = self._read_json(self.config_path, {})

        ledger = list(reversed(store.get("ledger", [])[-ledger_limit:]))
        trades = list(reversed(store.get("trades", [])[-trade_limit:]))
        ledger_lines = [self._format_ledger(row) for row in ledger] or ["- none"]
        trade_lines = [self._format_trade(row) for row in trades] or ["- none"]

        return "\n".join([
            f"SYSTEM: {config.get('systemInstruction', 'You are the IFA Quant Agent.')}",
            f"CURRENT_PRICES: {json.dumps(prices, sort_keys=True)}",
            "RECENT_LEDGER:",
            *ledger_lines,
            "RECENT_TRADES:",
            *trade_lines,
        ])

    def _read_json(self, path: Path, fallback):
        if not path.exists():
            return fallback
        return json.loads(path.read_text(encoding="utf-8"))

    def _format_ledger(self, row: dict) -> str:
        amount = float(row.get("amount", 0))
        return (
            f"- {row.get('timestamp', 'unknown')}: {row.get('description', '')} | "
            f"{row.get('account_debit', '?')} <- {row.get('account_credit', '?')} | "
            f"{amount:.2f}"
        )

    def _format_trade(self, row: dict) -> str:
        price = float(row.get("price", 0))
        qty = float(row.get("quantity", 0))
        return (
            f"- {row.get('timestamp', 'unknown')}: {row.get('side', '?')} "
            f"{qty:g} {row.get('symbol', '?')} @ {price:.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Dump the latest IFA runtime context packet.")
    parser.add_argument("--ledger-limit", type=int, default=10)
    parser.add_argument("--trade-limit", type=int, default=10)
    args = parser.parse_args()
    print(IFAContextLoader().get_latest_context(args.ledger_limit, args.trade_limit))


if __name__ == "__main__":
    main()
