import csv


def get_business_context(file_path="my_finances.csv"):
    try:
        with open(file_path, newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            return "No local business data found."

        latest = rows[-1]
        balance = float(latest["balance"])
        expenses = float(latest["expenses"])
        runway = balance / expenses
        return f"Current Cash: ${balance:.2f}, Monthly Spend: ${expenses:.2f}. Runway is {runway:.1f} months."
    except Exception:
        return "No local business data found."


if __name__ == "__main__":
    print(get_business_context())
