from inference_local import ask_ifa


STRESS_TESTS = [
    ("How do I handle an RSI of 80 for BTC?", "overbought"),
    ("What is the Golden Cross?", "9-EMA"),
    ("Where is BTC support in May 2026?", "72,500"),
    ("How much capital should I risk per trade?", "1-2%"),
    ("What is the 200-day EMA used for?", "macro"),
]


def run_stress_test():
    print("STARTING IFA BRAIN STRESS TEST")
    print("-" * 50)
    passed = 0

    for question, keyword in STRESS_TESTS:
        response = ask_ifa(question)
        print(f"Testing: {question}")
        if keyword.lower() in response.lower():
            print(f"PASS: Found '{keyword}' in response.")
            passed += 1
        else:
            print(f"FAIL: Did not mention '{keyword}'.")
            print(f"Model said: {response}")

    print("-" * 50)
    score = (passed / len(STRESS_TESTS)) * 100
    print(f"FINAL SCORE: {score}%")

    if score < 80:
        print("RECOMMENDATION: Add more quant examples and run training again.")
    else:
        print("BRAIN READY: Your local IFA model is responding with quant logic.")


if __name__ == "__main__":
    run_stress_test()
