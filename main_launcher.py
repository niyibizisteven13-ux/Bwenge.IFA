from action.logger import log_decision
from scripts.data_bridge import get_business_context
from scripts.inference_local import ask_ifa, get_real_context
from scripts.trend_check import analyze_market_history


def ask_main(user_input):
    market = get_real_context()
    business = get_business_context()
    trend = analyze_market_history()
    answer = ask_ifa(user_input)
    context = {
        "market_context": market,
        "business_context": business,
        "trend_context": trend,
    }
    combined_response = "\n".join([
        answer,
        "",
        f"Market context: {market}",
        f"Business context: {business}",
        f"Trend context: {trend}",
    ])
    log_decision(user_input=user_input, brain_output=answer, context=context)
    return combined_response


def main():
    print("IFA main launcher active. Type 'exit' to quit.")
    while True:
        user_input = input("IFA> ").strip()
        if user_input.lower() == "exit":
            break
        print(ask_main(user_input))


if __name__ == "__main__":
    main()
