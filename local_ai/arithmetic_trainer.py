import random


def arithmetic_trainer(num_problems=10):
  operators = ["+", "-", "*", "/"]
  correct = 0
  wrong_answers = []

  for index in range(1, num_problems + 1):
    left = random.randint(1, 100)
    right = random.randint(1, 100)
    operator = random.choice(operators)

    if operator == "+":
      answer = left + right
    elif operator == "-":
      answer = left - right
    elif operator == "*":
      answer = left * right
    else:
      answer = left / right

    while True:
      user_input = input(f"Problem {index}: {left} {operator} {right} = ")
      try:
        user_answer = float(user_input)
        break
      except ValueError:
        print("Please enter a valid number.")

    if abs(user_answer - answer) < 1e-6:
      print("Correct!\n")
      correct += 1
    else:
      print(f"Incorrect. Correct answer: {answer}\n")
      wrong_answers.append({
        "problem": f"{left} {operator} {right}",
        "your_answer": user_answer,
        "correct_answer": answer
      })

  print(f"Final score: {correct}/{num_problems}")

  if wrong_answers:
    print("\nProblems to review:")
    for item in wrong_answers:
      print(
        f"{item['problem']} = {item['correct_answer']} "
        f"(you answered {item['your_answer']})"
      )


if __name__ == "__main__":
  while True:
    raw_count = input("How many problems? [10]: ").strip()
    if not raw_count:
      arithmetic_trainer()
      break
    try:
      problem_count = int(raw_count)
      if problem_count <= 0:
        print("Please enter a positive whole number.")
        continue
      arithmetic_trainer(problem_count)
      break
    except ValueError:
      print("Please enter a valid whole number.")
