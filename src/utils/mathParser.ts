import { evaluate } from "mathjs";

const USD_TO_RWF = 1300;
const EUR_TO_RWF = 1400;
const MATH_KEYWORD_PATTERN = /\b(?:solve|equation|power|squared|cubed|square root|sqrt|sin|cos|tan|sine|cosine|tangent|angle|angles|parallel|transversal|supplementary|corresponding|alternate|vertical|geometry|circle|radius|diameter|area|circumference|triangle|height|base|mean|median|mode|probability|coin|heads|tails|bag|red|blue|green|all|are|divided by|times|multiplied by|plus|minus|percent of|of|interest|payment|margin|split|save|convert)\b|% of|\^|\*\*|[=+\-*/]|\d[a-z]|[a-z]\d/i;

export type MathSolverResult = {
  problem: string;
  steps: string[];
  answer: string;
  kind: "arithmetic" | "linear-equation" | "finance" | "conversion" | "budget" | "geometry" | "statistics" | "probability" | "logic";
  text: string;
};

function cleanNumber(value: string) {
  return Number(value.replace(/,/g, ""));
}

function formatNumber(value: number, decimals = 2) {
  const rounded = Math.round(value * (10 ** decimals)) / (10 ** decimals);
  if (Number.isInteger(rounded)) return String(rounded);
  const fixed = rounded.toFixed(decimals);
  return decimals > 2 ? fixed.replace(/\.?0+$/, "") : fixed;
}

function formatPercent(value: number, decimals = 1) {
  return `${formatNumber(value, decimals)}%`;
}

function makeResult(problem: string, steps: string[], answer: string, kind: MathSolverResult["kind"]): MathSolverResult {
  return {
    problem,
    steps,
    answer,
    kind,
    text: [
      `Problem: ${problem}`,
      ...steps.map((step, index) => `Step ${index + 1}: ${step}`),
      `Answer: ${answer}`
    ].join("\n")
  };
}

function evaluateExpression(displayExpression: string, expression: string, decimals = 8) {
  try {
    const result = evaluate(expression);
    if (typeof result !== "number" || !Number.isFinite(result)) return null;
    return `${displayExpression} = ${formatNumber(result, decimals)}`;
  } catch {
    return null;
  }
}

function displayMathExpression(expression: string) {
  return expression
    .replace(/sqrt\(\s*(\d+(?:\.\d+)?)\s*\)/g, "sqrt($1)")
    .replace(/(\d+(?:\.\d+)?)\s*\*\s*0\.01\s*\*\s*(\d+(?:\.\d+)?)/g, "$1% of $2")
    .replace(/\*/g, "x")
    .replace(/\//g, "/")
    .replace(/\s+/g, " ")
    .trim();
}

function normalizeFullExpression(query: string) {
  return query
    .replace(/what is|what's|calculate|compute|please|answer|equals?|equal to/g, " ")
    .replace(/square root of\s+(\d+(?:\.\d+)?)/g, "sqrt($1)")
    .replace(/sqrt of\s+(\d+(?:\.\d+)?)/g, "sqrt($1)")
    .replace(/sqrt\s+(\d+(?:\.\d+)?)/g, "sqrt($1)")
    .replace(/% of|percent of/g, "* 0.01 *")
    .replace(/\*\*/g, "^")
    .replace(/to the power(?: of)?|power(?: of)?/g, "^")
    .replace(/squared/g, "^2")
    .replace(/cubed/g, "^3")
    .replace(/multiplied by|times/g, "*")
    .replace(/divided by|over/g, "/")
    .replace(/plus/g, "+")
    .replace(/minus/g, "-")
    .replace(/\bx\b/g, "*")
    .replace(/[^\d.+\-*/^()%\sqrst]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

type LinearSide = {
  coefficient: number;
  constant: number;
};

function parseLinearSide(side: string, variable: string): LinearSide {
  const compact = side.replace(/\s+/g, "");
  const terms = compact.match(/[+-]?[^+-]+/g);
  if (!terms) throw new Error("Invalid equation side.");

  return terms.reduce<LinearSide>((acc, term) => {
    if (term.includes(variable)) {
      if (!new RegExp(`^[+-]?(?:\\d+(?:\\.\\d+)?)?${variable}$`).test(term)) {
        throw new Error("Invalid variable term.");
      }
      const rawCoefficient = term.replace(variable, "");
      const coefficient =
        rawCoefficient === "" || rawCoefficient === "+"
          ? 1
          : rawCoefficient === "-"
            ? -1
            : Number(rawCoefficient);
      if (!Number.isFinite(coefficient)) throw new Error("Invalid coefficient.");
      return { coefficient: acc.coefficient + coefficient, constant: acc.constant };
    }

    if (!/^[+-]?\d+(?:\.\d+)?$/.test(term)) {
      throw new Error("Invalid constant term.");
    }
    return { coefficient: acc.coefficient, constant: acc.constant + Number(term) };
  }, { coefficient: 0, constant: 0 });
}

function signedTerm(value: number, variable = "") {
  if (value === 0) return "";
  const sign = value < 0 ? "-" : "+";
  const magnitude = Math.abs(value);
  const coefficient = variable && magnitude === 1 ? "" : formatNumber(magnitude, 8);
  return `${sign} ${coefficient}${variable}`.trim();
}

function formatLinearExpression(coefficient: number, constant: number, variable: string) {
  const parts = [signedTerm(coefficient, variable), signedTerm(constant)].filter(Boolean);
  if (!parts.length) return "0";
  return parts.join(" ").replace(/^\+ /, "");
}

function solveLinearEquation(query: string): MathSolverResult | null {
  if (!query.includes("=")) return null;
  if ((query.match(/=/g) ?? []).length !== 1) return null;
  if (!/^[\d.+\-=\sa-z]+$/.test(query)) return null;

  const variables = Array.from(new Set(query.match(/[a-z]/g) ?? []));
  if (variables.length !== 1) return null;
  const variable = variables[0];

  try {
    const [leftRaw, rightRaw] = query.split("=");
    const left = parseLinearSide(leftRaw, variable);
    const right = parseLinearSide(rightRaw, variable);
    const coefficient = left.coefficient - right.coefficient;
    const constant = right.constant - left.constant;
    if (coefficient === 0) return null;
    const solution = constant / coefficient;
    return makeResult(
      `${leftRaw.trim()} = ${rightRaw.trim()}`,
      [
        `Start with ${leftRaw.trim()} = ${rightRaw.trim()}.`,
        `Move variable terms to the left and constants to the right: ${formatLinearExpression(coefficient, 0, variable)} = ${formatNumber(constant, 8)}.`,
        `Divide both sides by ${formatNumber(coefficient, 8)}.`
      ],
      `${variable} = ${formatNumber(solution, 8)}`,
      "linear-equation"
    );
  } catch {
    return null;
  }
}

function solveTrig(query: string): MathSolverResult | null {
  const match = query.match(/\b(sin|sine|cos|cosine|tan|tangent)\b(?:\s+of)?\s*\(?\s*(-?\d+(?:\.\d+)?)\s*(?:degrees?|deg|°)?\s*\)?/i);
  if (!match) return null;

  const rawFunction = match[1].toLowerCase();
  const trigFunction = rawFunction.startsWith("sin") ? "sin" : rawFunction.startsWith("cos") ? "cos" : "tan";
  const degrees = cleanNumber(match[2]);
  const radians = degrees * Math.PI / 180;
  const expression = `${trigFunction}(${radians})`;

  try {
    const evaluated = evaluate(expression);
    if (typeof evaluated !== "number" || !Number.isFinite(evaluated)) return null;
    const answer = Math.abs(evaluated) < 1e-12 ? 0 : evaluated;
    return makeResult(
      `${trigFunction}(${formatNumber(degrees, 8)} degrees)`,
      [
        `Interpret the angle as ${formatNumber(degrees, 8)} degrees.`,
        `Convert degrees to radians: ${formatNumber(degrees, 8)} x pi / 180.`,
        `Evaluate ${trigFunction} at that angle.`
      ],
      formatNumber(answer, 8),
      "arithmetic"
    );
  } catch {
    return null;
  }
}

function solveParallelTransversal(query: string): MathSolverResult | null {
  if (!/\bparallel\b/i.test(query) || !/\btransversal\b/i.test(query) || !/\bangles?\b/i.test(query)) {
    return null;
  }

  const match = query.match(/(\d+(?:\.\d+)?)\s*(?:degrees?|deg|°)?/i);
  if (!match) return null;

  const givenAngle = cleanNumber(match[1]);
  if (!Number.isFinite(givenAngle) || givenAngle <= 0 || givenAngle >= 180) return null;

  const supplement = 180 - givenAngle;
  const given = formatNumber(givenAngle, 8);
  const other = formatNumber(supplement, 8);

  return makeResult(
    `Two parallel lines are cut by a transversal. One angle is ${given} degrees.`,
    [
      `The given angle is ${given} degrees.`,
      `Angles on a straight line are supplementary, so the adjacent angle is 180 - ${given} = ${other} degrees.`,
      "Vertical angles are equal, so the opposite angle at the same intersection is also equal.",
      "Corresponding angles are equal because the two lines are parallel.",
      `So the 8 angles split into four angles of ${given} degrees and four angles of ${other} degrees.`
    ],
    `Four angles are ${given} degrees and four angles are ${other} degrees.`,
    "geometry"
  );
}

function solveCircleMeasurement(query: string): MathSolverResult | null {
  if (!/\bcircle\b/i.test(query) || !/\bradius\b/i.test(query)) return null;

  const match = query.match(/radius\s+(?:is\s+)?(\d+(?:\.\d+)?)/i) || query.match(/radius\s+(\d+(?:\.\d+)?)/i);
  if (!match) return null;

  const radius = cleanNumber(match[1]);
  if (!Number.isFinite(radius) || radius <= 0) return null;

  const circumference = 2 * Math.PI * radius;
  const area = Math.PI * radius ** 2;
  const wantsArea = /\barea\b/i.test(query);
  const wantsCircumference = /\bcircumference\b/i.test(query);

  if (wantsArea && !wantsCircumference) {
    return makeResult(
      `A circle has radius ${formatNumber(radius, 8)}.`,
      [
        "Use the circle area formula: area = pi x r^2.",
        `Substitute r = ${formatNumber(radius, 8)}: area = pi x ${formatNumber(radius, 8)}^2.`,
        `Compute: area is about ${formatNumber(area, 2)}.`
      ],
      `Area is about ${formatNumber(area, 2)}`,
      "geometry"
    );
  }

  if (wantsCircumference && !wantsArea) {
    return makeResult(
      `A circle has radius ${formatNumber(radius, 8)}.`,
      [
        "Use the circumference formula: circumference = 2 x pi x r.",
        `Substitute r = ${formatNumber(radius, 8)}: circumference = 2 x pi x ${formatNumber(radius, 8)}.`,
        `Compute: circumference is about ${formatNumber(circumference, 2)}.`
      ],
      `Circumference is about ${formatNumber(circumference, 2)}`,
      "geometry"
    );
  }

  return makeResult(
    `A circle has radius ${formatNumber(radius, 8)}.`,
    [
      "Use circumference = 2 x pi x r.",
      `Circumference = 2 x pi x ${formatNumber(radius, 8)} = ${formatNumber(circumference, 2)}.`,
      "Use area = pi x r^2.",
      `Area = pi x ${formatNumber(radius, 8)}^2 = ${formatNumber(area, 2)}.`
    ],
    `Circumference is about ${formatNumber(circumference, 2)} and area is about ${formatNumber(area, 2)}`,
    "geometry"
  );
}

function solveTriangleArea(query: string): MathSolverResult | null {
  if (!/\btriangle\b/i.test(query) || !/\barea\b/i.test(query) || !/\bbase\b/i.test(query) || !/\bheight\b/i.test(query)) return null;

  const baseMatch = query.match(/base\s+(?:is\s+)?(\d+(?:\.\d+)?)/i);
  const heightMatch = query.match(/height\s+(?:is\s+)?(\d+(?:\.\d+)?)/i);
  if (!baseMatch || !heightMatch) return null;

  const base = cleanNumber(baseMatch[1]);
  const height = cleanNumber(heightMatch[1]);
  if (!Number.isFinite(base) || !Number.isFinite(height) || base <= 0 || height <= 0) return null;

  const area = 0.5 * base * height;
  return makeResult(
    `Triangle with base ${formatNumber(base, 8)} and height ${formatNumber(height, 8)}.`,
    [
      "Use the triangle area formula: area = 1/2 x base x height.",
      `Substitute the values: area = 1/2 x ${formatNumber(base, 8)} x ${formatNumber(height, 8)}.`,
      `Compute: area = ${formatNumber(area, 8)}.`
    ],
    `${formatNumber(area, 8)} square units`,
    "geometry"
  );
}

function extractNumberList(query: string) {
  return (query.match(/-?\d+(?:\.\d+)?/g) ?? []).map(cleanNumber).filter(Number.isFinite);
}

function solveStatistics(query: string): MathSolverResult | null {
  if (!/\b(mean|median|mode)\b/i.test(query)) return null;
  const values = extractNumberList(query);
  if (values.length < 2) return null;

  const sorted = [...values].sort((a, b) => a - b);
  const sum = values.reduce((total, value) => total + value, 0);
  const mean = sum / values.length;
  const middle = Math.floor(sorted.length / 2);
  const median = sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
  const frequencies = new Map<number, number>();
  for (const value of values) frequencies.set(value, (frequencies.get(value) ?? 0) + 1);
  const maxFrequency = Math.max(...frequencies.values());
  const modes = [...frequencies.entries()].filter(([, count]) => count === maxFrequency).map(([value]) => value);
  const modeText = maxFrequency > 1 ? modes.map(value => formatNumber(value, 8)).join(", ") : "no mode";

  const wantsMean = /\bmean\b/i.test(query);
  const wantsMedian = /\bmedian\b/i.test(query);
  const wantsMode = /\bmode\b/i.test(query);
  const answerParts = [
    wantsMean || (!wantsMedian && !wantsMode) ? `mean = ${formatNumber(mean, 8)}` : "",
    wantsMedian ? `median = ${formatNumber(median, 8)}` : "",
    wantsMode ? `mode = ${modeText}` : ""
  ].filter(Boolean);

  return makeResult(
    `Analyze ${values.map(value => formatNumber(value, 8)).join(", ")}.`,
    [
      `Add the values: ${values.map(value => formatNumber(value, 8)).join(" + ")} = ${formatNumber(sum, 8)}.`,
      `Divide by the count ${values.length} to get the mean: ${formatNumber(mean, 8)}.`,
      `Sort the values: ${sorted.map(value => formatNumber(value, 8)).join(", ")}; the median is ${formatNumber(median, 8)}.`,
      `Count repeated values; the mode is ${modeText}.`
    ],
    answerParts.length ? answerParts.join(", ") : `mean = ${formatNumber(mean, 8)}, median = ${formatNumber(median, 8)}, mode = ${modeText}`,
    "statistics"
  );
}

function solveProbability(query: string): MathSolverResult | null {
  const bagMatch = query.match(/(\d+)\s+red.*?(\d+)\s+blue(?:.*?(\d+)\s+green)?/i);
  if (bagMatch && /\bprobability\b/i.test(query) && /\bblue\b/i.test(query)) {
    const red = cleanNumber(bagMatch[1]);
    const blue = cleanNumber(bagMatch[2]);
    const green = bagMatch[3] ? cleanNumber(bagMatch[3]) : 0;
    const total = red + blue + green;
    if (total <= 0) return null;
    return makeResult(
      `A bag has ${red} red, ${blue} blue${green ? `, and ${green} green` : ""} balls.`,
      [
        `Count the total balls: ${red} + ${blue}${green ? ` + ${green}` : ""} = ${total}.`,
        `The favorable outcomes are the ${blue} blue balls.`,
        `Probability = favorable / total = ${blue} / ${total}.`,
        `As a percentage, this is ${formatPercent((blue / total) * 100, 2)}.`
      ],
      `${blue}/${total}, or ${formatPercent((blue / total) * 100, 2)}`,
      "probability"
    );
  }

  const coinMatch = query.match(/exactly\s+(\d+)\s+heads?\s+in\s+(\d+)\s+(?:fair\s+)?coin\s+flips?/i);
  if (coinMatch) {
    const heads = cleanNumber(coinMatch[1]);
    const flips = cleanNumber(coinMatch[2]);
    if (!Number.isInteger(heads) || !Number.isInteger(flips) || heads < 0 || flips < 1 || heads > flips) return null;
    const combinations = factorial(flips) / (factorial(heads) * factorial(flips - heads));
    const denominator = 2 ** flips;
    const probability = combinations / denominator;
    return makeResult(
      `Exactly ${heads} heads in ${flips} fair coin flips.`,
      [
        "Use the binomial probability rule.",
        `Count the successful arrangements: C(${flips}, ${heads}) = ${combinations}.`,
        `Each sequence has probability (1/2)^${flips} = 1/${denominator}.`,
        `Multiply: ${combinations}/${denominator} = ${formatNumber(probability, 8)}.`
      ],
      `${formatNumber(probability, 8)}`,
      "probability"
    );
  }

  return null;
}

function factorial(value: number) {
  let result = 1;
  for (let index = 2; index <= value; index += 1) result *= index;
  return result;
}

function solveSyllogism(query: string): MathSolverResult | null {
  const match = query.match(/all\s+([a-z]+)\s+are\s+([a-z]+).*?all\s+([a-z]+)\s+are\s+\1.*?are\s+all\s+\3\s+\2/i);
  if (!match) return null;

  const broader = match[2];
  const narrower = match[3];
  const middle = match[1];

  return makeResult(
    `All ${middle} are ${broader}. All ${narrower} are ${middle}. Are all ${narrower} ${broader}?`,
    [
      `The first statement places every ${middle} inside the group ${broader}.`,
      `The second statement places every ${narrower} inside the group ${middle}.`,
      `Anything inside ${narrower} is therefore inside ${middle}, and anything inside ${middle} is inside ${broader}.`,
      "This is valid transitive reasoning."
    ],
    `Yes, all ${narrower} are ${broader}.`,
    "logic"
  );
}

export function looksLikeMathQuestion(input: string) {
  const query = String(input || "").toLowerCase().replace(/,/g, "").trim();
  if (!query) return false;
  if (MATH_KEYWORD_PATTERN.test(query) && /\d/.test(query)) return true;
  return /^[\d.+\-*/^()%=\sa-z]+$/.test(query) &&
    (query.includes("=") || /\d\s*[+\-*/^]\s*\d/.test(query) || /\d[a-z]|[a-z]\d/.test(query));
}

function textToStructuredResult(input: string, text: string): MathSolverResult {
  const answerMatch = text.match(/^(.*?)\s=\s(.+)$/s);
  if (answerMatch) {
    return makeResult(
      input.trim(),
      [
        `Normalize the expression as ${answerMatch[1].trim()}.`,
        "Evaluate the full expression once using the math engine."
      ],
      answerMatch[2].trim(),
      "arithmetic"
    );
  }

  return makeResult(
    input.trim(),
    ["Identify the matching deterministic math rule.", "Apply the rule and compute the result."],
    text.trim(),
    /rwf|usd|eur/i.test(text) ? "conversion" : /interest|payment|margin/i.test(text) ? "finance" : /save|split/i.test(text) ? "budget" : "arithmetic"
  );
}

export function parseMathQuestion(input: string) {
  const query = input.toLowerCase().replace(/,/g, "").replace(/^solve\s+for\s+[a-z]\s*:\s*/i, "").trim();
  const hasMathKeyword = looksLikeMathQuestion(query);
  const hasSymbolicMath = /\d\s*(?:[+\-*/^]|\*\*)\s*\d/.test(query);

  const linearEquation = solveLinearEquation(query);
  if (linearEquation) return linearEquation.text;

  const trig = solveTrig(query);
  if (trig) return trig.text;

  const parallelTransversal = solveParallelTransversal(query);
  if (parallelTransversal) return parallelTransversal.text;

  const circleMeasurement = solveCircleMeasurement(query);
  if (circleMeasurement) return circleMeasurement.text;

  const triangleArea = solveTriangleArea(query);
  if (triangleArea) return triangleArea.text;

  const statistics = solveStatistics(query);
  if (statistics) return statistics.text;

  const probability = solveProbability(query);
  if (probability) return probability.text;

  const syllogism = solveSyllogism(query);
  if (syllogism) return syllogism.text;

  let match = query.match(/simple interest on (\d+(?:\.\d+)?)(?:\s*(?:rwf|usd|eur))?\s+at\s+(\d+(?:\.\d+)?)% for (\d+(?:\.\d+)?) years?/i);
  if (match) {
    const principal = cleanNumber(match[1]);
    const rate = cleanNumber(match[2]) / 100;
    const years = cleanNumber(match[3]);
    return evaluateExpression(`simple interest on ${principal} at ${match[2]}% for ${years} years`, `${principal} * ${rate} * ${years}`);
  }

  match = query.match(/compound interest on (\d+(?:\.\d+)?)(?:\s*(?:rwf|usd|eur))?\s+at\s+(\d+(?:\.\d+)?)% for (\d+(?:\.\d+)?) years?/i);
  if (match) {
    const principal = cleanNumber(match[1]);
    const rate = cleanNumber(match[2]) / 100;
    const years = cleanNumber(match[3]);
    return evaluateExpression(`compound interest on ${principal} at ${match[2]}% for ${years} years`, `${principal} * (1 + ${rate}) ^ ${years}`, 2);
  }

  match = query.match(/monthly payment on (\d+(?:\.\d+)?)(?:\s*(?:rwf|usd|eur))?\s+loan at (\d+(?:\.\d+)?)% for (\d+(?:\.\d+)?) months?/i);
  if (match) {
    const principal = cleanNumber(match[1]);
    const monthlyRate = cleanNumber(match[2]) / 100 / 12;
    const months = cleanNumber(match[3]);
    const expression = `${principal} * ${monthlyRate} * (1 + ${monthlyRate}) ^ ${months} / ((1 + ${monthlyRate}) ^ ${months} - 1)`;
    return evaluateExpression(`monthly payment on ${principal} loan at ${match[2]}% for ${months} months`, expression, 2);
  }

  match = query.match(/profit margin if i buy at (\d+(?:\.\d+)?) and sell at (\d+(?:\.\d+)?)/i);
  if (match) {
    const buy = cleanNumber(match[1]);
    const sell = cleanNumber(match[2]);
    const margin = ((sell - buy) / sell) * 100;
    return `profit margin if I buy at ${buy} and sell at ${sell} = ${formatPercent(margin)}`;
  }

  match = query.match(/(\d+(?:\.\d+)?)\s+is\s+what\s+percent\s+of\s+(\d+(?:\.\d+)?)/i);
  if (match) {
    const left = cleanNumber(match[1]);
    const right = cleanNumber(match[2]);
    return `${left} is what percent of ${right} = ${formatPercent((left / right) * 100)}`;
  }

  match = query.match(/increase\s+(\d+(?:\.\d+)?)\s+by\s+(\d+(?:\.\d+)?)%/i);
  if (match) {
    return evaluateExpression(`increase ${match[1]} by ${match[2]}%`, `${match[1]} * (1 + ${match[2]} / 100)`);
  }

  match = query.match(/decrease\s+(\d+(?:\.\d+)?)\s+by\s+(\d+(?:\.\d+)?)%/i);
  if (match) {
    return evaluateExpression(`decrease ${match[1]} by ${match[2]}%`, `${match[1]} * (1 - ${match[2]} / 100)`);
  }

  match = query.match(/(\d+(?:\.\d+)?)\s+usd\s+to\s+rwf/i);
  if (match) {
    const amount = cleanNumber(match[1]);
    return `${amount} USD to RWF = ${formatNumber(amount * USD_TO_RWF, 0)} RWF (using fixed rate 1 USD = ${USD_TO_RWF} RWF)`;
  }

  match = query.match(/convert\s+(\d+(?:\.\d+)?)\s+eur\s+to\s+rwf/i);
  if (match) {
    const amount = cleanNumber(match[1]);
    return `${amount} EUR to RWF = ${formatNumber(amount * EUR_TO_RWF, 0)} RWF (using fixed rate 1 EUR = ${EUR_TO_RWF} RWF)`;
  }

  match = query.match(/(?:if i save|save)\s+(\d+(?:\.\d+)?)\s+rwf\s+monthly\s+for\s+(\d+(?:\.\d+)?)\s+years?/i);
  if (match) {
    const monthly = cleanNumber(match[1]);
    const years = cleanNumber(match[2]);
    return evaluateExpression(`save ${monthly} RWF monthly for ${years} years`, `${monthly} * 12 * ${years}`);
  }

  match = query.match(/split\s+(\d+(?:\.\d+)?)\s+equally\s+between\s+(\d+(?:\.\d+)?)\s+people/i);
  if (match) {
    const total = cleanNumber(match[1]);
    const people = cleanNumber(match[2]);
    try {
      const each = evaluate(`${total} / ${people}`);
      if (typeof each !== "number" || !Number.isFinite(each)) return null;
      return `split ${total} equally between ${people} people = ${formatNumber(each)} each`;
    } catch {
      return null;
    }
  }

  if (!hasMathKeyword && !hasSymbolicMath) return null;

  const normalized = normalizeFullExpression(query);
  if (!/[+\-*/^]|sqrt/.test(normalized) || !/\d/.test(normalized)) return null;
  if (!/^[\d.+\-*/^()%\sqrst]+$/.test(normalized)) return null;

  return evaluateExpression(displayMathExpression(normalized), normalized);
}

export function parseMathQuestionStructured(input: string): MathSolverResult | null {
  const query = input.toLowerCase().replace(/,/g, "").replace(/^solve\s+for\s+[a-z]\s*:\s*/i, "").trim();
  const linearEquation = solveLinearEquation(query);
  if (linearEquation) return linearEquation;

  const trig = solveTrig(query);
  if (trig) return trig;

  const parallelTransversal = solveParallelTransversal(query);
  if (parallelTransversal) return parallelTransversal;

  const circleMeasurement = solveCircleMeasurement(query);
  if (circleMeasurement) return circleMeasurement;

  const triangleArea = solveTriangleArea(query);
  if (triangleArea) return triangleArea;

  const statistics = solveStatistics(query);
  if (statistics) return statistics;

  const probability = solveProbability(query);
  if (probability) return probability;

  const syllogism = solveSyllogism(query);
  if (syllogism) return syllogism;

  const answer = parseMathQuestion(input);
  if (!answer) return null;
  return textToStructuredResult(input, answer);
}
