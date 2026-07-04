function parseSide(side) {
  const compact = side.replace(/\s+/g, "");
  if (!compact) {
    throw new Error("Invalid equation: each side must contain at least one term.");
  }

  const terms = compact.match(/[+-]?[^+-]+/g);
  if (!terms) {
    throw new Error(`Invalid equation side: "${side}".`);
  }

  return terms.reduce((acc, term) => {
    if (term.includes("x")) {
      if (!/^[+-]?(?:\d+(?:\.\d+)?)?x$/.test(term)) {
        throw new Error(`Invalid x term: "${term}". Use formats like x, -x, 3x, or -2.5x.`);
      }

      const rawCoefficient = term.replace("x", "");
      const coefficient =
        rawCoefficient === "" || rawCoefficient === "+"
          ? 1
          : rawCoefficient === "-"
            ? -1
            : Number(rawCoefficient);

      if (!Number.isFinite(coefficient)) {
        throw new Error(`Invalid coefficient in term: "${term}".`);
      }

      return { coefficient: acc.coefficient + coefficient, constant: acc.constant };
    }

    if (!/^[+-]?\d+(?:\.\d+)?$/.test(term)) {
      throw new Error(`Invalid constant term: "${term}".`);
    }

    return { coefficient: acc.coefficient, constant: acc.constant + Number(term) };
  }, { coefficient: 0, constant: 0 });
}

export function algebraSolver(equation) {
  if (typeof equation !== "string") {
    throw new Error("Invalid input: equation must be a string.");
  }

  const parts = equation.split("=");
  if (parts.length !== 2) {
    throw new Error('Invalid equation: include exactly one "=" sign.');
  }

  const left = parseSide(parts[0]);
  const right = parseSide(parts[1]);
  const xCoefficient = left.coefficient - right.coefficient;
  const constant = right.constant - left.constant;

  if (xCoefficient === 0) {
    if (constant === 0) {
      throw new Error("Equation has infinitely many solutions.");
    }
    throw new Error("Equation has no solution.");
  }

  return constant / xCoefficient;
}

export default algebraSolver;
