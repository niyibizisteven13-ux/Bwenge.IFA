import { algebraSolver } from "./algebraSolver.js";

describe("algebraSolver", () => {
  test("solves ax + b = c", () => {
    expect(algebraSolver("3x + 5 = 20")).toBe(5);
  });

  test("solves variables on both sides", () => {
    expect(algebraSolver("2x + 1 = x - 4")).toBe(-5);
  });

  test("solves when x is on the right side", () => {
    expect(algebraSolver("10 = 2x + 4")).toBe(3);
  });

  test("solves implicit negative coefficient", () => {
    expect(algebraSolver("-x + 4 = 10")).toBe(-6);
  });

  test("solves decimal coefficients and constants", () => {
    expect(algebraSolver("0.5x - 1.5 = 2")).toBe(7);
  });

  test("throws for invalid input without equals sign", () => {
    expect(() => algebraSolver("3x + 5")).toThrow(/exactly one/);
  });

  test("throws for equations with no solution", () => {
    expect(() => algebraSolver("x + 1 = x + 2")).toThrow(/no solution/);
  });
});
