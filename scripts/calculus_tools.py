import numpy as np
import matplotlib.pyplot as plt
import sympy as sp


def _parse_expr(expr_str: str, var: str = "x"):
    symbol = sp.symbols(var)
    namespace = {
        var: symbol,
        "e": sp.E,
        "pi": sp.pi,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "exp": sp.exp,
        "log": sp.log,
        "sqrt": sp.sqrt,
    }
    return sp.sympify(expr_str, locals=namespace), symbol


def differentiate(expr_str, var="x"):
    expr, symbol = _parse_expr(expr_str, var)
    return str(sp.diff(expr, symbol))


def integrate_def(expr_str, var, a, b):
    expr, symbol = _parse_expr(expr_str, var)
    result = sp.integrate(expr, (symbol, a, b))
    return float(result.evalf())


def plot_derivative(expr_str):
    expr, x = _parse_expr(expr_str, "x")
    derivative = sp.diff(expr, x)
    f = sp.lambdify(x, expr, modules=["numpy"])
    df = sp.lambdify(x, derivative, modules=["numpy"])

    values = np.linspace(-5, 5, 500)
    y = f(values)
    dy = df(values)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"Function and derivative: {expr_str}")

    axes[0].plot(values, y, label=f"f(x) = {expr_str}", color="tab:blue")
    axes[0].set_title("Original function")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("f(x)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(values, dy, label=f"f'(x) = {derivative}", color="tab:orange")
    axes[1].set_title("Derivative")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("f'(x)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def main():
    examples = ["x**3 - 4*x + 2", "sin(x)*cos(x)", "e**x / (1 + x**2)"]

    for expr in examples:
        derivative = differentiate(expr)
        integral = integrate_def(expr, "x", 0, 1)
        print(f"Expression: {expr}")
        print(f"Derivative: {derivative}")
        print(f"Definite integral on [0, 1]: {integral:.6f}")
        print()

    plot_derivative(examples[0])


if __name__ == "__main__":
    main()
