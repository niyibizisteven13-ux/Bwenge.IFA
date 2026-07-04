import numpy as np
import matplotlib.pyplot as plt


KEY_ANGLES = [
    (0, "0"),
    (np.pi / 6, "pi/6"),
    (np.pi / 4, "pi/4"),
    (np.pi / 3, "pi/3"),
    (np.pi / 2, "pi/2"),
    (np.pi, "pi"),
]


def add_key_angle_guides(ax, y_top):
    for angle, label in KEY_ANGLES:
        for signed_angle in {-angle, angle}:
            if -2 * np.pi <= signed_angle <= 2 * np.pi:
                display = label if signed_angle >= 0 else f"-{label}"
                ax.axvline(signed_angle, color="gray", linestyle="--", linewidth=0.8, alpha=0.55)
                ax.text(signed_angle, y_top, display, rotation=90, va="top", ha="right", fontsize=8)


def main():
    x = np.linspace(-2 * np.pi, 2 * np.pi, 2500)
    tan_y = np.clip(np.tan(x), -5, 5)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    fig.suptitle("Trigonometric Functions on [-2pi, 2pi]", fontsize=16, fontweight="bold")

    plots = [
        (axes[0], np.sin(x), "sin(x)", "Sine Function", "tab:blue", 1.15),
        (axes[1], np.cos(x), "cos(x)", "Cosine Function", "tab:green", 1.15),
        (axes[2], tan_y, "tan(x), clamped to [-5, 5]", "Tangent Function", "tab:red", 5.3),
    ]

    for ax, y, label, title, color, y_top in plots:
        ax.plot(x, y, color=color, linewidth=2, label=label)
        add_key_angle_guides(ax, y_top)
        ax.set_title(title)
        ax.set_ylabel("y")
        ax.legend(loc="upper right")
        ax.axhline(0, color="black", linewidth=0.8)

    axes[-1].set_xlabel("x radians")
    axes[-1].set_xticks(
        [-2 * np.pi, -np.pi, 0, np.pi, 2 * np.pi],
        ["-2pi", "-pi", "0", "pi", "2pi"],
    )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
