import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import CheckButtons, Slider


VERTICES = 50
theta = np.linspace(0, 2 * np.pi, VERTICES, endpoint=False)


def circle_points():
    return np.cos(theta), np.sin(theta)


def torus_cross_section_points():
    major_radius = 1.2
    minor_radius = 0.35
    radial = major_radius + minor_radius * np.cos(theta)
    return radial * np.cos(theta), minor_radius * np.sin(theta)


def deform(x, y, stretch_x, stretch_y, twist):
    radius = np.sqrt(x ** 2 + y ** 2)
    angle = np.arctan2(y, x) + twist * radius
    twisted_x = radius * np.cos(angle)
    twisted_y = radius * np.sin(angle)
    return stretch_x * twisted_x, stretch_y * twisted_y


def main():
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8, 8))
    plt.subplots_adjust(left=0.15, bottom=0.32)

    use_torus = [False]
    base_x, base_y = circle_points()
    deformed_x, deformed_y = deform(base_x, base_y, 1.0, 1.0, 0.0)
    line, = ax.plot(deformed_x, deformed_y, "o-", lw=2, label="mesh boundary")

    ax.set_aspect("equal")
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.set_title("Continuous deformation demo")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="upper right")

    note = ax.text(
        0.02,
        0.02,
        "Stretching and twisting are topological deformations: no cutting or gluing.",
        transform=ax.transAxes,
        fontsize=9,
        va="bottom",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.8},
    )

    stretch_x_ax = fig.add_axes([0.18, 0.22, 0.65, 0.03])
    stretch_y_ax = fig.add_axes([0.18, 0.16, 0.65, 0.03])
    twist_ax = fig.add_axes([0.18, 0.10, 0.65, 0.03])
    check_ax = fig.add_axes([0.18, 0.03, 0.28, 0.05])

    stretch_x_slider = Slider(stretch_x_ax, "Stretch X", 0.2, 2.5, valinit=1.0)
    stretch_y_slider = Slider(stretch_y_ax, "Stretch Y", 0.2, 2.5, valinit=1.0)
    twist_slider = Slider(twist_ax, "Twist", -4.0, 4.0, valinit=0.0)
    check = CheckButtons(check_ax, ["Torus cross-section"], [False])

    def update(_=None):
        if use_torus[0]:
            x, y = torus_cross_section_points()
            note.set_text(
                "This toggles to a different curve model. The slider motion is continuous, "
                "but switching models is not itself a deformation."
            )
        else:
            x, y = circle_points()
            note.set_text("Stretching and twisting are topological deformations: no cutting or gluing.")

        new_x, new_y = deform(x, y, stretch_x_slider.val, stretch_y_slider.val, twist_slider.val)
        line.set_data(new_x, new_y)
        fig.canvas.draw_idle()

    def toggle(_):
        use_torus[0] = not use_torus[0]
        update()

    stretch_x_slider.on_changed(update)
    stretch_y_slider.on_changed(update)
    twist_slider.on_changed(update)
    check.on_clicked(toggle)

    update()
    plt.show()


if __name__ == "__main__":
    main()
