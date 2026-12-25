import sys
import numpy as np
import matplotlib.pyplot as plt

import paths as P
import ksp_graphs as ksp
import model_ascent as M


# Загрузка телеметрии и выделение участка выведения.
data_path = sys.argv[1] if len(sys.argv) > 1 else str(P.DATA_FILE)
a = ksp.ascent_part(ksp.load_clean(data_path))
t_max = a.t.iloc[-1]


model_rotation = M.simulate(rotation=True)

# Общие стили линий.
styles = {
    "ksp": dict(color="black", linewidth=2),
    "rotation": dict(color="tab:red"),
}
labels = {
    "ksp": "KSP",
    "rotation": "Модель",
}


def make_plot(ksp_values, model_column, title, ylabel, scale, filename):
    """Строит и сохраняет один график зависимости параметра от времени."""
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        a.t,
        ksp_values / scale,
        label=labels["ksp"],
        **styles["ksp"],
    )

    part = model_rotation[model_rotation.t <= t_max]

    ax.plot(
    part.t,
    part[model_column] / scale,
    label=labels["rotation"],
    **styles["rotation"],
        )


    ax.set_title(title)
    ax.set_xlabel("Время, с")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    output_path = P.graph(filename)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print("Сохранён график:", output_path)


# 1. Скорость от времени.
make_plot(
    a.orbital_speed_ms.to_numpy(),
    "v_inertial",
    "Скорость от времени",
    "Скорость, км/с",
    1e3,
    "speed_vs_time.png",
)

# 2. Масса от времени.
make_plot(
    a.mass_kg.to_numpy(),
    "mass",
    "Масса от времени",
    "Масса, т",
    1e3,
    "mass_vs_time.png",
)

# 3. Высота от времени.
make_plot(
    a.mean_altitude_m.to_numpy(),
    "h",
    "Высота от времени",
    "Высота, км",
    1e3,
    "height_vs_time.png",
)
