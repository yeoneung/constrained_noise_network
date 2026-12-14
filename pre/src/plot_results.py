"""Draw Figures 1, 4, 5 and 7."""

from collections import defaultdict
import csv
import json
from paths import INPUT, FIGURES

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from scipy.stats import norm

from fixed_graph_contacts import parallel_path_network
from wall_response import contact_response

FIXED_CDF = INPUT / "fixed_graph_cdf.csv"
FIXED_SUMMARY = INPUT / "fixed_graph_contacts.json"
SPATIAL = INPUT / "spatial.npz"
INK = "#202631"
BLUE = "#0072B2"
GREEN = "#008261"
ORANGE = "#B64A0E"

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "axes.titleweight": "semibold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.fontsize": 7.5,
        "pdf.fonttype": 42,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
    }
)


def columns(filename, group_column):
    data = defaultdict(list)
    with (INPUT / filename).open(newline="", encoding="utf-8") as src:
        for row in csv.DictReader(src):
            data[float(row[group_column])].append({key: float(value) for key, value in row.items()})
    return {
        group: {k: np.array([row[k] for row in rows]) for k in rows[0]}
        for group, rows in data.items()
    }


def plot_transitions():
    activation = columns("activation_moments.csv", "epsilon")
    neutral = columns("neutral_mixture.csv", "beta")
    fig, (energy, variance, mixture) = plt.subplots(
        1, 3, figsize=(7.55, 2.85), layout="constrained"
    )
    reference = activation[min(activation)]
    series = [
        (0.12, ORANGE, (0, (4, 1.5))),
        (0.03, GREEN, (0, (3, 1.5))),
        (0.0075, BLUE, (0, (1.2, 1.5))),
    ]
    for ax, field in ((energy, "energy"), (variance, "position_variance")):
        ax.axvline(0, color="#979FAB", lw=0.75, linestyle=":")
        ax.plot(reference["z"], reference[f"limit_{field}"], color=INK, lw=1.8, label="Limit")
        for eps, color, pattern in series:
            values = activation[eps]
            ax.plot(
                values["z"],
                values[field],
                color=color,
                lw=1.35,
                linestyle=pattern,
                label=rf"$\varepsilon={eps:g}$",
            )
        ax.set(xlabel=r"Scaled wall position $z$", xlim=(-4, 5), xticks=(-4, -2, 0, 2, 4))
    energy.axhline(5, color="#AAB0B8", lw=0.7, linestyle="--", zorder=0)
    energy.axhline(6, color="#AAB0B8", lw=0.7, linestyle="--", zorder=0)
    energy.set_title("(a) Normalized excess energy", loc="left")
    energy.set_ylabel(r"$\mathbb{E}\,Q^{\mathrm{ex}}$")
    variance.set_title("(b) Free-node variance", loc="left")
    variance.set_ylabel(r"$2\,\mathrm{Var}(X_2)/\varepsilon^2$")
    variance.set_ylim(-0.02, 1.08)

    for beta, color in [(0.0, BLUE), (0.75, ORANGE)]:
        values = neutral[beta]
        mixture.plot(
            values["rho"], values["limit_energy"], color=color, lw=1.6, label=rf"$\beta={beta:g}$"
        )
        mixture.plot(
            values["rho"][::10],
            values["energy"][::10],
            "o",
            ms=3.2,
            markerfacecolor="white",
            markeredgewidth=0.9,
            color=color,
        )
    mixture.axhline(2, color="#AAB0B8", lw=0.7, linestyle="--", zorder=0)
    mixture.set_title("(c) Two neutral directions", loc="left")
    mixture.set(
        xlabel=r"Scaled offset $\rho=a/\varepsilon$",
        ylabel=r"$\mathbb{E}\,[2H(X)/\varepsilon^2]$",
        xlim=(-0.06, 4.05),
        xticks=(0, 1, 2, 3, 4),
    )
    mixture.legend(loc="upper right", frameon=False)
    handles, labels = energy.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(FIGURES / "fig07_geometry.pdf")
    plt.close(fig)


def plot_spatial():
    with np.load(SPATIAL) as data:
        resistance = data["R"]
        potential = data["h"]
        positions = data["pos"]
        edges = data["edges"]
        u, v = int(data["u"]), int(data["v"])
        i, j = np.triu_indices(len(potential), k=1)
        response = (potential[i] - potential[j]) ** 2
        raw = [(data[f"raw_mean_{z}"] - resistance)[i, j] for z in (0.0, 1.0)]
        variance = [(data[f"cen_mean_{z}"] - resistance)[i, j] for z in (0.0, 1.0)]

    fig, (network, scatter) = plt.subplots(
        1, 2, figsize=(7.2, 3.25), layout="constrained", gridspec_kw={"width_ratios": (1, 1.15)}
    )
    edge_sizes = (potential[edges[:, 0]] - potential[edges[:, 1]]) ** 2
    scale = edge_sizes / edge_sizes.max()
    network.add_collection(
        LineCollection(
            positions[edges],
            linewidths=0.45 + 2.7 * scale,
            colors=plt.cm.Greys(0.23 + 0.63 * scale),
        )
    )
    peak = np.abs(potential).max()
    dots = network.scatter(
        *positions.T,
        c=potential,
        vmin=-peak,
        vmax=peak,
        cmap="RdBu_r",
        s=31,
        ec="white",
        lw=0.48,
        zorder=2,
    )
    for index, marker, label in [(u, "^", "$u$"), (v, "v", "$v$")]:
        network.scatter(*positions[index], marker=marker, s=90, ec=INK, fc="none", lw=0.9, zorder=3)
        network.annotate(label, positions[index], xytext=(7, 3), textcoords="offset points")
    network.margins(0.13)
    network.set_aspect("equal")
    network.set_axis_off()
    network.set_title("(a) Contact field on the graph", loc="left")
    cb = fig.colorbar(dots, ax=network, orientation="horizontal", fraction=0.067, shrink=0.84)
    cb.set_label(r"Potential $h_i$")
    cb.outline.set_linewidth(0.5)

    axis = np.array([0.0, 1.045 * response.max()])
    scatter.axhline(0, color="#A4ABB4", lw=0.7)
    for z, color, shape, raw_values, variance_values in zip(
        (0.0, 1.0), (BLUE, ORANGE), ("o", "s"), raw, variance
    ):
        area = norm.pdf(z) - z * norm.sf(z)
        psi, mu = norm.pdf(z) / area, norm.sf(z) / area
        scatter.plot(axis, psi * axis, color=color, lw=1.0)
        scatter.plot(axis, (psi - mu**2) * axis, color=color, lw=1.0, linestyle="--")
        scatter.plot(
            response,
            raw_values,
            shape,
            color=color,
            ms=2.3,
            mew=0,
            alpha=0.66,
            label=rf"Mean square, $z={z:g}$",
        )
        scatter.plot(
            response,
            variance_values,
            shape,
            markeredgecolor=color,
            markerfacecolor="none",
            markeredgewidth=0.6,
            ms=2.6,
            alpha=0.78,
            label=rf"Variance, $z={z:g}$",
        )
    scatter.set(
        xlim=(-0.01, axis[-1]),
        xlabel=r"Squared field difference $(h_i-h_j)^2$",
        ylabel=r"Change from $R_{ij}$",
    )
    scatter.set_title("(b) Response of all 780 pairs", loc="left")
    scatter.legend(loc="upper left", frameon=False, labelspacing=0.3, handletextpad=0.4)
    fig.savefig(FIGURES / "fig05_spatial.pdf")
    plt.close(fig)


def plot_fixed_graph_contacts():
    network = parallel_path_network(2)
    with FIXED_SUMMARY.open(encoding="utf-8") as f:
        records = {row["location"]: row for row in json.load(f)["cases"] if row["z"] == 0}
    curves = defaultdict(list)
    with FIXED_CDF.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            curves[row["location"], row["observable"]].append(
                [float(row[k]) for k in ("threshold", "cdf", "limit")]
            )

    fig, axes = plt.subplots(
        2, 2, figsize=(7.3, 4.6), layout="constrained", gridspec_kw={"height_ratios": (1.05, 1)}
    )
    positions = np.zeros((network.n, 2))
    positions[0] = (-0.66, 0)
    positions[1] = (1.21, 0)
    for side, path in zip((1, -1), network.paths):
        positions[list(path[1:-1])] = np.c_[
            [-0.21, 0.29, 0.77], side * np.array([0.51, 0.69, 0.51])
        ]
    positions[list(network.leaves)] = [[-1.36, 0.50], [-1.36, -0.50]]

    styles = {"paths": ("Cycle pair", BLUE, "o"), "leaves": ("Leaf pair", ORANGE, "s")}
    for ax, location, panel, annotation in [
        (axes[0, 0], "paths", "a", r"Peak share: $1/8$ on each of eight edges"),
        (axes[0, 1], "leaves", "b", r"Peak share: $1/2$ on each of two edges"),
    ]:
        label, color, _ = styles[location]
        shares = np.array(records[location]["theory_shares"])
        colors = [color if s > 1e-10 else "#C6CBD2" for s in shares]
        ax.add_collection(
            LineCollection(
                positions[network.edges],
                colors=colors,
                linewidths=np.where(shares > 1e-10, 1.1 + 10 * shares, 0.95),
                capstyle="round",
                zorder=1,
            )
        )
        ax.scatter(*positions.T, s=20, c="#465466", ec="white", lw=0.6, zorder=2)
        for marker, tag, node in zip(("^", "v"), ("$u$", "$v$"), network.contact_pairs[location]):
            ax.scatter(
                *positions[node], s=100, c=color, ec="white", lw=0.9, marker=marker, zorder=3
            )
            ax.annotate(
                tag,
                positions[node],
                xytext=(0, 9 if tag == "$u$" else -14),
                textcoords="offset points",
                ha="center",
                color=INK,
                fontsize=9,
            )
        ax.set(xlim=(-1.58, 1.43), ylim=(-0.96, 0.81), aspect="equal")
        ax.set_axis_off()
        ax.set_title(f"({panel}) {label} in the fixed graph", loc="left")
        ax.text(-1.54, -0.94, annotation, color=color, fontsize=8, ha="left", va="bottom")

    for ax, observable, title, axis_label, bounds in [
        (
            axes[1, 0],
            "contrast",
            "(c) Contact displacement",
            r"Normalized contact displacement $S_\varepsilon$",
            (0, 3.6),
        ),
        (
            axes[1, 1],
            "energy",
            "(d) Total interaction energy",
            r"Normalized energy $Q_\varepsilon$",
            (0, 26),
        ),
    ]:
        reference = np.array(curves["paths", observable])
        ax.plot(
            reference[:, 0],
            reference[:, 2],
            lw=1.2,
            color=INK,
            linestyle=(0, (5, 2)),
            label="Shared limit",
        )
        for location, start in (("paths", 6), ("leaves", 12)):
            label, color, marker = styles[location]
            values = np.array(curves[location, observable])
            ax.plot(
                values[start::16, 0],
                values[start::16, 1],
                marker,
                ms=3.3,
                mfc="white",
                mec=color,
                mew=0.95,
                linestyle="none",
                label=label,
            )
        ax.set(xlim=bounds, ylim=(-0.035, 1.045), xlabel=axis_label, ylabel="CDF")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", color="#E3E7ED", linewidth=0.65, zorder=0)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(FIGURES / "fig01_contacts.pdf")
    plt.close(fig)


def plot_wall_response():
    data = columns("wall_response.csv", "epsilon")
    values = data[min(data)]
    z = values["z"]
    profile_z = np.linspace(-6, 6, 601)
    profiles = contact_response(profile_z)
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.95), layout="constrained")
    panels = (
        (
            "force",
            r"Scaled wall reaction $\sqrt{R}\,F/(\kappa\varepsilon)$",
            "(a) Mean wall reaction",
        ),
        (
            "stiffness",
            r"Scaled stiffness $RK_{\mathrm{w}}/\kappa$",
            "(b) Stiffness to a wall shift",
        ),
    )
    for ax, (key, label, title), profile in zip(axes, panels, profiles):
        ax.axvspan(-6, 0, color="#EAF3F8", zorder=0)
        ax.axvline(0, color="#9AA4B0", lw=0.7, linestyle=":", zorder=0)
        ax.plot(profile_z, profile, color=BLUE, lw=1.65, label="Contact-layer law")
        ax.plot(
            z[4::12],
            values[f"partition_derivative_{key}"][4::12],
            "o",
            ms=3.4,
            mfc="white",
            mec=BLUE,
            mew=0.9,
            label="Finite-box derivative",
        )
        ax.set(xlim=(-6, 6), xlabel=r"Scaled gap $z$", ylabel=label, xticks=np.arange(-6, 7, 2))
        ax.set_title(title, loc="left")
        ax.grid(axis="y", color="#E0E6EE", lw=0.6)

    dashed = {"color": "#4A5360", "linestyle": (0, (4, 3)), "lw": 1.1, "zorder": 1}
    force_ax, stiffness_ax = axes
    force_ax.plot(profile_z, np.maximum(profile_z, 0), label="Zero-temperature law", **dashed)
    stiffness_ax.plot([-6, 0, 0, 6], [0, 0, 1, 1], **dashed)

    clearance = profile_z[profile_z <= -2.5]
    prestress = profile_z[profile_z >= 2.5]
    force_ax.plot(clearance, 1 / np.abs(clearance), color=GREEN, ls="--", lw=1.5, zorder=4)
    force_ax.plot(prestress, prestress + 2 / prestress, color=ORANGE, ls="--", lw=1.5, zorder=4)
    force_ax.annotate(
        r"Gas law $1/|z|$",
        (-4.4, 1 / 4.4),
        xytext=(-5.6, 1.52),
        fontsize=8,
        color=GREEN,
        arrowprops={"arrowstyle": "-", "color": GREEN, "lw": 0.65},
    )
    force_ax.annotate(
        r"Hooke $z+2/z$",
        (4.6, 4.6 + 2 / 4.6),
        xytext=(0.4, 6.07),
        fontsize=8,
        color=ORANGE,
        arrowprops={"arrowstyle": "-", "color": ORANGE, "lw": 0.65},
    )
    force_ax.set_ylim(-0.2, 6.75)

    stiffness_ax.annotate(
        r"$0.38$ at $z=-1$",
        (-1, contact_response(-1)[1]),
        xytext=(-61, 16),
        textcoords="offset points",
        fontsize=8,
        arrowprops={"arrowstyle": "-", "color": "#6F7A87", "lw": 0.65},
    )
    stiffness_ax.set_ylim(-0.02, 1.07)
    handles, labels = force_ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(FIGURES / "fig04_wall.pdf")
    plt.close(fig)


if __name__ == "__main__":
    plot_wall_response()
    plot_fixed_graph_contacts()
    plot_transitions()
    plot_spatial()
