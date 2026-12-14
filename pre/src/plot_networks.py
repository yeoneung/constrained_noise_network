"""Entropic wall forces and elastic energy distribution in confined spring networks
Junkee Jeon and Yeoneung Kim
"""

from paths import INPUT, FIGURES
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FormatStrFormatter

INK, BLUE, GREEN, ORANGE = "#202631", "#0072B2", "#008261", "#B64A0E"
GRAY = "#576779"


def table(name):
    return np.genfromtxt(INPUT / name, names=True, delimiter=",", dtype=None, encoding="ascii")


def plot():
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9.6,
            "axes.titleweight": "semibold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.7,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
        }
    )
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(7.5, 4.94))
    fig.subplots_adjust(left=0.088, bottom=0.1, right=0.98, top=0.94, hspace=0.53, wspace=0.31)
    for ax in (a, b, c, d):
        ax.grid(axis="y", lw=0.5, color="#DEE3E8")
        ax.set_axisbelow(True)
        ax.tick_params(length=3)
    data = table("comparisons.csv")
    x = 100 * data["d"]
    y = data["ratio"]
    a.axvspan(0, 0.1, color=BLUE, alpha=0.09)
    a.scatter(x, y, s=3.1, linewidths=0, color=BLUE, alpha=0.43, rasterized=True)
    a.axhline(2, color=INK, lw=0.85, ls="--")
    a.axvline(0.1, color=BLUE, lw=0.8, ls=":")
    j = np.argmax(np.where(x <= 0.1, y, 0))
    a.scatter(
        x[j], y[j], s=31, color=ORANGE, edgecolors="white", linewidth=0.6, marker="D", zorder=5
    )
    a.annotate(
        "A and B",
        xy=(x[j], y[j]),
        xytext=(0.14, 5.3),
        color=ORANGE,
        fontsize=8,
        bbox=dict(facecolor="white", edgecolor="none", pad=1.2),
        arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.85, shrinkB=4),
    )
    a.set(
        xlim=(-0.006, 1.008),
        ylim=(0.88, 6.6),
        xticks=[0, 0.1, 0.25, 0.5, 0.75, 1],
        xticklabels=["0", "0.1", "0.25", "0.5", "0.75", "1"],
        yticks=range(1, 7),
        xlabel=r"Resistance difference $d$ (%)",
        ylabel=r"Ratio of largest shares $\Gamma$",
    )
    a.set_title("(a) Reference network", loc="left")
    stat = table("statistics.csv")
    for model, label, color, marker in [
        ("Gnm", r"$G(40,80)$", ORANGE, "s"),
        ("WS", "Watts and Strogatz", BLUE, "o"),
        ("regular", "Regular, degree 4", GREEN, "^"),
    ]:
        g = stat[stat["model"] == model]
        ts = np.unique(g["tolerance"])
        freq = 100 * g["doubled"] / g["matched"]
        q1, med, q3 = np.array(
            [np.percentile(freq[g["tolerance"] == t], [25, 50, 75]) for t in ts]
        ).T
        b.fill_between(ts * 100, q1, q3, color=color, alpha=0.16, lw=0)
        b.plot(ts * 100, med, lw=1.3, color=color, ms=3.8, marker=marker, label=label)
    b.set_xscale("log")
    b.set(
        xlim=(0.008, 1.22),
        ylim=(-0.8, 21.0),
        yticks=[0, 5, 10, 15, 20],
        xlabel=r"Resistance tolerance $\tau$ (%)",
        ylabel=r"Fraction with $\Gamma\geq 2$ (%)",
    )
    b.xaxis.set_major_locator(FixedLocator(ts * 100))
    b.xaxis.set_minor_locator(NullLocator())
    b.set_xticklabels(["0.01", "0.02", "0.05", "0.1", "0.2", "0.5", "1"])
    b.legend(
        loc="lower right",
        bbox_to_anchor=(1, 0.065),
        ncol=2,
        columnspacing=0.8,
        handlelength=1.3,
        handletextpad=0.4,
        fontsize=7.4,
        frameon=False,
    )
    b.set_title("(b) Graph ensembles", loc="left")
    mc = table("mc.csv")
    p, q = np.split(mc, 2)
    assert np.all(mc["peak_confirmed"]) and np.all(p["epsilon"] == q["epsilon"])
    for ax in (c, d):
        ax.set(xlim=(0.083, 0.317), xticks=p["epsilon"], xlabel=r"Noise length $\varepsilon$")
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    for name, label, color, marker, ax in [
        ("F", r"$F_B/F_A$", BLUE, "o", c),
        ("K", r"$K_{\mathrm{w},B}/K_{\mathrm{w},A}$", ORANGE, "s", c),
        ("delta", r"$\Delta_B/\Delta_A$", GREEN, "D", d),
    ]:
        val = q[name] / p[name]
        se = val * np.hypot(q[name + "_se"] / q[name], p[name + "_se"] / p[name])
        limit = q[name + "_limit"][0] / p[name + "_limit"][0]
        if ax is d:
            ax.axhline(limit, color=INK, lw=1, ls="--", label=r"Limit as $T\to 0$")
        ax.errorbar(
            p["epsilon"],
            val,
            yerr=se,
            marker=marker,
            color=color,
            lw=1.1,
            mfc="white",
            mew=1.1,
            capsize=2.3,
            ms=4,
            label=label,
        )
    c.axhline(1, color=GRAY, lw=0.9, ls="--")
    c.set(
        ylim=(0.981, 1.019),
        yticks=[0.985, 0.99, 0.995, 1, 1.005, 1.01, 1.015],
        ylabel="Ratio of wall responses",
    )
    c.legend(loc="upper left", frameon=False, handlelength=1.8, ncol=2)
    c.set_title("(c) Wall force and stiffness", loc="left")
    d.set(
        ylim=(3.71, 3.92),
        yticks=[3.75, 3.80, 3.85, 3.90],
        ylabel=r"Ratio of increments $\Delta_B/\Delta_A$",
    )
    d.legend(handles=d.lines[:1], loc="lower left", frameon=False)
    d.set_title("(d) Largest edge energy increments", loc="left")
    fig.savefig(
        FIGURES / "fig06_networks.pdf", dpi=500, metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)


if __name__ == "__main__":
    plot()
