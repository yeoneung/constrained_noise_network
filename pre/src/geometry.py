"""Finite-domain quadrature for the confined spring network.

Run from any directory. The paths of the three-node network are numbered 1--2--3
in the paper. All reported energies have been multiplied by 2 / epsilon**2.
"""

import csv
from dataclasses import asdict, dataclass
import json
from paths import RESULTS

import numpy as np
from scipy.integrate import quad
from scipy.special import log_ndtr, roots_legendre
from scipy.stats import chi2, norm

EPSILONS = (0.12, 0.06, 0.03, 0.015, 0.0075)
CDF_LEVELS = (2.0, 5.0, 9.0)


@dataclass(frozen=True)
class Moments:
    energy: float
    position_mean: float
    position_variance: float


def normal_interval(left, right):
    """Unnormalized mass and moments of a normal restricted to [left, right]."""
    mass = norm.sf(left) - norm.sf(right)
    pdf_left = norm.pdf(left)
    pdf_right = norm.pdf(right)
    first = pdf_left - pdf_right
    second = mass + left * pdf_left - right * pdf_right
    return mass, first, second


def quadrature_nodes(upper, order):
    # Small panels at the origin resolve the boundary region without dropping
    # any of the finite box. The final panel extends to the actual bound.
    breaks = [0.0, *(s for s in (2.0, 8.0, 24.0, 64.0, 160.0) if s < upper), upper]
    a, b = np.asarray(breaks[:-1]), np.asarray(breaks[1:])
    nodes, weights = roots_legendre(order)
    half = (b - a)[:, None] / 2
    return ((a + b)[:, None] / 2 + half * nodes).ravel(), (half * weights).ravel()


class ActivationBox:
    """Unit path with x1 in [1,2], x3 in [-1,0] and a moving lower wall on x2."""

    def __init__(self, epsilon, order):
        self.epsilon = epsilon
        self.span = epsilon**-2
        self.upper = 3 / (np.sqrt(2) * epsilon)
        nodes, weights = quadrature_nodes(self.span, order)
        sum_wall = nodes[:, None] + nodes[None, :]
        self.strong_energy = sum_wall + epsilon**2 * sum_wall**2 / 2
        self.shift = (epsilon / np.sqrt(2)) * (nodes[:, None] - nodes[None, :])
        self.weight = weights[:, None] * weights[None, :] * np.exp(-self.strong_energy / 2)

    def moments(self, z):
        if abs(self.epsilon * z / np.sqrt(2)) >= 0.5:
            raise ValueError("wall position leaves the range of the fixed strong set")
        mass, first, second = normal_interval(z - self.shift, self.upper - self.shift)
        size = float(np.sum(self.weight * mass))
        mean = float(np.sum(self.weight * (first + self.shift * mass)) / size)
        pos_second = (
            np.sum(self.weight * (second + 2 * self.shift * first + self.shift**2 * mass)) / size
        )
        energy = np.sum(self.weight * (self.strong_energy * mass + second)) / size
        return Moments(float(energy - max(z, 0.0) ** 2), mean, float(pos_second - mean**2)), size

    def energy_cdf(self, z, level, size):
        floor = max(z, 0.0) ** 2
        bound = level + floor
        eps = self.epsilon
        tilt = eps / np.sqrt(2)
        sum_max = min(2 * self.span, 2 * bound / (1 + np.sqrt(1 + 2 * eps**2 * bound)))
        nodes, weights = roots_legendre(16)

        def integral_at_sum(total):
            strong = total + eps**2 * total**2 / 2
            # A fixed sum leaves a symmetric interval for the difference.
            reach = min(total, 2 * self.span - total)
            radius = np.sqrt(max(0.0, bound - strong))
            crossings = [
                (value + sign * radius) / tilt for value in (z, self.upper) for sign in (-1, 1)
            ]
            edges = [-reach, *sorted(q for q in crossings if -reach < q < reach), reach]
            a, b = np.asarray(edges[:-1]), np.asarray(edges[1:])
            half = (b - a)[:, None] / 2
            diff = (a + b)[:, None] / 2 + half * nodes
            minimum = np.maximum(-radius, z - tilt * diff)
            maximum = np.minimum(radius, self.upper - tilt * diff)
            normal_mass = np.maximum(0.0, norm.sf(minimum) - norm.sf(maximum))
            return np.exp(-strong / 2) * float(np.sum(half * weights * normal_mass)) / 2

        cuts = [self.span] if self.span < sum_max else None
        numerator = quad(
            integral_at_sum, 0, sum_max, points=cuts, limit=200, epsabs=size * 1e-9, epsrel=1e-8
        )[0]
        return numerator / size


def activation_limit(z):
    mills = np.exp(norm.logpdf(z) - log_ndtr(-z))
    return Moments(
        float(5 + z * mills - max(z, 0) ** 2), float(mills), float(1 - mills * (mills - z))
    )


def activation_cdf_limit(z, level):
    bound = level + max(z, 0) ** 2
    low, high = max(z, -np.sqrt(bound)), np.sqrt(bound)
    if high <= low:
        return 0.0

    def integrand(w):
        return np.exp(norm.logpdf(w) - log_ndtr(-z)) * chi2.cdf(bound - w * w, 4)

    return quad(integrand, low, high, epsabs=1e-11, epsrel=1e-10)[0]


def neutral_quadrature(epsilon, a, b, cdf_level=3.0):
    """Integrate in the original neutral coordinates before height integration."""

    def area(height):
        upper = a + b + height

        def strip(k1):
            return upper - k1 - max(a - k1, 0.0)

        return quad(strip, 0, upper, points=[a] if 0 < a < upper else None)[0]

    def density(t):
        return area(epsilon * t) * np.exp(-t * t / 2)

    span = 1 / epsilon
    cuts = [s for s in (2, 5, 10) if s < span]
    normalizer = quad(density, 0, span, points=cuts, epsabs=1e-14, epsrel=2e-11)[0]
    moment = (
        quad(lambda t: t * t * density(t), 0, span, points=cuts, epsabs=1e-14, epsrel=2e-11)[0]
        / normalizer
    )
    cdf = (
        quad(density, 0, min(span, np.sqrt(cdf_level)), epsabs=1e-14, epsrel=2e-11)[0] / normalizer
    )
    return epsilon * normalizer, moment, cdf


def neutral_limit(rho, beta, level=3.0):
    degrees = np.array([1, 2, 3])
    weights = np.array(
        [np.sqrt(np.pi / 2) * (rho * beta + beta**2 / 2), rho + beta, np.sqrt(np.pi / 8)]
    )
    weights /= weights.sum()
    return float(weights @ degrees), float(weights @ chi2.cdf(level, degrees))


def multicontact_quadrature(epsilon):
    """Original three-node contact box with lower walls on both leaves."""
    span = 1 / epsilon
    cuts = [s for s in (1, 2, 4, 8) if s < span]

    def integral(quantity):
        return quad(
            lambda t: quantity(*normal_interval(t, t + span)),
            0,
            span,
            points=cuts,
            epsabs=2e-13,
            epsrel=2e-12,
        )[0]

    normalizer = integral(lambda p, _, __: p * p)
    mean = integral(lambda p, m, _: p * m) / normalizer
    square = integral(lambda p, _, s: p * s) / normalizer
    cross = integral(lambda _, m, __: m * m) / normalizer
    raw = np.array([[square - 1, cross], [cross, square - 1]])
    centered = raw - mean**2 * np.ones((2, 2))
    return {
        "epsilon": epsilon,
        "raw_correction_eigenvalues": np.linalg.eigvalsh(raw).tolist(),
        "centered_correction_eigenvalues": np.linalg.eigvalsh(centered).tolist(),
        "edge_contrast_mean": mean,
        "leaf_pair_mean_square": 2 * (square - cross),
    }


def write_csv(filename, rows):
    with (RESULTS / filename).open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    RESULTS.mkdir(exist_ok=True)
    grid = np.linspace(-4, 5, 91)
    offsets = (-2.0, 0.0, 2.0, 4.0)
    activation, cdf_rows, errors = [], [], []
    quadrature_error = 0.0
    for epsilon in EPSILONS:
        box = ActivationBox(epsilon, order=32)
        check = ActivationBox(epsilon, order=16)
        max_error = np.zeros(3)
        for z in grid:
            value, _ = box.moments(z)
            comparison, _ = check.moments(z)
            limit = activation_limit(z)
            columns = asdict(value)
            predictions = asdict(limit)
            err = np.abs(np.array(list(columns.values())) - list(predictions.values()))
            max_error = np.maximum(max_error, err)
            quadrature_error = max(
                quadrature_error, *(abs(columns[k] - asdict(comparison)[k]) for k in columns)
            )
            activation.append(
                {
                    "epsilon": epsilon,
                    "z": z,
                    **columns,
                    **{f"limit_{k}": v for k, v in predictions.items()},
                }
            )
        for z in offsets:
            _, size = box.moments(z)
            for level in CDF_LEVELS:
                cdf_rows.append(
                    {
                        "epsilon": epsilon,
                        "z": z,
                        "energy": level,
                        "cdf": box.energy_cdf(z, level, size),
                        "limit_cdf": activation_cdf_limit(z, level),
                    }
                )
        errors.append(
            {
                "epsilon": epsilon,
                "energy_mean": float(max_error[0]),
                "position_mean": float(max_error[1]),
                "position_variance": float(max_error[2]),
                "energy_cdf": max(
                    abs(r["cdf"] - r["limit_cdf"]) for r in cdf_rows if r["epsilon"] == epsilon
                ),
            }
        )

    neutral = []
    for beta in (0.0, 0.75):
        for rho in np.linspace(0, 4, 81):
            epsilon = 0.12
            _, mean, cdf = neutral_quadrature(epsilon, epsilon * rho, epsilon * beta)
            target_mean, target_cdf = neutral_limit(rho, beta)
            neutral.append(
                {
                    "epsilon": epsilon,
                    "rho": rho,
                    "beta": beta,
                    "energy": mean,
                    "limit_energy": target_mean,
                    "cdf_at_3": cdf,
                    "limit_cdf_at_3": target_cdf,
                }
            )
    neutral_error = max(
        max(abs(r["energy"] - r["limit_energy"]), abs(r["cdf_at_3"] - r["limit_cdf_at_3"]))
        for r in neutral
    )

    fixed = []
    for a, b, df in ((0.5, 0.25, 1), (0.5, 0.0, 2), (0.0, 0.0, 3)):
        old_size = None
        for epsilon in EPSILONS:
            size, mean, cdf = neutral_quadrature(epsilon, a, b)
            fixed.append(
                {
                    "a": a,
                    "b": b,
                    "epsilon": epsilon,
                    "normalizer": size,
                    "log_slope": None if old_size is None else np.log2(old_size / size),
                    "expected_df": df,
                    "energy": mean,
                    "cdf_at_3": cdf,
                }
            )
            old_size = size

    multicontact = [multicontact_quadrature(eps) for eps in (0.5, 0.25, 0.125)]
    expected_raw = [-1 / np.sqrt(2), 1 + 1 / np.sqrt(2)]
    result_summary = {
        "activation_max_errors": errors,
        "activation_quadrature_order_difference": quadrature_error,
        "coupled_neutral_mixture_max_error": neutral_error,
        "multicontact": multicontact,
        "multicontact_limit_raw_eigenvalues": expected_raw,
    }

    if quadrature_error > 1e-6:
        raise RuntimeError(f"Activation quadrature did not stabilize: {quadrature_error:g}")
    if any(errors[-1][k] >= errors[0][k] / 8 for k in errors[0] if k != "epsilon"):
        raise RuntimeError(
            "Reducing the noise did not bring the finite-box values toward the limits"
        )
    if neutral_error > 1e-9:
        raise RuntimeError(
            f"Neutral mixture disagrees with finite-domain quadrature: {neutral_error:g}"
        )
    np.testing.assert_allclose(
        multicontact[-1]["raw_correction_eigenvalues"], expected_raw, rtol=0, atol=1e-8
    )
    if any(max(r["centered_correction_eigenvalues"]) >= 0 for r in multicontact):
        raise RuntimeError("A centered variance increased in the multi-contact check")
    for r in fixed:
        if r["epsilon"] == EPSILONS[-1]:
            if abs(r["log_slope"] - r["expected_df"]) > 0.05:
                raise RuntimeError("Fixed-polytope normalizer has the wrong leading slope")

    write_csv("activation_moments.csv", activation)
    write_csv("activation_cdf.csv", cdf_rows)
    write_csv("neutral_mixture.csv", neutral)
    write_csv("neutral_fixed_polytope.csv", fixed)
    (RESULTS / "summary.json").write_text(
        json.dumps(result_summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result_summary, indent=2))


if __name__ == "__main__":
    main()
