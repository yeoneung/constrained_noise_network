"""Check wall reactions and the finite-box virial identity by quadrature.

A single unit spring couples nodes with intervals [eps*z, eps*z+1]
and [-1, 0]. Moving the first interval preserves its width.
The virial check uses a three-node path with two unit springs.
"""

import csv
from paths import RESULTS

import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre
from scipy.stats import norm

OUTPUT = RESULTS / "wall_response.csv"
VIRIAL_OUTPUT = OUTPUT.with_name("virial_check.csv")


def contact_response(z):
    normalizer = norm.pdf(z) - z * norm.sf(z)
    force = norm.sf(z) / normalizer
    stiffness = force**2 - norm.pdf(z) / normalizer
    return force, stiffness


def finite_integral(epsilon, z, order):
    """Integrate the triangular measure of the finite rectangle's slices."""
    split = 1 / epsilon
    floor = max(z, 0.0) ** 2

    def integrand(q):
        contrast = z + q
        width = min(q, 2 * split - q)
        return contrast**order * width * np.exp(-0.5 * (contrast**2 - floor))

    result = quad(integrand, 0, 2 * split, points=[split], epsabs=2e-13, epsrel=2e-13)[0]
    return result, floor


def finite_response(epsilon, z):
    area, _ = finite_integral(epsilon, z, 0)
    force = finite_integral(epsilon, z, 1)[0] / area
    second = finite_integral(epsilon, z, 2)[0] / area
    return force, 1 - (second - force**2)


def log_partition(epsilon, z):
    area, floor = finite_integral(epsilon, z, 0)
    return np.log(area) - floor / 2


def derivative_response(epsilon, z, step=1e-3):
    """Centered derivatives of log partition with respect to the scaled shift."""
    a2, a1, center, b1, b2 = [log_partition(epsilon, z + k * step) for k in (-2, -1, 0, 1, 2)]
    force = -(a2 - 8 * a1 + 8 * b1 - b2) / (12 * step)
    stiffness = -(-a2 + 16 * a1 - 30 * center + 16 * b1 - b2) / (12 * step**2)
    return force, stiffness


def check_virial():
    """Compare and save the normalized energy and endpoint-density results."""
    epsilon = 0.32
    order = 64
    nodes, weights = roots_legendre(order)
    contact = np.array([[0.0, 1.2], [-0.7, 0.95], [-0.8, 0.0]])
    incompatible = contact.copy()
    incompatible[0, 0] = 0.28
    boxes = {
        "overlap": np.array([[-1.0, 0.8], [-0.7, 0.95], [-0.5, 0.75]]),
        "contact": contact,
        "incompatible": incompatible,
        "translated incompatible": incompatible + 3.25,
    }

    def integrals(coordinates, measure):
        x, y, z = np.meshgrid(*coordinates, indexing="ij", sparse=True)
        q = ((x - y) ** 2 + (y - z) ** 2) / epsilon**2
        mass = (
            measure[0][:, None, None]
            * measure[1][None, :, None]
            * measure[2][None, None, :]
            * np.exp(-0.5 * q)
        )
        return np.sum(mass), np.sum(mass * q)

    rows = []
    for name, box in boxes.items():
        midpoints = box.mean(axis=1)
        half_widths = 0.5 * (box[:, 1] - box[:, 0])
        coordinates = [mid + width * nodes for mid, width in zip(midpoints, half_widths)]
        measure = [width * weights for width in half_widths]
        partition, energy = integrals(coordinates, measure)
        boundary_term = 0.0
        for axis, (lower, upper) in enumerate(box):
            face_coordinates = coordinates.copy()
            face_measure = measure.copy()
            face_measure[axis] = np.ones(1)
            for endpoint, sign in ((lower, -1), (upper, 1)):
                face_coordinates[axis] = np.array([endpoint])
                face_mass, _ = integrals(face_coordinates, face_measure)
                boundary_term += sign * endpoint * face_mass / partition

        expectation = energy / partition
        virial = len(box) - boundary_term
        np.testing.assert_allclose(expectation, virial, rtol=0, atol=3e-14)
        residual = abs(expectation - virial)
        rows.append(
            {
                "case": name,
                "epsilon": epsilon,
                "quadrature_order": order,
                "volume_mean_q": expectation,
                "wall_formula_q": virial,
                "absolute_residual": residual,
            }
        )
        print(
            f"Virial ({name}): E[Q]={expectation:.12f}, "
            f"wall formula={virial:.12f}, residual={residual:.3g}"
        )

    VIRIAL_OUTPUT.parent.mkdir(exist_ok=True)
    with VIRIAL_OUTPUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    table = []
    for epsilon in (0.1, 0.2):
        for z in np.linspace(-3, 4, 141):
            exact = finite_response(epsilon, z)
            derivatives = derivative_response(epsilon, z)
            limit = contact_response(z)
            np.testing.assert_allclose(exact, derivatives, rtol=0, atol=5e-7)
            if epsilon == 0.1:
                np.testing.assert_allclose(exact, limit, rtol=0, atol=5e-8)
            table.append(
                {
                    "epsilon": epsilon,
                    "z": z,
                    "force": exact[0],
                    "stiffness": exact[1],
                    "partition_derivative_force": derivatives[0],
                    "partition_derivative_stiffness": derivatives[1],
                    "contact_force": limit[0],
                    "contact_stiffness": limit[1],
                }
            )
    OUTPUT.parent.mkdir(exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    for z in (-1, 0):
        force, stiffness = contact_response(z)
        print(f"z={z:2}: scaled force {force:.6f}, scaled stiffness {stiffness:.6f}")
    for key in ("force", "stiffness"):
        error = max(abs(r[key] - r[f"partition_derivative_{key}"]) for r in table)
        print(f"Maximum {key} difference from finite differences: {error:.3g}")


if __name__ == "__main__":
    main()
    check_virial()
