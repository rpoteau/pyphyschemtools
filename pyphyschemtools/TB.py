"""
TB.py

Helper functions built on top of pybinding for tight-binding teaching and
research notebooks: density-of-states broadening/plotting on a Monkhorst-Pack
mesh, and reconstruction/visualization of Bloch wavefunctions over a finite
supercell.
"""
from __future__ import annotations

import itertools

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.gridspec as mgridspec


from scipy.integrate import simpson
from scipy.optimize import brentq
from scipy.special import expit
from pathlib import Path

from .core import save_fig                       # adjust the import path if save_fig lives elsewhere
from .visualID_Eng import fg, hl                 # adjust if fg/hl are defined in another submodule

from scipy.constants import physical_constants
kB_eV = physical_constants["Boltzmann constant in eV/K"][0]  # eV/K

def norm(V: np.ndarray) -> float:
    """
    Compute the Euclidean norm of a 3-component vector.

    Parameters
    ----------
    V : np.ndarray
        3-component vector.

    Returns
    -------
    float
        Norm of `V`.
    """
    return np.sqrt(V[0] ** 2 + V[1] ** 2 + V[2] ** 2)

def _fold_to_first_bz_symmetric(
    kx: np.ndarray, ky: np.ndarray, reciprocal_vectors: np.ndarray, nmesh_k: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fold a 2D Monkhorst-Pack mesh into the first Brillouin zone, enforcing
    exact inversion symmetry.

    A point and its grid-index mirror (i, j) <-> (N1-1-i, N2-1-j) are
    folded together, so they always end up as exact opposites of each
    other, even when both lie almost exactly on the zone boundary: folding
    each point independently could otherwise pick two different periodic
    images for the pair, by an essentially arbitrary floating-point
    tie-break.

    Parameters
    ----------
    kx, ky : np.ndarray
        Raw (unfolded) Cartesian k-points, as returned by `MK`, flattened
        in `np.meshgrid(..., indexing="ij").ravel()` order.
    reciprocal_vectors : np.ndarray
        Reciprocal lattice vectors (only the first two, 2D, are used).
    nmesh_k : tuple of int
        Number of k-points along each reciprocal direction (same as passed
        to `MK`).

    Returns
    -------
    kx_folded, ky_folded : np.ndarray
        Folded Cartesian coordinates, same shape as the inputs.
    """
    N1, N2 = nmesh_k
    kx_folded = np.empty_like(kx)
    ky_folded = np.empty_like(ky)
    done = np.zeros(kx.size, dtype=bool)

    for i in range(N1):
        for j in range(N2):
            idx = i * N2 + j
            if done[idx]:
                continue
            idx_opp = (N1 - 1 - i) * N2 + (N2 - 1 - j)

            fx, fy = _fold_to_first_bz(
                np.array([kx[idx]]), np.array([ky[idx]]), reciprocal_vectors
            )
            kx_folded[idx], ky_folded[idx] = fx[0], fy[0]
            done[idx] = True

            if idx_opp != idx:
                kx_folded[idx_opp], ky_folded[idx_opp] = -fx[0], -fy[0]
                done[idx_opp] = True

    return kx_folded, ky_folded

def MK(
    reciprocal_vectors: np.ndarray, nmesh_k: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Build a Monkhorst-Pack k-point mesh for a 1D or 2D periodic model.

    Parameters
    ----------
    reciprocal_vectors : np.ndarray
        Reciprocal lattice vectors, as returned by `pb.Lattice.reciprocal_vectors()`.
    nmesh_k : tuple of int
        Number of k-points along each reciprocal direction.

    Returns
    -------
    kx, ky : np.ndarray
        Cartesian coordinates (nm^-1) of every k-point of the mesh, flattened:
        length nmesh_k[0] for a 1D model, nmesh_k[0]*nmesh_k[1] for a 2D model.
    normb1, normb2 : float
        Norms of the reciprocal lattice vectors (0 for a 1D model).
    """
    normb1 = norm(reciprocal_vectors[0])
    nb1 = np.linspace(1, nmesh_k[0], nmesh_k[0])
    kb1 = (2 * nb1 - nmesh_k[0] - 1) / (2 * nmesh_k[0])
    if reciprocal_vectors.shape[0] == 1:
        kx = normb1 * kb1
        normb2 = 0.0
        ky = np.zeros_like(kx)
    else:
        normb2 = norm(reciprocal_vectors[1])
        nb2 = np.linspace(1, nmesh_k[1], nmesh_k[1])
        kb2 = (2 * nb2 - nmesh_k[1] - 1) / (2 * nmesh_k[1])
        kb1_mesh, kb2_mesh = np.meshgrid(kb1, kb2, indexing="ij")
        kx = (kb1_mesh * reciprocal_vectors[0][0] + kb2_mesh * reciprocal_vectors[1][0]).ravel()
        ky = (kb1_mesh * reciprocal_vectors[0][1] + kb2_mesh * reciprocal_vectors[1][1]).ravel()
    return kx, ky, normb1, normb2

def lorentzian(v: np.ndarray, v0: float, I: float, w: float) -> np.ndarray:
    """
    Lorentzian lineshape parametrized by its full width at half maximum.

    Parameters
    ----------
    v : np.ndarray
        Values at which to evaluate the distribution.
    v0 : float
        Center of the distribution.
    I : float
        Peak intensity.
    w : float
        Peak width at half maximum intensity.

    Returns
    -------
    np.ndarray
        Lorentzian distribution evaluated at `v`.
    """
    return I * ((w / 2.0) / ((w / 2.0) ** 2 + (v - v0) ** 2)) / np.pi


def gaussian(x: np.ndarray, mu: float, I: float, w: float) -> np.ndarray:
    """
    Gaussian lineshape parametrized by its full width at half maximum.

    Parameters
    ----------
    x : np.ndarray
        Values at which to evaluate the distribution.
    mu : float
        Center of the distribution.
    I : float
        Peak intensity.
    w : float
        Peak width at half maximum intensity.

    Returns
    -------
    np.ndarray
        Gaussian distribution evaluated at `x`.
    """
    sig = w / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return I / (np.sqrt(2.0 * np.pi) * sig) * np.exp(-((x - mu) / sig) ** 2 / 2.0)


def sum_signals(
    linspace: np.ndarray, peaklist: np.ndarray, w: float, broadening: str
) -> np.ndarray:
    """
    Sum Gaussian or Lorentzian peaks at a list of positions, with unit intensity.

    Parameters
    ----------
    linspace : np.ndarray
        x-coordinates of the resulting lineshape.
    peaklist : np.ndarray
        Peak positions (e.g. eigenvalues).
    w : float
        Peak width at half maximum, common to every peak.
    broadening : {'Gaussian', 'Lorentzian'}
        Lineshape used for each peak.

    Returns
    -------
    np.ndarray
        Summed lineshape evaluated at `linspace`.
    """
    result = np.zeros(len(linspace))
    for p in peaklist:
        if broadening == "Gaussian":
            result += gaussian(linspace, p, 1.0, w)
        elif broadening == "Lorentzian":
            result += lorentzian(linspace, p, 1.0, w)
        else:
            print("No broadening???")
    return result

def _sorted_bands_on_mesh(
    solver: "pb.solver.Solver", lattice: "pb.Lattice", nmesh_k: tuple[int, int]
) -> tuple[np.ndarray, int]:
    """
    Diagonalize a periodic model over a Monkhorst-Pack mesh.

    Parameters
    ----------
    solver : pb.solver.Solver
        Solver attached to the model.
    lattice : pb.Lattice
        Lattice of the model (used to get the reciprocal vectors).
    nmesh_k : tuple of int
        Number of k-points along each reciprocal direction.

    Returns
    -------
    bands : np.ndarray
        Every eigenvalue over the mesh, sorted in increasing order.
    n_bands : int
        Number of bands (orbitals per unit cell).
    """
    reciprocal_vectors = np.array(lattice.reciprocal_vectors())
    kx, ky, _, _ = MK(reciprocal_vectors, nmesh_k)

    bands = []
    for kxi, kyi in zip(kx, ky):
        solver.set_wave_vector([kxi, kyi])
        bands.append(solver.eigenvalues)
    bands = np.array(bands)
    n_bands = bands.shape[1]
    return np.sort(bands, axis=None), n_bands

def fermi_level(
    solver: "pb.solver.Solver",
    lattice: "pb.Lattice",
    n_electrons: float,
    nmesh_k: tuple[int, int] = (250, 250),
    temperature: float = 0.0,
) -> float:
    """
    Determine the Fermi energy (T = 0) or chemical potential (T > 0) for a
    given number of electrons per unit cell, assuming each (band, k-point)
    state holds 2 electrons (spin degeneracy).

    Parameters
    ----------
    solver : pb.solver.Solver
        Solver attached to the model.
    lattice : pb.Lattice
        Lattice of the model (used to get the reciprocal vectors).
    n_electrons : float
        Number of electrons per unit cell to fill into the bands.
    nmesh_k : tuple of int, optional
        Number of k-points along each reciprocal direction. Default is (250, 250).
    temperature : float, optional
        Temperature in kelvin. 0 (default) gives the T = 0 Fermi energy
        (mid-gap for an insulator/semiconductor, Aufbau filling). A
        positive value gives the chemical potential mu(T) that conserves
        `n_electrons` under Fermi-Dirac occupation.

    Returns
    -------
    float
        Fermi energy (T = 0) or chemical potential (T > 0), in eV.
    """
    bands, n_bands = _sorted_bands_on_mesh(solver, lattice, nmesh_k)
    fraction_filled = n_electrons / (2 * n_bands)
    if not 0.0 <= fraction_filled <= 1.0:
        raise ValueError(
            f"n_electrons={n_electrons} is not compatible with {n_bands} band(s) "
            f"(2 electrons/band max): must have 0 <= n_electrons <= {2 * n_bands}"
        )

    if temperature == 0.0:
        idx = max(int(round(fraction_filled * bands.size)) - 1, 0)
        if idx + 1 < bands.size:
            return float((bands[idx] + bands[idx + 1]) / 2)
        return float(bands[idx])

    kT = kB_eV * temperature

    def occupation_mismatch(mu: float) -> float:
        n_filled = 2.0 * n_bands * np.mean(expit(-(bands - mu) / kT))
        return n_filled - n_electrons

    margin = 10.0 * kT
    return brentq(occupation_mismatch, bands.min() - margin, bands.max() + margin)

def plot_kdosMP(
    solver: "pb.solver.Solver",
    lattice: "pb.Lattice",
    n_electrons: float | None = None,
    temperature: float = 0.0,
    E_window: tuple[float, float] | None = None,
    nmesh_k: tuple[int, int] = (250, 250),
    nmesh_E: int = 1000,
    broadening: str = "Gaussian",
    HWHM: float = 0.2,
    saveFig_path: str = ".",
    FigName: str | None = None,
) -> None:
    """
    Compute and plot the density of states of a periodic pybinding model.

    The model is solved on a Monkhorst-Pack k-point mesh, and the resulting
    eigenvalues are broadened with a Gaussian or Lorentzian function.

    Parameters
    ----------
    solver : pb.solver.Solver
        Solver attached to the model.
    lattice : pb.Lattice
        Lattice of the model (used to get the reciprocal vectors).
    n_electrons : float or None, optional
        Number of electrons per unit cell to fill into the bands (2 per
        band/k-point state, spin degeneracy). If given, the Fermi energy is
        computed with `fermi_level` and drawn as a dashed line on the DOS.
        Default is None (no Fermi level shown).
    temperature : float, optional
        Temperature in kelvin. 0 (default) gives the T = 0 Fermi energy
        (mid-gap for an insulator/semiconductor, Aufbau filling). A
        positive value gives the chemical potential mu(T) that conserves
        `n_electrons` under Fermi-Dirac occupation.
    E_window : tuple of float or None, optional
        If given, (Emin, Emax) range of the y-axis (E / eV), e.g. to zoom
        near the Fermi level. Default is None (full range of the bands).
    nmesh_k : tuple of int, optional
        Number of k-points along each reciprocal direction. Default is (250, 250).
    nmesh_E : int, optional
        Number of energy points for the DOS plot. Default is 1000.
    broadening : {'Gaussian', 'Lorentzian'}, optional
        Lineshape used to broaden each eigenvalue. Default is 'Gaussian'.
    HWHM : float, optional
        Half-width at half maximum of the broadening function, in eV. Default is 0.2.
    saveFig_path : str, optional
        Folder where the figure is saved. Default is the current folder.
    FigName : str or None, optional
        File name (without extension) to save the figure. Default is None (not saved).

    Returns
    -------
    None
        Displays the DOS plot and prints the integrated DOS.
    """
    reciprocal_vectors = np.array(lattice.reciprocal_vectors())

    if reciprocal_vectors.shape[0] == 2:
        print(f"{fg.RED}{hl.BOLD}Please wait. The DOS calculation can take time for 2D systems{hl.OFF}")

    kx, ky, normb1, normb2 = MK(reciprocal_vectors, nmesh_k)

    norms = np.array([normb1, normb2])
    for i, v in enumerate(reciprocal_vectors):
        print(f"b{i + 1:1d} = {np.array2string(v, formatter={'float_kind': '{:8.2f}'.format})}. Norm = {norms[i]:.1f} nm-1")

    bands = []
    for kxi, kyi in zip(kx, ky):
        solver.set_wave_vector([kxi, kyi])
        bands.append(solver.eigenvalues)
    bands = np.array(bands)
    n_bands = bands.shape[1]
    bands = np.sort(bands, axis=None)

    E_fermi = fermi_level(solver, lattice, n_electrons, nmesh_k, temperature) if n_electrons is not None else None
        
    Emin, Emax = bands.min(), bands.max()
    Egrid = np.linspace(Emin - 1, Emax + 1, nmesh_E)
    nkp = len(kx)
    print(f"Number of k-points = {nkp} ({nmesh_k[0]} x {nmesh_k[1]} grid)")

    dos = sum_signals(Egrid, bands, HWHM, broadening=broadening) / nkp
    max_dos = dos.max()

    fig, ax = plt.subplots()
    ax.plot(dos, Egrid, lw=2, color="#2c8586")
    if E_fermi is not None:
        if temperature > 0.0:
            kT = kB_eV * temperature
            occupation = expit(-(Egrid - E_fermi) / kT)
            ax.fill_betweenx(
                Egrid, 0, dos * occupation, color="#2c8586", alpha=0.2,
                label=f"valence ($T$ = {temperature:.0f} K)",
            )
        else:
            ax.fill_betweenx(
                Egrid, 0, dos, where=(Egrid <= E_fermi), color="#2c8586", alpha=0.2,
                label="valence ($T$ = 0 K)",
            )
    ax.set_xlabel("DOS")
    ax.set_ylabel("E / eV")
    if E_window is not None:
        ax.set_ylim(*E_window)
        mask = (Egrid >= E_window[0]) & (Egrid <= E_window[1])
        ax.set_xlim(0.0, dos[mask].max() * 1.1)
    if E_fermi is not None:
        ax.axhline(E_fermi, color="k", ls="--", lw=1)
        ax.text(0.98 * ax.get_xlim()[1], E_fermi, "$E_F$", va="bottom", ha="right", fontsize=9)
        ax.legend(loc="upper right", fontsize=6, framealpha=0.9)
    plt.tight_layout()
    if FigName is not None:
        save_fig(str(Path(saveFig_path) / f"{FigName}.png"), fig)
    plt.show()

    I = simpson(dos, x=Egrid)
    print(f"Integral of the DOS between -oo and +oo = {I:.0f} state(s)")


def bloch_wavefunction(
    model: "pb.Model",
    solver: "pb.solver.Solver",
    k: list[float],
    band_index: int = 0,
    n_cells: int | tuple[int, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Reconstruct a Bloch wavefunction over a finite supercell, from a periodic
    pybinding model and solver.

    pybinding does not expand Bloch states in real space on its own:
    `Solver.set_wave_vector` only returns the per-sublattice coefficients
    C_mu(k) for the reference unit cell. This function tiles those
    coefficients, with the correct Bloch phase, over `n_cells` translations
    in every lattice-vector direction:
    psi_k(r) = sum_R exp(i k.R) * sum_mu C_mu(k) * phi_mu(r - R - tau_mu).

    Parameters
    ----------
    model : pb.Model
        Periodic pybinding model (built with `pb.translational_symmetry()`).
    solver : pb.solver.Solver
        Solver already attached to `model`.
    k : list of float
        Wave vector, in the same physical units (nm^-1) as the k-points
        already used for `calc_bands` (e.g. Gamma, X, M).
    band_index : int, optional
        Index of the band to reconstruct, ordered as in `solver.eigenvalues`.
        Default is 0.
    n_cells : int or tuple of int or None, optional
        Number of unit-cell translations on each side of the origin, one
        value per lattice vector of `model`. For a 1D model, a single int
        (e.g. `n_cells=5`). For a model with several lattice vectors, a
        tuple of matching length (e.g. `n_cells=(3, 3)` for a 2D model).
        There is no implicit broadcasting: passing a single int for a
        multi-dimensional model raises `TypeError`, and a tuple of the
        wrong length raises `ValueError`. Default is None, which falls
        back to 5 for a 1D model and requires an explicit tuple otherwise.

    Returns
    -------
    x, y, z : np.ndarray
        Real-space coordinates (nm) of every site in the reconstructed supercell.
    psi : np.ndarray
        Complex amplitude of the Bloch wavefunction at each site.
    energy : float
        Eigenenergy (eV) of the reconstructed band at this k-point.
    """
    solver.set_wave_vector(k)
    coefficients = np.asarray(solver.eigenvectors)[:, band_index]
    energy = float(np.asarray(solver.eigenvalues)[band_index])

    # fix the overall gauge: the global phase/sign of an eigenvector is
    # arbitrary, so rotate it such that its largest-amplitude coefficient
    # is real and positive (e.g. a fully in-phase/bonding combination then
    # always comes out positive, not negative)
    idx_ref = np.argmax(np.abs(coefficients))
    coefficients = coefficients * np.exp(-1j * np.angle(coefficients[idx_ref]))

    x0 = np.asarray(model.system.x)
    y0 = np.asarray(model.system.y)
    z0 = np.asarray(model.system.z)
    n_sites = x0.size

    vectors = np.asarray(model.lattice.vectors)
    n_dim = vectors.shape[0]

    if n_cells is None:
        if n_dim != 1:
            raise TypeError(
                f"n_cells must be given explicitly as a tuple of {n_dim} ints "
                f"for this {n_dim}D model (one value per lattice vector); "
                f"got None"
            )
        n_cells_per_axis = (5,)
    elif isinstance(n_cells, int):
        if n_dim != 1:
            raise TypeError(
                f"n_cells must be a tuple of {n_dim} ints for this {n_dim}D "
                f"model (one value per lattice vector); got a single int "
                f"({n_cells}). Example: n_cells=({', '.join(['3'] * n_dim)})"
            )
        n_cells_per_axis = (n_cells,)
    else:
        n_cells_per_axis = tuple(n_cells)
        if len(n_cells_per_axis) != n_dim:
            raise ValueError(
                f"n_cells must have length {n_dim} (one value per lattice "
                f"vector of the model), got length {len(n_cells_per_axis)}"
            )

    k_vec = np.zeros(3)
    k_vec[: len(k)] = k

    cell_indices = list(
        itertools.product(*(range(-n, n + 1) for n in n_cells_per_axis))
    )
    n_total = n_sites * len(cell_indices)
    x = np.empty(n_total)
    y = np.empty(n_total)
    z = np.empty(n_total)
    psi = np.empty(n_total, dtype=complex)

    pos = 0
    for idx in cell_indices:
        R = np.zeros(3)
        for n_i, a_i in zip(idx, vectors):
            R += n_i * a_i
        phase = np.exp(1j * np.dot(k_vec, R))
        sl = slice(pos, pos + n_sites)
        x[sl], y[sl], z[sl] = x0 + R[0], y0 + R[1], z0 + R[2]
        psi[sl] = phase * coefficients
        pos += n_sites

    return x, y, z, psi, energy

def bond_segments(
    model: "pb.Model", n_cells: int | tuple[int, ...]
) -> list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]]:
    """
    Compute the real-space bonds of a periodic pybinding model, tiled over
    the same finite supercell used by `bloch_wavefunction`.

    Each distinct hopping family (the intra-cell hopping, the first
    periodic neighbor, a second periodic neighbor if the lattice has one,
    etc.) is assigned its own base color, in order of increasing
    cell-shift distance: the zero-shift (intra-cell) family is grey, the
    first nonzero-shift family is red, and any further family takes the
    next color of a qualitative palette. Within one family, a bond that
    touches the reference (origin) unit cell is drawn in the full base
    color; a bond between two non-origin cells is the same interaction
    simply repeated farther away, and is drawn in a lightened version of
    that same color.

    Parameters
    ----------
    model : pb.Model
        Periodic pybinding model.
    n_cells : int or tuple of int
        Same convention as `bloch_wavefunction`.

    Returns
    -------
    list of (p1, p2, color)
        p1, p2 : np.ndarray
            3-component endpoints (nm) of one bond.
        color : tuple of float
            RGB color for this bond.
    """
    x0 = np.asarray(model.system.x)
    y0 = np.asarray(model.system.y)
    z0 = np.asarray(model.system.z)
    positions = np.stack([x0, y0, z0], axis=1)

    vectors = np.asarray(model.lattice.vectors)
    n_dim = vectors.shape[0]

    if isinstance(n_cells, int):
        if n_dim != 1:
            raise TypeError(
                f"n_cells must be a tuple of {n_dim} ints for this {n_dim}D model"
            )
        n_cells_per_axis = (n_cells,)
    else:
        n_cells_per_axis = tuple(n_cells)
        if len(n_cells_per_axis) != n_dim:
            raise ValueError(
                f"n_cells must have length {n_dim}, got length {len(n_cells_per_axis)}"
            )

    cell_indices = list(itertools.product(*(range(-n, n + 1) for n in n_cells_per_axis)))
    cell_set = set(cell_indices)
    origin = tuple([0] * n_dim)

    families = list(model.lattice.hoppings.values())

    # one base color per hopping FAMILY (one distinct interaction), not per
    # individual cell-shift direction: a family can contain several terms
    # with different relative_index (e.g. the horizontal and vertical
    # nearest-neighbor bonds of a square lattice share one family because
    # they share the same hopping energy)
    family_min_distance = [
        min(sum(abs(v) for v in term.relative_index[:n_dim]) for term in family.terms)
        for family in families
    ]
    order = sorted(range(len(families)), key=lambda i: family_min_distance[i])
    palette = ["0.4", "red", "tab:blue", "tab:green", "tab:orange", "tab:purple"]
    family_color = {id(families[i]): palette[rank % len(palette)] for rank, i in enumerate(order)}

    def lighten(color: str, amount: float = 0.6) -> tuple[float, float, float]:
        rgb = np.array(mcolors.to_rgb(color))
        return tuple((1 - amount) * rgb + amount * np.array([1.0, 1.0, 1.0]))

    segments = []
    for family in families:
        color_full = family_color[id(family)]
        color_light = lighten(color_full)
        for term in family.terms:
            shift = tuple(int(v) for v in term.relative_index[:n_dim])
            for cell in cell_indices:
                other_cell = tuple(cell[i] + shift[i] for i in range(n_dim))
                if other_cell not in cell_set:
                    continue
                touches_origin = cell == origin or other_cell == origin
                color = color_full if touches_origin else color_light
                R1 = sum(n_i * a_i for n_i, a_i in zip(cell, vectors))
                R2 = sum(n_i * a_i for n_i, a_i in zip(other_cell, vectors))
                p1 = positions[term.from_id] + R1
                p2 = positions[term.to_id] + R2
                segments.append((p1, p2, color))
    return segments

def plot_bloch_wavefunction(
    model: "pb.Model",
    solver: "pb.solver.Solver",
    k: list[float],
    band_index: int = 0,
    n_cells: int | tuple[int, ...] | None = None,
    representation: str = "real",
    radius_AO_max: float | None = None,
    n_electrons: float | None = None,
    nmesh_k_fermi: tuple[int, int] = (250, 250),
    saveFig_path: str = ".",
    FigName: str | None = None,
) -> None:
    """
    Plot a Bloch wavefunction reconstructed over a finite supercell, with the
    lattice bonds drawn underneath (same color code as `bond_segments`).

    Parameters
    ----------
    model, solver, k, band_index, n_cells
        See `bloch_wavefunction`.
    representation : {'real', 'imag', 'abs2', 'phase'}, optional
        Quantity mapped to the color scale: Re(psi_k), Im(psi_k), |psi_k|^2, or
        the phase of psi_k. Default is 'real'.
    radius_AO_max : float or None, optional
        Largest atomic-orbital radius drawn for a site marker, in nm, at the
        reference scale. If None (default), it is computed automatically
        from the model's geometry as (shortest interatomic distance x 0.9) / 2,
        so that orbitals never overlap by more than a 10% margin. Scaled
        down by the same factor as the rest of the figure if the natural
        scale has to shrink to fit the width/height caps.
    n_electrons : float or None, optional
        Number of electrons per unit cell to fill into the bands (2 per
        band/k-point state, spin degeneracy). If given, the title is
        tagged "[occ.]" or "[virt.]" depending on the state's energy
        relative to the Fermi level computed by `fermi_level`. Default is
        None (no tag).
    nmesh_k_fermi : tuple of int, optional
        Number of k-points along each reciprocal direction, used only to
        compute the Fermi level when `n_electrons` is given. Default is
        (250, 250).
    saveFig_path : str, optional
        Folder where the figure is saved. Default is the current folder.
    FigName : str or None, optional
        File name (without extension) to save the figure. Default is None (not saved).

    Returns
    -------
    None
        Displays the wavefunction plot.
    """
    x, y, _, psi, energy = bloch_wavefunction(model, solver, k, band_index, n_cells)

    data = {
        "real": (np.real(psi), "bwr_r", r"Re($\psi_k$) / a.u."),
        "imag": (np.imag(psi), "bwr_r", r"Im($\psi_k$) / a.u."),
        "abs2": (np.abs(psi) ** 2, "viridis", r"$|\psi_k|^2$ / a.u."),
        "phase": (np.angle(psi), "twilight", r"arg($\psi_k$) / rad"),
    }
    values, cmap, cbar_label = data[representation]
    if representation in ("real", "imag"):
        vmax = np.abs(values).max()
        vmin = -vmax
    elif representation == "abs2":
        vmin, vmax = 0.0, values.max()
    else:  # phase
        vmin, vmax = -np.pi, np.pi

    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()
    min_row_height = 0.1  # nm, nominal thickness for a flat (1D) row of atoms
    if y_max - y_min < min_row_height:
        y_center = (y_max + y_min) / 2
        y_min, y_max = y_center - min_row_height / 2, y_center + min_row_height / 2

    x_range = x_max - x_min
    y_range = y_max - y_min

    cm = 1 / 2.54
    max_width = 10 * cm   # 10 cm, same per-function cap as in the stack
    max_height = 10 * cm

    bond_length_ref = 0.1   # nm
    scale_ref_cm = 0.8      # cm, drawn length of bond_length_ref
    scale_natural = (scale_ref_cm * cm) / bond_length_ref  # inches per nm

    scale = min(scale_natural, max_width / x_range, max_height / y_range)
    scaling_factor = scale / scale_natural  # how much we had to shrink, <= 1

    fig_width = scale * x_range
    fig_height = scale * y_range

    segments = bond_segments(model, n_cells)
    bond_lengths = [np.linalg.norm(p2 - p1) for p1, p2, _ in segments if np.linalg.norm(p2 - p1) > 1e-9]
    min_bond_length = min(bond_lengths) if bond_lengths else max(x_range, y_range) * 0.1
    if radius_AO_max is None:
        radius_AO_max = 0.45 * min_bond_length  # (shortest bond - 10%) / 2

    radius_AO_eff = radius_AO_max * scaling_factor  # nm, scaled with the figure
    s = np.pi * (radius_AO_max * scale * 72) ** 2  # area in pt^2, for a circle of radius radius_AO_max

    E_fermi = fermi_level(solver, model.lattice, n_electrons, nmesh_k_fermi) if n_electrons is not None else None
    
    fig, ax = plt.subplots(figsize=(fig_width + 1.5 * cm, fig_height))
    for p1, p2, color in segments:
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, lw=0.8, zorder=1)
    sc = ax.scatter(
        x, y, c=values, cmap=cmap, vmin=vmin, vmax=vmax, s=s, edgecolors="k", linewidths=0.3, zorder=2
    )
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("x / nm")
    ax.set_ylabel("y / nm")
    ax.set_aspect("equal")
    occ_str = ""
    if E_fermi is not None:
        occ_str = " [occ.]" if energy <= E_fermi else " [virt.]"
    ax.set_title(f"k = {np.round(k, 2)} nm$^{{-1}}$, band {band_index}, E = {energy:.2f} eV{occ_str}")
    fig.colorbar(sc, ax=ax, label=cbar_label)
    plt.tight_layout()
    if FigName is not None:
        save_fig(str(Path(saveFig_path) / f"{FigName}.png"), fig)
    plt.show()

def plot_bloch_wavefunctions_stack(
    model: "pb.Model",
    solver: "pb.solver.Solver",
    states: list[tuple[list[float], int]],
    n_cells: int | tuple[int, ...] | None = None,
    representation: str = "real",
    labels: list[str] | None = None,
    n_cols: int = 1,
    radius_AO_max: float | None = None,
    n_electrons: float | None = None,
    nmesh_k_fermi: tuple[int, int] = (250, 250),
    saveFig_path: str = ".",
    FigName: str | None = None,
) -> None:
    """
    Stack several Bloch wavefunctions on a single shared color scale, ordered
    by increasing energy from bottom to top.

    Parameters
    ----------
    model : pb.Model
        Periodic pybinding model.
    solver : pb.solver.Solver
        Solver attached to `model`.
    states : list of (k, band_index)
        Each tuple gives the wave vector and band index of one state to plot.
    n_cells : int, tuple of int, or None, optional
        See `bloch_wavefunction`.
    representation : {'real', 'imag', 'abs2', 'phase'}, optional
        Quantity mapped to the color scale. Default is 'real'.
    labels : list of str or None, optional
        One label per state, shown in its subplot title. Default is None.
    n_cols : int, optional
        Number of columns used to arrange the stacked states: 1 (default,
        single column) or 2. With 2 columns, the lower half of the
        (energy-sorted) states goes in the left column and the upper half
        in the right column, each ordered bottom-to-top by increasing
        energy, with the shared colorbar placed in between. With an odd
        number of states, the left column gets the extra one.
    radius_AO_max : float or None, optional
        Largest atomic-orbital radius drawn for a site marker, in nm, at the
        reference scale. If None (default), it is computed automatically
        from the model's geometry as (shortest interatomic distance x 0.9) / 2,
        so that orbitals never overlap by more than a 10% margin. Scaled
        down by the same factor as the rest of the figure if the natural
        scale has to shrink to fit the width/height caps.
    n_electrons : float or None, optional
        Number of electrons per unit cell to fill into the bands (2 per
        band/k-point state, spin degeneracy). If given, the title is
        tagged "[occ.]" or "[virt.]" depending on the state's energy
        relative to the Fermi level computed by `fermi_level`. Default is
        None (no tag).
    nmesh_k_fermi : tuple of int, optional
        Number of k-points along each reciprocal direction, used only to
        compute the Fermi level when `n_electrons` is given. Default is
        (250, 250).
    saveFig_path : str, optional
        Folder where the figure is saved. Default is the current folder.
    FigName : str or None, optional
        File name (without extension) to save the figure. Default is None.

    Returns
    -------
    None
        Displays the stacked wavefunction plot.
    """
    if labels is None:
        labels = [None] * len(states)
    if len(labels) != len(states):
        raise ValueError("labels must have the same length as states")
    if n_cols not in (1, 2):
        raise ValueError("n_cols must be 1 or 2")

    def get_values(psi: np.ndarray) -> np.ndarray:
        return {
            "real": np.real(psi),
            "imag": np.imag(psi),
            "abs2": np.abs(psi) ** 2,
            "phase": np.angle(psi),
        }[representation]

    results = []
    for (k, band_index), label in zip(states, labels):
        x, y, _, psi, energy = bloch_wavefunction(model, solver, k, band_index, n_cells)
        results.append((energy, k, band_index, x, y, psi, label))

    results.sort(key=lambda r: r[0])  # increasing energy

    n_states = len(results)
    if n_cols == 1:
        n_rows = n_states
    else:
        n_rows_left = -(-n_states // 2)   # ceil(n_states / 2): left column gets the extra state, if any
        n_rows_right = n_states - n_rows_left
        n_rows = max(n_rows_left, n_rows_right)  # drives the figure's total height

    all_values = np.concatenate([get_values(r[5]) for r in results])
    if representation in ("real", "imag"):
        vmax = np.abs(all_values).max()
        vmin = -vmax
        cmap = "bwr_r"
        cbar_label = {"real": r"Re($\psi_k$) / a.u.", "imag": r"Im($\psi_k$) / a.u."}[representation]
    elif representation == "abs2":
        vmin, vmax = 0.0, all_values.max()
        cmap = "viridis"
        cbar_label = r"$|\psi_k|^2$ / a.u."
    else:  # phase
        vmin, vmax = -np.pi, np.pi
        cmap = "twilight"
        cbar_label = r"arg($\psi_k$) / rad"

    all_x = np.concatenate([r[3] for r in results])
    all_y = np.concatenate([r[4] for r in results])
    x_min, x_max = all_x.min(), all_x.max()
    y_min, y_max = all_y.min(), all_y.max()

    min_row_height = 0.1  # nm, nominal thickness for a flat (1D) row of atoms
    if y_max - y_min < min_row_height:
        y_center = (y_max + y_min) / 2
        y_min, y_max = y_center - min_row_height / 2, y_center + min_row_height / 2

    x_range = x_max - x_min
    y_range = y_max - y_min

    cm = 1 / 2.54
    max_subplot_width = 10 * cm   # 10 cm per column of Bloch functions
    max_total_height = 24 * cm    # 24 cm for the whole stack (per column)
    title_reserve = 1.6 * cm      # fixed vertical room for each subplot's two-line title

    # reference calibration: a 0.1 nm bond is drawn 0.8 cm long, unless the
    # width/height caps force the whole figure to shrink below that
    bond_length_ref = 0.1   # nm
    scale_ref_cm = 0.8      # cm, drawn length of bond_length_ref
    scale_natural = (scale_ref_cm * cm) / bond_length_ref  # inches per nm

    scale = min(
        scale_natural,
        max_subplot_width / x_range,
        (max_total_height - n_rows * title_reserve) / (n_rows * y_range),
    )
    scaling_factor = scale / scale_natural  # how much we had to shrink, <= 1

    col_width = scale * x_range
    plot_height_per_row = scale * y_range
    height_per_row = plot_height_per_row + title_reserve
    fig_height = n_rows * height_per_row

    segments = bond_segments(model, n_cells)
    bond_lengths = [np.linalg.norm(p2 - p1) for p1, p2, _ in segments if np.linalg.norm(p2 - p1) > 1e-9]
    min_bond_length = min(bond_lengths) if bond_lengths else max(x_range, y_range) * 0.1
    if radius_AO_max is None:
        radius_AO_max = 0.45 * min_bond_length  # (shortest bond - 10%) / 2

    radius_AO_eff = radius_AO_max * scaling_factor  # nm, scaled with the figure
    s = np.pi * (radius_AO_max * scale * 72) ** 2  # area in pt^2, for a circle of radius radius_AO_max

    y_label_margin = 1.0 * cm   # room for y-axis label/ticks, left of each column
    cbar_slot = 0.9 * cm        # room for the colorbar box itself
    right_edge_margin = 0.3 * cm

    if n_cols == 1:
        fig_width = y_label_margin + col_width + cbar_slot + right_edge_margin
    else:
        fig_width = 2 * y_label_margin + 2 * col_width + cbar_slot + right_edge_margin

    E_fermi = fermi_level(solver, model.lattice, n_electrons, nmesh_k_fermi) if n_electrons is not None else None
    
    fig = plt.figure(figsize=(fig_width, fig_height))

    def make_column(col_results, left_frac, right_frac):
        gs = mgridspec.GridSpec(
            nrows=len(col_results), ncols=1, figure=fig,
            left=left_frac, right=right_frac, hspace=0.11,
        )
        return [fig.add_subplot(gs[i, 0]) for i in range(len(col_results))]

    def fill_column(axes_col, col_results):
        sc_local = None
        for i, (energy, k, band_index, x, y, psi, label) in enumerate(col_results):
            ax = axes_col[len(col_results) - 1 - i]  # lowest energy at the bottom
            for p1, p2, color in segments:
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, lw=0.8, zorder=1)
            values = get_values(psi)
            sc_local = ax.scatter(
                x, y, c=values, cmap=cmap, vmin=vmin, vmax=vmax,
                s=s, edgecolors="k", linewidths=0.3, zorder=2,
            )
            ax.set_yticks([])
            ax.set_ylabel("y / nm", fontsize=7)
            ax.set_aspect("equal", adjustable="box", anchor="S")
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            ax.tick_params(axis="x", labelsize=7)
            occ_str = ""
            if E_fermi is not None:
                occ_str = " [occ.]" if energy <= E_fermi else " [virt.]"
            label_str = f"{label}, " if label is not None else ""
            ax.set_title(
                f"{label_str}k = {np.round(k, 2)} nm$^{{-1}}$\nband {band_index}, E = {energy:.2f} eV{occ_str}",
                fontsize=6, pad=2,
            )
        for ax in axes_col[:-1]:
            ax.tick_params(axis="x", labelbottom=False)
        axes_col[-1].set_xlabel("x / nm", fontsize=7)
        return sc_local

    if n_cols == 1:
        left_frac = y_label_margin / fig_width
        right_frac = (y_label_margin + col_width) / fig_width
        axes = make_column(results, left_frac, right_frac)
        sc = fill_column(axes, results)
        cbar_left = right_frac
    else:
        left_col_results = results[:n_rows_left]
        right_col_results = results[n_rows_left:]

        left_frac_1 = y_label_margin / fig_width
        right_frac_1 = (y_label_margin + col_width) / fig_width
        axes_left = make_column(left_col_results, left_frac_1, right_frac_1)
        fill_column(axes_left, left_col_results)

        cbar_left = right_frac_1
        left_frac_2 = (right_frac_1 + cbar_slot / fig_width) + y_label_margin / fig_width
        right_frac_2 = left_frac_2 + col_width / fig_width
        axes_right = make_column(right_col_results, left_frac_2, right_frac_2)
        sc = fill_column(axes_right, right_col_results)

    cbar_width, cbar_height = 0.35 * cm, 6.0 * cm
    cbar_ax = fig.add_axes([
        cbar_left + 0.1 * cm / fig_width,
        0.5 - (cbar_height / 2) / fig_height,
        cbar_width / fig_width,
        cbar_height / fig_height,
    ])
    cbar = fig.colorbar(sc, cax=cbar_ax, label=cbar_label)
    cbar.ax.tick_params(labelsize=6)
    cbar.set_label(cbar_label, fontsize=7)

    if FigName is not None:
        save_fig(str(Path(saveFig_path) / f"{FigName}.png"), fig)
    plt.show()

def plot_kmesh(
    lattice: "pb.Lattice",
    nmesh_k: tuple[int, int] = (12, 12),
    decorate: bool = True,
    saveFig_path: str = ".",
    FigName: str | None = None,
) -> None:
    """
    Overlay a Monkhorst-Pack k-point mesh on the Brillouin zone.

    Parameters
    ----------
    lattice : pb.Lattice
        Lattice of the model (used to get the reciprocal vectors and to draw
        the Brillouin zone via `lattice.plot_brillouin_zone`).
    nmesh_k : tuple of int, optional
        Number of k-points along each reciprocal direction. Use a coarse
        mesh here (e.g. the default (12, 12)) to see individual points; the
        much finer meshes used for the DOS or the Fermi level (e.g.
        (250, 250)) would just look like a filled area.
    decorate : bool, optional
        Passed to `lattice.plot_brillouin_zone`: whether to label the
        high-symmetry points. Default is True.
    saveFig_path : str, optional
        Folder where the figure is saved. Default is the current folder.
    FigName : str or None, optional
        File name (without extension) to save the figure. Default is None
        (not saved).

    Returns
    -------
    None
        Displays the Brillouin zone with the sampled k-points overlaid.
    """
    reciprocal_vectors = np.array(lattice.reciprocal_vectors())

    kx, ky, _, _ = MK(reciprocal_vectors, nmesh_k)
    if reciprocal_vectors.shape[0] == 2:
        kx, ky = _fold_to_first_bz_symmetric(kx, ky, reciprocal_vectors, nmesh_k)

    lattice.plot_brillouin_zone(decorate=decorate)
    fig = plt.gcf()
    ax = plt.gca()
    ax.scatter(kx, ky, s=8, color="#2c8586", zorder=3)

    ax.margins(0.10)
    plt.tight_layout()
    # for i in range(len(kx)):
    #     ax.annotate(str(i), (kx[i], ky[i]), fontsize=6, color="black",
    #                 xytext=(2, 2), textcoords="offset points")