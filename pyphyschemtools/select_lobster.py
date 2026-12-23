"""Python port of selectLOBSTER: post-processing of LOBSTER COHP/COOP/pDOS output.

This is a from-scratch Python rewrite of a Fortran tool (selectLOBSTER.f90,
R. Poteau, LPCNO) used to select, integrate and plot COHP/COOP profiles and
projected densities of states (pDOS) from LOBSTER (http://www.cohp.de/)
output files, and to derive atomic charges and magnetic moments from them.

Scope (validated against the original Fortran tool on a real example:
COHP/COOP integration, pDOS band centers/widths/integrated DOS, atomic
s/p/d populations and charges, and PDOSADD fragment sums all match the
Fortran log to the displayed precision):

- parsing of a ``selectLOBSTER.in``-style control file (``PDOS``,
  ``PDOSADD``, ``COHPGENERATOR``/``COHPBETWEEN``, ``ZEFF``, ``GAUSSIAN``
  directives)
- reading COHPCAR.lobster / COOPCAR.lobster, ICOHPLIST.lobster /
  ICOOPLIST.lobster, DOSCAR.lobster, CHARGE.lobster, a plain XYZ
  structure file, and a CoreSurfaceAtoms.dat-style core/surface file
- COHP/COOP profile selection (with optional CORE/SURFACE filtering)
  and Fermi-level integration
- pDOS construction, band centers/bandwidths (with and without the
  Fermi-smearing window), integrated DOS
- ``PDOSADD`` fragment analysis: combined pDOS profiles and per-fragment
  electron counts, charges and magnetic moments, cross-checked against
  LOBSTER's own Mulliken charges when CHARGE.lobster is present
- atomic orbital populations (s/p/d) and charges (``Zeff`` - population),
  and magnetic moments for spin-polarized calculations
- a command-line interface (``main``), usable standalone or installed as
  a console script; pure ``pathlib``/``argparse``, OS-agnostic

Molecular orbitals (``--mo``, ``--pmo``, ``--tmo``): Molden/Jmol export of
the LCAO coefficients and report of the largest AO components of each MO.

Comparison of systems with a reference (``--diff``): matching of atoms with an
``atommap.dat`` file, differences of charges, magnetic moments, band centers
and ICOHP, Jmol files, and adsorption energies from an ``energies.in`` file.

Selection of the pairs of ``COHPGENERATOR`` by hapticity (``BRIDGING n``) and
by environment (``BOUNDTO El n R``) is available.

Not yet ported (left for a later phase): explicit ``ALPHA``/``BETA`` spin
selectors in ``COHPGENERATOR``, ``AVBC`` (average d-band center on
neighbours), ``CN``/generalized-CN calculation. Parallelization for large
files/data volumes is not yet addressed.
"""

from __future__ import annotations

import atexit
import gzip
import io
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "AtomStructure",
    "CoreSurfaceSelection",
    "CohpHeader",
    "Pair",
    "AnalysisSpec",
    "PdosSpec",
    "SelectLobsterInput",
    "DoscarAtomBlock",
    "SelectLobster",
    "read_doscar",
    "read_charge_lobster",
    "read_pair_list",
    "read_outcar_electron_count",
    "read_outcar_gap",
    "read_lobster_spilling",
    "find_band_edge",
    "resolve_custom_window",
    "custom_band_window_metrics",
    "format_atomic_population_table",
    "charge_anomaly_lines",
    "oxidation_score_sum_lines",
    "bond_order_coverage_lines",
    "format_electron_summary",
    "format_magnetic_moment_table",
    "format_fragment_table",
    "format_fragment_bond_table",
    "format_convergence_report",
    "band_center_scan",
    "format_band_center_scan",
    "read_lobster_smearing",
    "resolve_pdos_color",
    "plot_cohp_coop",
    "plot_pdos",
    "plot_all_pdos",
    "plot_all_cohp",
    "plot_pdos_cohp_html",
    "plot_pdos_cohp_figure",
    "read_density_of_energy",
    "write_pdos_cohp_plot_script",
    "jmol_coupling_lines",
    "jmol_script_items",
    "write_jmol_script_files",
    "write_jmol_data_files",
    "lobster_settings_lines",
    "atom_descriptor_table",
    "read_valences",
    "read_oxidation_scores",
    "read_icohplist_pairs",
    "read_icobilist_pairs",
    "TRANSITION_METALS",
    "read_atom_map",
    "read_outcar_energy",
    "read_reactions",
    "parse_reaction",
    "adsorption_energy",
    "ev_to_kcal_per_mol",
    "run_diff",
    "BasisFunction",
    "MolecularOrbitals",
    "read_basis_functions",
    "read_coefficient_matrices",
    "read_eigenval",
    "read_molecular_orbitals",
    "read_vasprun_eigenval",
    "write_molden",
    "mo_report_lines",
    "main",
]

_PAIR_LABEL_RE = re.compile(
    r"No\.(\d+):([A-Za-z]+)(\d+)->([A-Za-z]+)(\d+)\(([-0-9.eE]+)\)"
)
_ATOM_TOKEN_RE = re.compile(r"([A-Za-z]+)(\d+)")
_ORBITAL_KIND_RE = re.compile(r"\d+([SPDF])")


# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------

def _format_duration(seconds: float) -> str:
    """Format a duration in seconds as ``HH:MM:SS mmmms``.

    Delegates to :func:`pyphyschemtools.visualID_Eng.hdelay_ms` when that
    package is installed, so timings printed here match the convention
    used elsewhere in ``pyphyschemtools``. Falls back to an equivalent
    local implementation otherwise (e.g. when running this module
    standalone, outside the package).
    """
    try:
        from pyphyschemtools.visualID_Eng import hdelay_ms

        return hdelay_ms(seconds)
    except ImportError:
        hh = seconds // 3600
        mm = (seconds // 60) - (hh * 60)
        ss = seconds - hh * 3600 - mm * 60
        ms = (seconds - int(seconds)) * 1000
        return f"{hh:02.0f}:{mm:02.0f}:{ss:02.0f} {ms:03.0f}ms"


try:
    from pyphyschemtools.visualID_Eng import color
except ImportError:
    class color:
        """Fallback ANSI color codes, mirroring pyphyschemtools.visualID_Eng.color."""

        CYAN = "\033[96m"
        GREEN = "\033[92m"
        YELLOW = "\033[93m"
        RED = "\033[91m"
        BOLD = "\033[1m"
        OFF = "\033[0m"


# Light grey (256-color palette) for the secondary lines of the report, such as the
# alpha and beta lines of the pDOS analyses. Change the number to adjust the shade.
GREY = "\033[38;5;243m"

# Width of the rules and centered titles of the text report; the widest table
# (Atomic Population) sets it.
REPORT_WIDTH = 111


def _count_decimal_places(token: str) -> int:
    """Return the number of digits after the decimal point in a numeric token."""
    if "." not in token:
        return 0
    return len(token.split(".", 1)[1])


# ---------------------------------------------------------------------------
# Transparent .zip / .gz handling
# ---------------------------------------------------------------------------

def _read_lines(path: str | Path) -> list[str]:
    """Read a text file's lines, transparently decompressing ``.gz`` files."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return f.read().splitlines()


def _find_lobster_file(lobster_dir: Path, name: str) -> Path:
    """Locate a LOBSTER output file, trying a gzip-compressed variant.

    LOBSTER itself, or an archiving step, often leaves large output
    files gzip-compressed (``COHPCAR.lobster.gz`` instead of
    ``COHPCAR.lobster``). This returns whichever of the two exists, so
    callers never need to know which one it is.

    Parameters
    ----------
    lobster_dir : Path
    name : str
        Expected plain file name, e.g. ``"COHPCAR.lobster"``.

    Returns
    -------
    Path

    Raises
    ------
    FileNotFoundError
        If neither the plain nor the ``.gz`` file exists.
    """
    plain = lobster_dir / name
    if plain.exists():
        return plain
    gz = lobster_dir / (name + ".gz")
    if gz.exists():
        return gz
    raise FileNotFoundError(f"Neither {plain} nor {gz} exists.")


def _extract_zip_if_needed(path: Path) -> Path:
    """Resolve a LOBSTER directory, transparently extracting a ``.zip`` archive.

    If ``path`` points to a ``.zip`` file, it is extracted once into a
    fresh temporary directory, cleaned up automatically when the Python
    process exits. Nothing is ever written back into the archive, so
    there is no need to re-zip anything afterwards; this module only
    reads LOBSTER output. If the archive's content sits inside a single
    top-level folder (as is typical), that folder is used directly as
    the effective LOBSTER directory.

    Parameters
    ----------
    path : Path
        A directory (returned unchanged) or a ``.zip`` file.

    Returns
    -------
    Path
    """
    if not (path.is_file() and path.suffix.lower() == ".zip"):
        return path
    tmp_dir = Path(tempfile.mkdtemp(prefix="select_lobster_"))
    atexit.register(shutil.rmtree, tmp_dir, ignore_errors=True)
    with zipfile.ZipFile(path) as zf:
        zf.extractall(tmp_dir)
    entries = [p for p in tmp_dir.iterdir() if not p.name.startswith("__MACOSX")]
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return tmp_dir


def _resolve_relative(path: Path, lobster_dir: Path) -> Path:
    """Join `path` with `lobster_dir` unless it is absolute or already exists."""
    return path if path.is_absolute() or path.exists() else lobster_dir / path


# ---------------------------------------------------------------------------
# Structure and core/surface selection
# ---------------------------------------------------------------------------

_STRUCTURE_COPIES_DIR: Path | None = None  # set by the command line: where CONTCAR.xyz/.cif are written


def _write_xyz_cif_if_missing(contcar_path: Path, structure=None, atoms=None) -> None:
    """Write ``CONTCAR.xyz`` and ``CONTCAR.cif`` next to `contcar_path`,
    from the pymatgen ``Structure`` or ASE ``Atoms`` object already
    parsed by `AtomStructure.from_vasp` (whichever one succeeded) --
    only for whichever of the two files doesn't already exist, never
    overwriting one that's there. Convenience output only (e.g. for
    opening the structure in Jmol alongside the jMol coupling recall
    scripts); best-effort, so a write failure here never breaks the run.
    """
    target = _STRUCTURE_COPIES_DIR or contcar_path.parent
    xyz_path = target / "CONTCAR.xyz"
    cif_path = target / "CONTCAR.cif"
    if xyz_path.exists() and cif_path.exists():
        return
    written = []
    try:
        target.mkdir(parents=True, exist_ok=True)
        if structure is not None:
            if not cif_path.exists():
                structure.to(filename=str(cif_path)); written.append(cif_path.name)
            if not xyz_path.exists():
                from pymatgen.io.xyz import XYZ
                XYZ(structure).write_file(str(xyz_path)); written.append(xyz_path.name)
        elif atoms is not None:
            from ase.io import write as ase_write
            if not cif_path.exists():
                ase_write(str(cif_path), atoms, format="cif"); written.append(cif_path.name)
            if not xyz_path.exists():
                ase_write(str(xyz_path), atoms, format="xyz"); written.append(xyz_path.name)
    except OSError:
        return
    if written:
        # Leading "\n": this runs inside the first _timed_step ("Read
        # CONTCAR/OUTCAR/selectLOBSTER.in"), whose "Starting: ..." line
        # has no trailing newline yet -- break onto a new line first,
        # same convention as the precision note in read_cohp_coop.
        print(f"\n{color.YELLOW}Note: {' and '.join(written)} "
              f"{'were' if len(written) > 1 else 'was'} missing, so "
              f"{'they were' if len(written) > 1 else 'it was'} written "
              f"from {contcar_path.name}.{color.OFF}")


@dataclass
class AtomStructure:
    """Atomic structure read from a plain XYZ-formatted file.

    Parameters
    ----------
    symbols : list of str
        Element symbol of each atom. Index 0 of this list corresponds to
        atom number 1 in selectLOBSTER's 1-indexed convention (used
        throughout ICOHPLIST, COHPCAR pair labels and the control file).
    xyz : numpy.ndarray
        Cartesian coordinates, shape ``(n_atoms, 3)``, in angstrom.
    title : str
        Title line of the XYZ file.
    """

    symbols: list[str]
    xyz: np.ndarray
    title: str = ""

    @classmethod
    def from_xyz(cls, path: str | Path) -> "AtomStructure":
        """Read a structure from an XYZ-formatted file.

        Parameters
        ----------
        path : str or Path
            Path to the structure file. In the original tool this is
            ``CONTCAR.xyz``: a plain XYZ file (not the VASP POSCAR/CONTCAR
            format), typically produced by an external converter.

        Returns
        -------
        AtomStructure
        """
        lines = _read_lines(path)
        n_atoms = int(lines[0].split()[0])
        title = lines[1]
        symbols: list[str] = []
        xyz = np.zeros((n_atoms, 3))
        for i in range(n_atoms):
            parts = lines[2 + i].split()
            symbols.append(parts[0])
            xyz[i] = [float(parts[1]), float(parts[2]), float(parts[3])]
        return cls(symbols=symbols, xyz=xyz, title=title)

    @classmethod
    def from_vasp(cls, path: str | Path) -> "AtomStructure":
        """Read a structure from a native VASP POSCAR/CONTCAR file.

        Tries `pymatgen <https://pymatgen.org/>`_ first, falling back to
        `ASE <https://wiki.fysikk.uio.no/ase/>`_ if pymatgen is not
        installed. Neither package is a hard dependency of this module;
        the import is only attempted when this method is actually called.

        Atom order is preserved as written in the file, which is the
        order LOBSTER itself uses for 1-indexed atom numbering (COHPCAR
        pair labels, ICOHPLIST, DOSCAR), since LOBSTER is run on the same
        VASP structure.

        Side effect: writes ``CONTCAR.xyz`` and ``CONTCAR.cif`` next to
        `path`, for whichever of the two isn't already there (see
        `_write_xyz_cif_if_missing`) -- a convenience so a structure
        file is on hand for Jmol without a separate conversion step.

        Parameters
        ----------
        path : str or Path
            Path to the POSCAR/CONTCAR file.

        Returns
        -------
        AtomStructure

        Raises
        ------
        ImportError
            If neither pymatgen nor ASE is installed.
        """
        path = Path(path)
        try:
            from pymatgen.core import Structure

            structure = Structure.from_file(str(path))
            symbols = [str(site.specie) for site in structure]
            xyz = np.asarray(structure.cart_coords)
            _write_xyz_cif_if_missing(path, structure=structure)
            return cls(symbols=symbols, xyz=xyz, title=path.name)
        except ImportError:
            pass
        try:
            from ase.io import read as ase_read

            atoms = ase_read(str(path), format="vasp")
            symbols = list(atoms.get_chemical_symbols())
            xyz = np.asarray(atoms.get_positions())
            _write_xyz_cif_if_missing(path, atoms=atoms)
            return cls(symbols=symbols, xyz=xyz, title=path.name)
        except ImportError as exc:
            raise ImportError(
                "Reading a native VASP POSCAR/CONTCAR file requires pymatgen "
                "or ASE, and neither is installed. Install one of them "
                "(e.g. 'pip install pymatgen'), or convert the file to a "
                "plain XYZ (CONTCAR.xyz) and use AtomStructure.from_xyz "
                "instead."
            ) from exc

    @classmethod
    def from_file(cls, path: str | Path) -> "AtomStructure":
        """Read a structure, auto-detecting plain-XYZ vs. native VASP format.

        A plain XYZ file's first line holds a single integer (the atom
        count); any other first line is read as a native VASP
        POSCAR/CONTCAR file via :meth:`from_vasp`.

        Parameters
        ----------
        path : str or Path

        Returns
        -------
        AtomStructure
        """
        path = Path(path)
        first_tokens = path.read_text().splitlines()[0].split()
        is_xyz = False
        if len(first_tokens) == 1:
            try:
                int(first_tokens[0])
                is_xyz = True
            except ValueError:
                is_xyz = False
        return cls.from_xyz(path) if is_xyz else cls.from_vasp(path)

    @property
    def n_atoms(self) -> int:
        return len(self.symbols)

    def distance(self, i: int, j: int) -> float:
        """Euclidean distance between two atoms, 1-indexed."""
        return float(np.linalg.norm(self.xyz[i - 1] - self.xyz[j - 1]))

    def neighbor_counts(self, center: str, neighbor: str, r_max: float) -> np.ndarray:
        """Count the neighbors of a given element around each atom of another.

        The distance is the plain Euclidean distance (no periodic
        images), as in the Fortran tool, which is appropriate for an
        isolated nanoparticle.

        Parameters
        ----------
        center : str
            Element symbol of the atoms for which neighbors are counted
            (case-insensitive).
        neighbor : str
            Element symbol of the atoms that are counted.
        r_max : float
            Distance cutoff / Angstrom; neighbors satisfy ``R <= r_max``.

        Returns
        -------
        numpy.ndarray of int, shape (n_atoms,)
            Number of neighbors for each atom whose element is `center`,
            0 for all the other atoms. Index ``k`` refers to atom ``k + 1``.
        """
        sym = np.array([x.upper() for x in self.symbols])
        is_c = sym == center.upper()
        is_n = sym == neighbor.upper()
        dist = np.linalg.norm(self.xyz[:, None, :] - self.xyz[None, :, :], axis=-1)
        close = (dist <= r_max) & ~np.eye(len(sym), dtype=bool)
        counts = (close & is_n[None, :]).sum(axis=1)
        return np.where(is_c, counts, 0).astype(int)


@dataclass
class CoreSurfaceSelection:
    """Core / surface atom indices for a nanoparticle.

    Read from an externally produced ``CoreSurfaceAtoms.dat`` file (e.g.
    generated with pynanomatbuilder from a metal-only structure file);
    this module only reads it, it does not derive core/surface atoms
    itself.

    Parameters
    ----------
    core : numpy.ndarray
        1-indexed atom numbers belonging to the particle core.
    surface : numpy.ndarray
        1-indexed atom numbers belonging to the particle surface.
    """

    core: np.ndarray
    surface: np.ndarray

    @classmethod
    def from_file(cls, path: str | Path) -> "CoreSurfaceSelection":
        """Read a CoreSurfaceAtoms.dat-style file.

        Expected layout: a header line, a count line, that many atom
        indices (core), then a header line, a count line, that many atom
        indices (surface).
        """
        lines = [l for l in _read_lines(path) if l.strip()]
        li = 1
        n_core = int(lines[li]); li += 1
        core = np.array([int(lines[li + k]) for k in range(n_core)], dtype=int)
        li += n_core
        li += 1  # header line before surface count
        n_surface = int(lines[li]); li += 1
        surface = np.array([int(lines[li + k]) for k in range(n_surface)], dtype=int)
        return cls(core=core, surface=surface)


# ---------------------------------------------------------------------------
# COHPCAR.lobster / COOPCAR.lobster
# ---------------------------------------------------------------------------

@dataclass
class CohpHeader:
    """Header metadata shared by COHPCAR.lobster and COOPCAR.lobster.

    Attributes
    ----------
    n_pairs : int
        Number of pair entries including the leading "Average" entry
        (so there are ``n_pairs - 1`` actual atom pairs).
    n_spin : int
        1 for a spin-unpolarized calculation, 2 for spin-polarized.
    n_bands : int
        Number of energy points.
    e_start, e_end, e_fermi : float
        Bottom and top of the energy window, and the Fermi energy, in eV
        (LOBSTER shifts energies so that the Fermi level lies near 0 eV).
    pair_labels : list of tuple
        One ``(atom1_symbol, atom1_index, atom2_symbol, atom2_index, rij)``
        tuple per actual pair (``n_pairs - 1`` entries).
    energies : numpy.ndarray
        Energy grid, shape ``(n_bands,)``.
    delta_e : float
        Energy step.
    n_bands_f : int
        Number of bands with energy <= e_fermi.
    n_bands_f_smearing : int
        Number of bands with energy <= e_fermi + gsw (Gaussian smearing
        half-width, from the ``GAUSSIAN`` directive, default 0.2 eV).
    """

    n_pairs: int
    n_spin: int
    n_bands: int
    e_start: float
    e_end: float
    e_fermi: float
    pair_labels: list[tuple[str, int, str, int, float]]
    energies: np.ndarray = field(repr=False)
    delta_e: float = 0.0
    n_bands_f: int = 0
    n_bands_f_smearing: int = 0
    decimal_places: int = 5
    gsw: float = 0.2
    n_bands_int: int = -1
    n_bands_int_smearing: int = -1
    int_level: float = float("nan")
    int_level_smearing: float = float("nan")

    @classmethod
    def from_file(cls, path: str | Path, gsw: float = 0.2) -> "CohpHeader":
        """Parse the header of a COHPCAR.lobster / COOPCAR.lobster file.

        Parameters
        ----------
        path : str or Path
            Path to the file.
        gsw : float, default 0.2
            Gaussian smearing half-width in eV (the ``GAUSSIAN`` value
            from the control file).
        """
        lines = _read_lines(path)
        tokens = lines[1].split()
        n_pairs, n_spin, n_bands = int(tokens[0]), int(tokens[1]), int(tokens[2])
        e_start, e_end, e_fermi = float(tokens[3]), float(tokens[4]), float(tokens[5])
        pair_labels = []
        for k in range(n_pairs - 1):
            m = _PAIR_LABEL_RE.match(lines[3 + k].strip())
            if not m:
                raise ValueError(f"Unexpected pair-label line: {lines[3 + k]!r}")
            pair_labels.append(
                (m.group(2), int(m.group(3)), m.group(4), int(m.group(5)), float(m.group(6)))
            )
        delta_e = (e_end - e_start) / n_bands
        energies = e_start + np.arange(n_bands) * delta_e
        n_bands_f = int(np.sum(energies <= e_fermi))
        n_bands_f_smearing = int(np.sum(energies <= e_fermi + gsw))
        # Decimal places actually written by LOBSTER (controlled by its own
        # ``useDecimalPlaces`` lobsterin keyword, default 5) -- read straight
        # from the raw text of the first data row, since parsing with
        # float() would lose that information.
        n_header_lines = 2 + n_pairs
        decimal_places = _count_decimal_places(lines[n_header_lines].split()[0])
        return cls(
            n_pairs=n_pairs, n_spin=n_spin, n_bands=n_bands,
            e_start=e_start, e_end=e_end, e_fermi=e_fermi,
            pair_labels=pair_labels, energies=energies, delta_e=delta_e,
            n_bands_f=n_bands_f, n_bands_f_smearing=n_bands_f_smearing,
            decimal_places=decimal_places, gsw=gsw,
            n_bands_int=n_bands_f, n_bands_int_smearing=n_bands_f_smearing,
            int_level=e_fermi, int_level_smearing=e_fermi + gsw,
        )

    def use_energy_grid(self, shifted: np.ndarray) -> bool:
        """Replace the grid rebuilt from the header by the energies LOBSTER wrote.

        The header of ``COHPCAR.lobster`` gives the first and last energies
        with few decimals, so the evenly spaced grid built from them can be
        off by up to one step. ``DOSCAR.lobster`` and ``DensityOfEnergy.lobster``
        list the energies themselves, relative to the Fermi level.

        Parameters
        ----------
        shifted : numpy.ndarray
            First column of one of these files, ``E - E_F``, shape ``(n_bands,)``.

        Returns
        -------
        bool
            True if the grid was replaced. It is kept as it is when the length
            differs, the energies are not increasing or they depart from the
            header grid by more than two steps.
        """
        shifted = np.asarray(shifted, dtype=float)
        if shifted.shape != (self.n_bands,) or self.n_bands < 2 or not np.all(np.diff(shifted) > 0):
            return False
        energies = shifted + self.e_fermi
        if np.abs(energies - self.energies).max() > 2.0 * abs(self.delta_e):
            return False
        self.energies = energies
        self.delta_e = float((energies[-1] - energies[0]) / (self.n_bands - 1))
        self.n_bands_f = int(np.sum(self.energies <= self.e_fermi))
        self.n_bands_f_smearing = int(np.sum(self.energies <= self.e_fermi + self.gsw))
        self.set_integration_level(self.int_level - self.e_fermi)
        return True

    def set_integration_level(self, shift: float) -> None:
        """Integrate the pDOS up to ``e_fermi + shift`` instead of ``e_fermi``.

        Only the integration of the projected DOS (populations, charges,
        electron counts, band centers of the occupied window) uses this
        level; the COHP integration and every energy reference keep the
        Fermi level of VASP.

        Parameters
        ----------
        shift : float
            Offset in eV from the Fermi level (positive: above it).
        """
        level = self.e_fermi + shift
        self.n_bands_int = int(np.sum(self.energies <= level))
        self.n_bands_int_smearing = int(np.sum(self.energies <= level + self.gsw))
        self.int_level = level
        self.int_level_smearing = level + self.gsw

    def read_data(self, path: str | Path) -> np.ndarray:
        """Read the per-band COHP/COOP data block of this file.

        Returns
        -------
        numpy.ndarray
            Shape ``(n_bands, n_spin, n_pairs, 2)``; the last axis holds
            ``[value, integrated_value]``; pair index 0 is the "Average"
            column, pair index ``p`` (``p >= 1``) corresponds to
            ``pair_labels[p - 1]``.
        """
        n_header_lines = 2 + self.n_pairs
        raw = np.loadtxt(path, skiprows=n_header_lines)
        data = raw[:, 1:].reshape(self.n_bands, self.n_spin, self.n_pairs, 2)
        return data

    def summary_lines(self) -> list[str]:
        """Human-readable recall of this run's energy window and spin state.

        Reproduces the original Fortran tool's header printout.

        Returns
        -------
        list of str
        """
        return [
            "Spin Polarized DFT calculation" if self.n_spin == 2
            else "Spin-unpolarized DFT calculation",
            "Energy is shifted in Lobster such that the Fermi level lies at 0 eV",
            f"Fermi energy: {self.e_fermi:7.2f} eV / {self.n_bands_f} bands",
            f"Bottom of energy: {self.e_start:8.2f} eV",
            f"Energy step: {self.delta_e:7.5f} eV / {self.n_bands} bands",
            f"Top of energy: {self.e_end:8.2f} eV",
            "By default, COHP and COOP profiles are shifted to the Fermi energy",
        ]


@dataclass
class Pair:
    """One atom pair as listed in ICOHPLIST.lobster / ICOOPLIST.lobster."""

    atom1_symbol: str
    atom1_index: int
    atom2_symbol: str
    atom2_index: int
    rij: float


def read_pair_list(path: str | Path, n_spin: int, n_pairs: int) -> np.ndarray:
    """Read ICOHPLIST.lobster or ICOOPLIST.lobster.

    Parameters
    ----------
    path : str or Path
    n_spin : int
    n_pairs : int
        Number of actual pairs (``CohpHeader.n_pairs - 1``).

    Returns
    -------
    numpy.ndarray
        Shape ``(n_spin, n_pairs)``, the ICOHP (or ICOOP) value read
        directly from the file for each spin channel and pair, in the
        same pair order as ``CohpHeader.pair_labels``.
    """
    rows = []
    for line in _read_lines(path):
        tokens = line.split()
        if len(tokens) >= 8 and tokens[0].isdigit():
            rows.append(tokens)
    values = np.zeros((n_spin, n_pairs))
    if len(rows) == n_pairs:
        # LOBSTER 6 layout: one row per pair, one column per spin
        for p, tokens in enumerate(rows):
            for s in range(n_spin):
                values[s, p] = float(tokens[len(tokens) - n_spin + s])
    elif len(rows) >= n_pairs * n_spin:
        # older layout: one block of n_pairs rows per spin channel
        for s in range(n_spin):
            for p in range(n_pairs):
                values[s, p] = float(rows[s * n_pairs + p][-1])
    else:
        raise ValueError(
            f"{path}: found {len(rows)} data rows, expected {n_pairs} "
            f"(or {n_pairs * n_spin} for {n_spin} spin blocks)."
        )
    return values


_INDEX_TOKEN_RE = re.compile(r"^\(\d+\)$")


_DISPLAY_NOISE_RE = re.compile(r"\b(?:color|alpha)\s+\S+", re.IGNORECASE)


def _display_comment(line: str) -> str:
    """Control-file line as shown in reports and plot titles.

    Drops the ``color <value>`` and ``alpha <value>`` tokens, which only
    matter for plotting and clutter the text output. A trailing
    ``! comment`` is left untouched.

    Parameters
    ----------
    line : str
        A control-file line, possibly ending with a ``!`` comment.

    Returns
    -------
    str
        The line without those two tokens and with single spaces.
    """
    head, sep, tail = line.partition("!")
    head = " ".join(_DISPLAY_NOISE_RE.sub("", head).split())
    return f"{head} {sep}{tail}".rstrip() if sep else head


_CONTROL_FILE_CONTEXT = ""          # path of the control file being read, for the warnings
_CONTROL_FILE_WARNED: set[str] = set()


def _warn_control_file(message: str) -> None:
    """Print a non-fatal control-file parsing warning, in red, to stderr.

    Used for a control-file syntax slip (a misspelled keyword, say)
    that doesn't prevent the rest of the line -- or the run -- from
    being processed: the line's recognised tokens are still applied,
    and only the ones that weren't understood are flagged. The warning
    names the control file (with its folder) and is printed once.
    """
    text = f"{message} [{_CONTROL_FILE_CONTEXT}]" if _CONTROL_FILE_CONTEXT else message
    if text in _CONTROL_FILE_WARNED:
        return
    _CONTROL_FILE_WARNED.add(text)
    print(f"\033[91mWarning: {text}\033[0m", file=sys.stderr)


def _strip_inline_comment(line: str) -> str:
    """Cut a line off at its first ``!`` outside of a quoted string."""
    in_quotes = False
    for i, ch in enumerate(line):
        if ch == '"':
            in_quotes = not in_quotes
        elif ch == "!" and not in_quotes:
            return line[:i]
    return line


def _tokenize(line: str) -> list[str]:
    """Split a control-file line into tokens, keeping a quoted ``"..."`` as one token.

    Falls back to a plain whitespace split (with a warning) if the
    line has unbalanced quotes.
    """
    try:
        return shlex.split(line)
    except ValueError as exc:
        _warn_control_file(f"{line!r}: {exc}; falling back to a plain whitespace split.")
        return line.split()


# ---------------------------------------------------------------------------
# selectLOBSTER.in control-file parser
# ---------------------------------------------------------------------------

@dataclass
class AnalysisSpec:
    """One ``COHPGENERATOR`` / ``COHPBETWEEN`` directive.

    Attributes
    ----------
    averaged : bool
        If True, the plotted profile is divided by the number of
        selected pairs (``AVERAGE``/``AV`` sets it to True). The default
        is False: the profile is the sum over the selected pairs, so
        ``NOAVERAGE``/``NOAV`` is accepted but no longer needed.
        Integrated values are always also reported per-interaction
        (divided by the number of selected pairs), independently of
        this flag.
    bridging : int or None
        ``BRIDGING n``: keep only the pairs whose second-type atom has
        exactly ``n`` neighbors of the first type within ``r_to``
        (``n = 1`` terminal, 2 for mu2, 3 for mu3).
    boundto : str or None
        ``BOUNDTO El n R``: keep only the pairs whose second-type atom
        has exactly ``n`` neighbors of element ``El`` within ``R``, and
        whose first-type atom has none. Mutually exclusive with
        ``BRIDGING``.
    boundto_n, boundto_r : int, float
        Number of neighbors and distance cutoff / Angstrom of ``BOUNDTO``.
    """

    comment: str
    r_from: float
    r_to: float
    type1: str
    type2: str
    core1: bool = False
    surface1: bool = False
    core2: bool = False
    surface2: bool = False
    averaged: bool = False
    color: str | None = None
    legend: str | None = None
    alpha: float = 0.5  # fill opacity (0-1); ALPHA <0-100> directive, default 50%
    bridging: int | None = None
    boundto: str | None = None
    boundto_n: int = 0
    boundto_r: float = 0.0


@dataclass
class PdosSpec:
    """One ``PDOS`` or ``PDOSADD`` directive from the control file.

    A ``PDOSADD`` directive (``add_refs`` not None) does not select atoms
    itself: it names earlier ``PdosSpec`` entries (1-indexed, in the order
    they appear in ``SelectLobsterInput.pdos_specs``, exactly as written
    after the ``PDOSADD`` keyword) whose pDOS profiles are summed, and
    whose atoms are pooled into one fragment for the charge/magnetic
    moment analysis.
    """

    comment: str
    at1: int | None = None
    at2: int | None = None
    explicit_list: list[int] | None = None
    core: bool = False
    surface: bool = False
    type_symbol: str | None = None
    orbitals: list[str] = field(default_factory=list)
    band_center: bool = False
    add_refs: list[int] | None = None
    color: str | None = None
    max_atom: int | None = None  # atoms above this number are ignored (--diff reference)
    atom_translation: dict[int, int] | None = None  # atom numbers of the control file -> of this run (--reaction)
    set_emin: float | None = None
    set_emax: float | None = None
    int_emin: str | None = None
    int_emax: str | None = None
    search4_target: float | None = None
    legend: str | None = None
    plot_band_center: bool = False
    plot_band_width: bool = False
    alpha_explicit: bool = False  # True when an ALPHA keyword was written (else PDOSCOLORS translucency applies)
    alpha: float = 0.5  # fill opacity (0-1); ALPHA <0-100> directive, default 50%

    def has_custom_window(self) -> bool:
        """True if this spec narrows the band-center window via ``SET_EMIN``/``SET_EMAX``/``INT``/``SEARCH4``."""
        return not all(
            v is None for v in (self.set_emin, self.set_emax, self.int_emin, self.int_emax, self.search4_target)
        )

    def atom_indices(
        self,
        core_surface: CoreSurfaceSelection | None = None,
        all_specs: list["PdosSpec"] | None = None,
        symbols: list[str] | None = None,
    ) -> np.ndarray:
        """Resolve this spec's atom selector to a sorted array of 1-indexed atom numbers.

        If ``max_atom`` is set (reference of a ``--diff`` run, which can be
        smaller than the system), the atoms above it are dropped.
        """
        try:
            atoms = self._atom_indices(core_surface, all_specs, symbols)
        except ValueError:
            if self.max_atom is None:
                raise
            return np.array([], dtype=int)  # reference without a core/surface file
        if self.max_atom is not None:
            atoms = atoms[atoms <= self.max_atom]
        return atoms

    def _atom_indices(
        self,
        core_surface: CoreSurfaceSelection | None = None,
        all_specs: list["PdosSpec"] | None = None,
        symbols: list[str] | None = None,
    ) -> np.ndarray:
        """Unclipped selector resolution (see `atom_indices`).

        Parameters
        ----------
        core_surface : CoreSurfaceSelection, optional
            Required if this spec (or, for a PDOSADD spec, any spec it
            references) uses a ``CORE``/``SURFACE`` selector.
        all_specs : list of PdosSpec, optional
            Required if this is a PDOSADD spec: the full, ordered list of
            specs it may reference (``SelectLobsterInput.pdos_specs``).
        symbols : list of str, optional
            Required if this spec uses a ``TYPE`` selector: the
            structure's element symbols, 0-indexed (``AtomStructure.symbols``).
        """
        if self.add_refs is not None:
            if all_specs is None:
                raise ValueError("PDOSADD spec needs all_specs to resolve its references")
            atoms = set()
            for ref in self.add_refs:
                atoms.update(
                    all_specs[ref - 1].atom_indices(core_surface, all_specs, symbols).tolist()
                )
            return np.array(sorted(atoms), dtype=int)
        if self.explicit_list is not None:
            return self._translated(np.array(self.explicit_list, dtype=int))
        if self.type_symbol is not None:
            if symbols is None:
                raise ValueError("TYPE selector used but no structure symbols were provided")
            return np.array(
                [i + 1 for i, s in enumerate(symbols) if s.upper() == self.type_symbol],
                dtype=int,
            )
        if self.core:
            if core_surface is None:
                raise ValueError("CORE selector used but no CoreSurfaceSelection was provided")
            return core_surface.core
        if self.surface:
            if core_surface is None:
                raise ValueError("SURFACE selector used but no CoreSurfaceSelection was provided")
            return core_surface.surface
        return self._translated(np.arange(self.at1, self.at2 + 1))

    def _translated(self, atoms: np.ndarray) -> np.ndarray:
        """Atom numbers of the control file seen from this run (``--reaction``).

        The control file of a reaction uses the numbering of the product. A reactant
        has its own numbering, so the atoms that are listed by number are translated
        through the atom map, and those without counterpart are dropped.
        """
        if self.atom_translation is None:
            return atoms
        return np.array(sorted({self.atom_translation[int(a)] for a in atoms
                                if int(a) in self.atom_translation}), dtype=int)


def _element(atom_token: str) -> str:
    """Strip the trailing atom index from a token like 'C2' -> 'C'."""
    m = _ATOM_TOKEN_RE.match(atom_token)
    return m.group(1).upper() if m else atom_token.upper()


class SelectLobsterInput:
    """Parsed selectLOBSTER.in control file.

    Attributes
    ----------
    analysis_specs : list of AnalysisSpec
    pdos_specs : list of PdosSpec
    zeff : dict
        Element symbol (upper case) -> effective valence charge, from
        ``ZEFF`` directives.
    gaussian_width : float or None
        Gaussian smearing half-width in eV, from the ``GAUSSIAN``
        directive when it is a number. None if absent or if the directive
        is ``GAUSSIAN auto`` or ``GAUSSIAN lobster``: `SelectLobster.read_inputs`
        then takes the value used by LOBSTER (``lobsterout``/``lobsterin``)
        as a starting point, and `SelectLobster.optimise_gaussian` replaces
        it in the ``auto`` mode.
    gaussian_mode : {"auto", "lobster", "value"} or None
        How the integration offset is chosen: ``auto`` optimises it by
        electron conservation (default when the directive is absent),
        ``lobster`` uses the smearing width of LOBSTER, ``value`` a number.
    plot_emin, plot_emax : float or None
        Default energy-axis bounds for a combined plot, from the
        ``EMIN``/``EMAX`` directives (a new "PLOT" section, so far
        holding just these two). Bare, absolute energies -- not
        rescaled with respect to ``E_Fermi`` -- same convention as
        ``SET_EMIN``/``SET_EMAX`` on a ``PDOS`` line. None if absent.
    """

    def __init__(self) -> None:
        self.analysis_specs: list[AnalysisSpec] = []
        self.pdos_specs: list[PdosSpec] = []
        self.zeff: dict[str, float] = {}
        self.gaussian_width: float | None = None
        self.gaussian_mode: str | None = None
        self.plot_emin: float | None = None
        self.plot_emax: float | None = None
        self.pdos_palette: str | None = None        # PDOSCOLORS jmol | avogadro | default
        self.pdos_translucency: float | None = None  # PDOSCOLORS ... translucency <0-100>

    @classmethod
    def from_file(cls, path: str | Path) -> "SelectLobsterInput":
        """Parse a selectLOBSTER.in-style control file.

        Recognised keywords: ``PDOS``, ``PDOSADD``, ``COHPGENERATOR``/
        ``COHPBETWEEN``, ``ZEFF``, ``GAUSSIAN``, ``EMIN``/``EMAX``.
        Other unrecognised keywords (``AVBC``, ``CN``, ``BRI``,
        ``BOUNDTO``) are silently skipped for now. A line with a
        misspelled or unknown sub-keyword (e.g. ``lgend`` instead of
        ``legend``) prints a red warning but does not stop parsing --
        the rest of that line, and the rest of the file, are still
        processed.

        As in the original tool, every ``PDOSADD`` directive must appear
        after the ``PDOS`` directives it references: ``PdosSpec.add_refs``
        indices are 1-based positions in the unified, as-parsed
        ``pdos_specs`` list.
        """
        global _CONTROL_FILE_CONTEXT
        self = cls()
        _CONTROL_FILE_CONTEXT = str(Path(path).resolve())
        for raw_line in _read_lines(path):
            line = _strip_inline_comment(raw_line).strip()
            if not line or line.startswith("!"):
                continue
            tokens = _tokenize(line)
            if not tokens:
                continue
            key = tokens[0].upper()
            if key == "GAUSSIAN":
                word = tokens[1].lower()
                if word in ("auto", "lobster"):
                    self.gaussian_mode = word
                else:
                    self.gaussian_width = float(tokens[1])
                    self.gaussian_mode = "value"
            elif key == "ZEFF":
                self.zeff[tokens[1].upper()] = float(tokens[2])
            elif key == "PDOSCOLORS":
                self._parse_pdoscolors(line, tokens)
            elif key == "EMIN":
                self.plot_emin = float(tokens[1])
            elif key == "EMAX":
                self.plot_emax = float(tokens[1])
            elif key in ("COHPGENERATOR", "COHPBETWEEN"):
                self.analysis_specs.append(self._parse_analysis(line, tokens))
            elif key == "PDOS":
                self.pdos_specs.append(self._parse_pdos(line, tokens))
            elif key == "PDOSADD":
                spec = self._parse_pdosadd(line, tokens)
                # Keep the trailing "! comment" (stripped for parsing) so the
                # report can show what the fragment is.
                spec.comment = _display_comment(raw_line.strip())
                self.pdos_specs.append(spec)
        _CONTROL_FILE_CONTEXT = ""
        return self

    def _parse_pdoscolors(self, line: str, tokens: list[str]) -> None:
        """``PDOSCOLORS [jmol|rasmol|avogadro|default] [translucency <0-100>]``."""
        k = 1
        while k < len(tokens):
            word = tokens[k].lower()
            if word in ("jmol", "rasmol", "avogadro", "default"):
                self.pdos_palette = word; k += 1
            elif word == "translucency" and k + 1 < len(tokens):
                try:
                    value = float(tokens[k + 1])
                    if not 0.0 <= value <= 100.0:
                        raise ValueError
                except ValueError:
                    _warn_control_file(f"translucency must be a number from 0 to 100 in {line.strip()!r}")
                else:
                    self.pdos_translucency = value
                k += 2
            else:
                _warn_control_file(f"unrecognized token {tokens[k]!r} in {line.strip()!r}; expected "
                                   "jmol, rasmol, avogadro, default or translucency <0-100>")
                k += 1

    @staticmethod
    def _parse_analysis(line: str, tokens: list[str]) -> AnalysisSpec:
        spec = AnalysisSpec(comment=_display_comment(line), r_from=0.0, r_to=0.0, type1="", type2="")
        n_types_found = 0
        unrecognized: list[str] = []
        k = 1
        while k < len(tokens):
            tok = tokens[k].upper()
            if tok == "FROM":
                spec.r_from = float(tokens[k + 1]); k += 2
            elif tok == "TO":
                spec.r_to = float(tokens[k + 1]); k += 2
            elif tok == "TYPE":
                n_types_found += 1
                qualifier = tokens[k + 2].upper() if k + 2 < len(tokens) else ""
                if n_types_found == 1:
                    spec.type1 = tokens[k + 1].upper()
                    spec.core1 = qualifier == "CORE"
                    spec.surface1 = qualifier == "SURFACE"
                else:
                    spec.type2 = tokens[k + 1].upper()
                    spec.core2 = qualifier == "CORE"
                    spec.surface2 = qualifier == "SURFACE"
                k += 2
            elif tok.startswith("NOAV"):
                spec.averaged = False; k += 1
            elif tok.startswith("AWV") or tok.startswith("AV"):
                spec.averaged = True; k += 1
            elif tok in ("CORE", "SURFACE"):
                # Already consumed as the preceding TYPE's qualifier lookahead;
                # just skip over it here without flagging it as unrecognized.
                k += 1
            elif tok.startswith("BRI"):
                spec.bridging = int(tokens[k + 1]); k += 2
            elif tok.startswith("BOU"):
                spec.boundto = tokens[k + 1].upper()
                spec.boundto_n = int(tokens[k + 2])
                spec.boundto_r = float(tokens[k + 3]); k += 4
            elif tok == "COLOR":
                spec.color = tokens[k + 1]; k += 2
            elif tok == "LEGEND":
                spec.legend = tokens[k + 1]; k += 2
            elif tok == "ALPHA":
                spec.alpha = float(tokens[k + 1]) / 100.0; spec.alpha_explicit = True; k += 2
            else:
                unrecognized.append(tokens[k]); k += 1
        if unrecognized:
            _warn_control_file(f"unrecognized token(s) in {line.strip()!r}: {', '.join(unrecognized)}")
        return spec

    @staticmethod
    def _parse_pdos(line: str, tokens: list[str]) -> PdosSpec:
        spec = PdosSpec(comment=_display_comment(line))
        unrecognized: list[str] = []
        k = 1
        while k < len(tokens):
            tok = tokens[k].upper()
            if _INDEX_TOKEN_RE.match(tok):
                # The Fortran-style "(N)" set-numbering label; not meaningful content.
                k += 1
            elif tok == "FROM":
                spec.at1 = int(tokens[k + 1]); k += 2
            elif tok == "TO":
                spec.at2 = int(tokens[k + 1]); k += 2
            elif tok in ("OA", "AO"):
                n_oa = int(tokens[k + 1])
                spec.orbitals = [t.upper() for t in tokens[k + 2: k + 2 + n_oa]]
                k += 2 + n_oa
            elif tok == "BC":
                spec.band_center = True; k += 1
            elif tok == "PLOTC":
                spec.plot_band_center = True; k += 1
            elif tok == "PLOTW":
                spec.plot_band_width = True; k += 1
            elif tok == "CORE":
                spec.core = True; k += 1
            elif tok == "SURFACE":
                spec.surface = True; k += 1
            elif tok == "LIST":
                n = int(tokens[k + 1])
                spec.explicit_list = [int(t) for t in tokens[k + 2: k + 2 + n]]
                k += 2 + n
            elif tok == "TYPE":
                spec.type_symbol = tokens[k + 1].upper()
                k += 2
            elif tok == "COLOR":
                spec.color = tokens[k + 1]
                k += 2
            elif tok == "LEGEND":
                spec.legend = tokens[k + 1]
                k += 2
            elif tok == "ALPHA":
                spec.alpha = float(tokens[k + 1]) / 100.0
                spec.alpha_explicit = True
                k += 2
            elif tok == "SET_EMAX":
                # As in the original Fortran, tokens are applied in order and
                # the last one wins: a SET_EMAX after INT overrides its end.
                spec.set_emax = float(tokens[k + 1]); spec.int_emax = None; k += 2
            elif tok == "SET_EMIN":
                spec.set_emin = float(tokens[k + 1]); spec.int_emin = None; k += 2
            elif tok == "SEARCH4":
                spec.search4_target = float(tokens[k + 1]); k += 2
            elif tok == "INT":
                spec.int_emin = tokens[k + 1].upper()
                spec.int_emax = tokens[k + 2].upper()
                spec.set_emin = None; spec.set_emax = None  # a later INT overrides earlier SET_*
                k += 3
            else:
                unrecognized.append(tokens[k]); k += 1
        if unrecognized:
            _warn_control_file(f"unrecognized token(s) in {line.strip()!r}: {', '.join(unrecognized)}")
        return spec

    @staticmethod
    def _parse_pdosadd(line: str, tokens: list[str]) -> PdosSpec:
        refs: list[int] = []
        unrecognized: list[str] = []
        for tok in tokens[1:]:
            if tok.startswith("!") or tok.upper() in ("COLOR", "LEGEND", "ALPHA"):
                break
            try:
                refs.append(int(tok))
            except ValueError:
                unrecognized.append(tok)
        lower_tokens = [t.lower() for t in tokens]
        color = tokens[lower_tokens.index("color") + 1] if "color" in lower_tokens else None
        legend = tokens[lower_tokens.index("legend") + 1] if "legend" in lower_tokens else None
        alpha = (
            float(tokens[lower_tokens.index("alpha") + 1]) / 100.0
            if "alpha" in lower_tokens else 0.5
        )
        if unrecognized:
            _warn_control_file(f"unrecognized token(s) in {line.strip()!r}: {', '.join(unrecognized)}")
        return PdosSpec(comment=_display_comment(line), add_refs=refs, color=color, legend=legend, alpha=alpha,
                        alpha_explicit="alpha" in lower_tokens)


# ---------------------------------------------------------------------------
# DOSCAR.lobster
# ---------------------------------------------------------------------------

@dataclass
class DoscarAtomBlock:
    """Per-atom block of DOSCAR.lobster."""

    orbitals: list[str]
    dos: np.ndarray  # shape (n_bands, n_orbitals, n_spin)


def read_doscar(
    path: str | Path, n_bands: int, n_spin: int, n_atoms: int
) -> tuple[np.ndarray, list[DoscarAtomBlock]]:
    """Read DOSCAR.lobster.

    Returns
    -------
    total_dos : numpy.ndarray
        Shape ``(n_bands, 1 + 2 * n_spin)``: energy, then DOS and
        integrated-DOS per spin.
    atom_blocks : list of DoscarAtomBlock
        One block per atom, in the structure's atom order.
    """
    lines = _read_lines(path)
    li = 6  # fixed-size header (species counts, smearing info, title, energy-window line)
    total_dos = np.loadtxt(lines[li: li + n_bands])
    li += n_bands
    atom_blocks = []
    for _ in range(n_atoms):
        header_tokens = lines[li].replace(";", " ").split()
        li += 1
        n_oa = len(header_tokens) - 7
        orbitals = [t.upper() for t in header_tokens[7: 7 + n_oa]]
        block = np.loadtxt(lines[li: li + n_bands])
        li += n_bands
        dos = block[:, 1:].reshape(n_bands, n_oa, n_spin)
        atom_blocks.append(DoscarAtomBlock(orbitals=orbitals, dos=dos))
    return total_dos, atom_blocks


def read_energy_column(path: str | Path, n_bands: int, first_row: int) -> np.ndarray | None:
    """First column (``E - E_F``) of the ``n_bands`` rows starting at line ``first_row`` (0-based), or None."""
    try:
        lines = _read_lines(path)
        rows = lines[first_row: first_row + n_bands]
        if len(rows) != n_bands:
            return None
        return np.array([float(r.split()[0]) for r in rows])
    except (OSError, ValueError, IndexError):
        return None


def read_density_of_energy(
    path: str | Path, energies: np.ndarray, e_fermi: float, n_spin: int
) -> pd.DataFrame | None:
    """Read ``DensityOfEnergy.lobster``, the density of energy (DOE) of Kuepers et al.

    The file has the layout of the total DOS of ``DOSCAR.lobster``: the
    energy (shifted so that the Fermi level lies at 0 eV), the DOE of each
    spin, then its integral for each spin. The DOE comprises the on-site and
    the interatomic terms of the band-structure energy, ``DOE(E) = sum_k
    sum_mu,nu P_mu,nu(E, k) H_mu,nu(k)``, so that its integral up to the
    Fermi level is the band energy ``E_band`` of the whole cell (Angew.
    Chem. Int. Ed. 2017, 56, 10204).

    Parameters
    ----------
    path : str or Path
        ``DensityOfEnergy.lobster``.
    energies : numpy.ndarray
        Energy grid of ``COHPCAR.lobster`` (eV, as plotted). The DOE is
        used only if it has the same number of points and the same grid.
    e_fermi : float
        Fermi level of the same grid (eV).
    n_spin : int
        Number of spin channels of ``COHPCAR.lobster``.

    Returns
    -------
    pandas.DataFrame or None
        Columns ``energy`` (the grid of `energies`), ``doe`` and ``idoe``
        (spin-summed, eV per eV and eV), plus ``doe_alpha``/``idoe_alpha``
        and, if spin-polarized, ``doe_beta``/``idoe_beta``. ``attrs`` holds
        ``band_energy`` (eV, integral up to the Fermi level) and
        ``band_energy_spin`` (one value per spin). None if the file is
        unusable or does not match the COHP grid.
    """
    n_bands = len(energies)
    try:
        lines = _read_lines(path)
        if int(lines[5].split()[2]) != n_bands:  # number of energy points written by LOBSTER
            return None
        block = np.loadtxt(lines[6: 6 + n_bands], ndmin=2)
    except (OSError, ValueError, IndexError):
        return None
    if block.shape != (n_bands, 1 + 2 * n_spin):
        return None
    shifted = block[:, 0]
    step = float(energies[1] - energies[0]) if n_bands > 1 else 1.0
    # The grid of the COHP header is built from the rounded first and last energies, so it may differ
    # from the rows by up to one step at the top of the window.
    if not np.allclose(shifted + e_fermi, energies, atol=1.5 * abs(step)):
        return None
    doe = block[:, 1: 1 + n_spin]
    idoe = block[:, 1 + n_spin:]
    data = {"energy": np.asarray(energies, dtype=float), "doe": doe.sum(axis=1), "idoe": idoe.sum(axis=1)}
    names = ["alpha", "beta"][:n_spin]
    for i, name in enumerate(names):
        data[f"doe_{name}"] = doe[:, i]
        data[f"idoe_{name}"] = idoe[:, i]
    df = pd.DataFrame(data)
    per_spin = [float(np.interp(0.0, shifted, idoe[:, i])) for i in range(n_spin)]
    df.attrs["band_energy_spin"] = per_spin
    df.attrs["band_energy"] = float(sum(per_spin))
    return df


def read_charge_lobster(
    path: str | Path, n_atoms: int, column: str = "mulliken"
) -> np.ndarray:
    """Read one charge column of CHARGE.lobster.

    Parameters
    ----------
    path : str or Path
    n_atoms : int
    column : {"mulliken", "loewdin"}, default "mulliken"
        Which per-atom charge column to read.

    Returns
    -------
    numpy.ndarray
        Shape ``(n_atoms,)``, LOBSTER's own per-atom Mulliken (or
        Loewdin) charge. The Mulliken column is independent from, and a
        useful cross-check against, the pDOS-integration-derived
        ``charge``/``charge_smearing`` columns of
        `SelectLobster.charges`.
    """
    if column not in ("mulliken", "loewdin"):
        raise ValueError(f"column must be 'mulliken' or 'loewdin', got {column!r}")
    index = 2 if column == "mulliken" else 3
    lines = _read_lines(path)
    charges = np.zeros(n_atoms)
    for i in range(n_atoms):
        parts = lines[3 + i].split()
        charges[i] = float(parts[index])
    return charges


_OUTCAR_ELECTRON_RE = re.compile(
    r"number of electron\s+([-0-9.]+)\s+magnetization[ \t]*([-0-9.]*)"
)


def read_outcar_electron_count(path: str | Path) -> tuple[float, float] | None:
    """Read VASP's total electron count and magnetization from an OUTCAR file.

    Scans for lines of the form::

        number of electron      24.0000000 magnetization       0.0000000

    which OUTCAR repeats at every electronic step; the last match (the
    converged value) is returned.

    Parameters
    ----------
    path : str or Path
        Path to OUTCAR, plain or gzip-compressed.

    Returns
    -------
    tuple of (float, float), or None
        ``(n_electron, magnetization)``, or None if no such line is found.
    """
    match = None
    for line in _read_lines(path):
        m = _OUTCAR_ELECTRON_RE.search(line)
        if m:
            match = m
    if match is None:
        return None
    magnetization = match.group(2)
    return float(match.group(1)), float(magnetization) if magnetization else 0.0


_OUTCAR_BAND_RE = re.compile(r"^\s*\d+\s+(-?\d+\.\d+)\s+(\d+\.\d+)\s*$")
MID_GAP_MIN_GAP = 0.5  # eV; a smaller HOMO-LUMO gap is not treated as a gap


def read_outcar_gap(path: str | Path, n_spin: int = 1) -> dict | None:
    """HOMO, LUMO and Fermi level of the last step of a VASP OUTCAR.

    The band energies and occupations that follow the last ``E-fermi``
    line are scanned over all k-points and spin channels. The system is
    called non-metallic when no occupation is fractional and the LUMO lies
    above the HOMO by at least ``MID_GAP_MIN_GAP``.

    Parameters
    ----------
    path : str or Path
        OUTCAR, plain or gzip-compressed.
    n_spin : int, default 1
        1 for spin-unpolarized (occupations up to 2), 2 for spin-polarized.

    Returns
    -------
    dict or None
        ``e_fermi``, ``homo``, ``lumo``, ``gap`` (eV), ``metallic`` (bool),
        or None when the file holds no band block after an ``E-fermi`` line.
    """
    lines = _read_lines(path)
    start = None
    for i, line in enumerate(lines):
        if "E-fermi" in line:
            start = i
    if start is None:
        return None
    e_fermi = float(lines[start].split("E-fermi :")[1].split()[0])
    occ_max = 2.0 if n_spin == 1 else 1.0
    energies, occupations = [], []
    in_block = False
    for line in lines[start + 1:]:
        if "band No." in line:
            in_block = True
            continue
        if not in_block:
            continue
        m = _OUTCAR_BAND_RE.match(line)
        if m:
            energies.append(float(m.group(1)))
            occupations.append(float(m.group(2)) / occ_max)
        else:
            in_block = False
    if not energies:
        return None
    e = np.asarray(energies)
    occ = np.asarray(occupations)
    fractional = bool(np.any((occ > 0.02) & (occ < 0.98)))
    occupied, empty = e[occ >= 0.98], e[occ <= 0.02]
    if fractional or occupied.size == 0 or empty.size == 0:
        return {"e_fermi": e_fermi, "homo": float("nan"), "lumo": float("nan"),
                "gap": float("nan"), "metallic": True}
    homo, lumo = float(occupied.max()), float(empty.min())
    gap = lumo - homo
    return {"e_fermi": e_fermi, "homo": homo, "lumo": lumo, "gap": gap,
            "metallic": gap < MID_GAP_MIN_GAP}


def _orbital_kind(label: str) -> str:
    """Classify an orbital label ('2S', '4D_XY', ...) as 'S', 'P', 'D' or 'F'."""
    m = _ORBITAL_KIND_RE.match(label)
    return m.group(1) if m else "?"


def _trapezoid(values: np.ndarray, hi: int) -> float:
    """Trapezoidal-rule running sum of ``values[0:hi]`` (band-index units, *not* yet * delta_e / 2)."""
    if hi <= 1:
        return 0.0
    return float(values[1:hi].sum() + values[0: hi - 1].sum())


def _integral_to_energy(values: np.ndarray, header: "CohpHeader", level: float) -> float:
    """Integral of a DOS curve from the bottom of the window up to the energy `level`.

    Trapezoidal rule on the grid of LOBSTER, plus the fraction of the last
    energy step lying below `level` (linear interpolation of the curve). The
    result does not jump when `level` crosses a grid point, so it does not
    depend on the energy step of LOBSTER.
    """
    d_e = header.delta_e
    energies = header.energies
    n = int(np.sum(energies <= level))
    total = _trapezoid(values, n) * d_e / 2.0
    if 1 <= n < len(values):
        frac = (level - energies[n - 1]) / d_e
        v_level = values[n - 1] + frac * (values[n] - values[n - 1])
        total += frac * d_e * (values[n - 1] + v_level) / 2.0
    return total


def _band_metrics(dos: np.ndarray, header: "CohpHeader") -> dict[str, float]:
    """Band center/width and integrated DOS for one DOS curve (any atom
    or group of atoms), with and without the Fermi-smearing window.

    Shared by `SelectLobster.compute_pdos` (whole-fragment curves) and
    `SelectLobster.per_atom_band_center_f` (one curve per atom, for the
    jMol "Band Centers" recall).
    """
    n_f, n_fs = header.n_bands_int, header.n_bands_int_smearing
    d_e = header.delta_e
    energies = header.energies
    absd = np.abs(dos)
    sum_f = absd[:n_f].sum()
    sum_all = absd.sum()
    bc_f = (absd[:n_f] * energies[:n_f]).sum() / sum_f if sum_f else 0.0
    bc = (absd * energies).sum() / sum_all if sum_all else 0.0
    bw_f = (absd[:n_f] * (energies[:n_f] - bc_f) ** 2).sum() / sum_f if sum_f else 0.0
    bw = (absd * (energies - bc) ** 2).sum() / sum_all if sum_all else 0.0
    # Conduction band: the empty states of the window. It starts above the integration level of the
    # electron count (E_F + the smearing offset), and never below E_F, which ends the valence window
    # of the moments above: the two bands are disjoint, so no state is counted in both.
    n_c = max(n_f, header.n_bands_int_smearing)
    sum_c = absd[n_c:].sum()
    if sum_c:
        bc_c = float((absd[n_c:] * energies[n_c:]).sum() / sum_c)
        bw_c = float((absd[n_c:] * (energies[n_c:] - bc_c) ** 2).sum() / sum_c)
    else:
        bc_c = bw_c = float("nan")
    i_dos_ef = _integral_to_energy(dos, header, header.int_level)
    i_dos_efs = _integral_to_energy(dos, header, header.int_level_smearing)
    return {
        "band_center_fermi_window": bc_f, "band_center": bc,
        "bandwidth_fermi_window": bw_f, "bandwidth": bw,
        "band_center_conduction": bc_c, "bandwidth_conduction": bw_c,
        "integrated_dos_fermi": i_dos_ef, "integrated_dos_smearing": i_dos_efs,
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

class SelectLobster:
    """Reproduces selectLOBSTER's core (Phase 1) analysis in Python.

    Parameters
    ----------
    structure_file : str or Path
        Path to the structure file: either a plain XYZ file
        (``CONTCAR.xyz`` in the original tool) or a native VASP
        POSCAR/CONTCAR file, auto-detected (see
        :meth:`AtomStructure.from_file`). Reading a native VASP file
        requires pymatgen or ASE.
    control_file : str or Path
        Path to the selectLOBSTER.in-style control file.
    lobster_dir : str or Path
        Directory containing the LOBSTER output files (DOSCAR.lobster,
        COHPCAR.lobster, ICOHPLIST.lobster, COOPCAR.lobster,
        ICOOPLIST.lobster), or a ``.zip`` archive of such a directory
        (extracted transparently; nothing is written back). Individual
        files may also be gzip-compressed (``COHPCAR.lobster.gz``); both
        forms are detected automatically.
    core_surface_file : str or Path, optional
        Path to a CoreSurfaceAtoms.dat-style file, needed only if the
        control file uses ``CORE``/``SURFACE`` selectors.
    compute_coop : bool, default False
        Also read and integrate COOP.
    ef_mid_gap : bool, default True
        For a non-metallic system, integrate the pDOS up to the middle of
        the HOMO-LUMO gap instead of the Fermi level of VASP (see
        `SelectLobster.apply_mid_gap`).
    auto_run : bool, default True
        Run the whole analysis when the object is created. Give False to
        change a setting first (``compute_coop``, ``ef_mid_gap``) and call
        `run` afterwards.

    Notes
    -----
    ``structure_file``, ``control_file`` and ``core_surface_file`` may
    be given as bare file names (``"CONTCAR"``, ``"selectLOBSTER.in"``):
    if they are not absolute and do not exist relative to the current
    directory, they are resolved relative to ``lobster_dir`` (after any
    ``.zip`` extraction).

    Examples
    --------
    >>> Ru13L = SelectLobster(
    ...     structure_file="CONTCAR",
    ...     control_file="selectLOBSTER.in",
    ...     lobster_dir=".",
    ... )
    >>> Ru13L.charges.head()

    >>> # Change a setting before the analysis:
    >>> Ru13L = SelectLobster("CONTCAR", "selectLOBSTER.in", ".", auto_run=False)
    >>> Ru13L.compute_coop = True
    >>> Ru13L.run()

    >>> # A zipped LOBSTER directory works the same way:
    >>> Ru13L = SelectLobster(
    ...     structure_file="CONTCAR",
    ...     control_file="selectLOBSTER.in",
    ...     lobster_dir="EtAc-LOBSTER.zip",
    ... )
    """

    def __init__(
        self,
        structure_file: str | Path,
        control_file: str | Path,
        lobster_dir: str | Path,
        core_surface_file: str | Path | None = None,
        compute_coop: bool = False,
        ef_mid_gap: bool = True,
        auto_run: bool = True,
        gaussian: str | float | None = None,
    ) -> None:
        lobster_dir = _extract_zip_if_needed(Path(lobster_dir))
        self._gaussian_arg = gaussian
        # COOP is never plotted (COHP is the only property actually used --
        # see read_cohp_coop/compute_cohp_coop_profiles); reading/computing
        # it at all is opt-in.
        self.compute_coop = compute_coop
        # --diff reference: ignore the atoms of the control file that the structure lacks
        self.clip_to_structure = False
        # --reaction: function of the symbols of this run that gives {atom of the control file: atom of this run}
        self.atom_translation_factory = None
        # --reaction: core/surface atoms of the product, translated for a reactant that has no file of its own
        self.core_surface_of_product: CoreSurfaceSelection | None = None
        # Actual reading of these files (CONTCAR/POSCAR, core/surface,
        # selectLOBSTER.in, OUTCAR) is deferred to `read_inputs`, called
        # from `run`, so it can be timed as a single "startup" step --
        # only path resolution happens here.
        self._structure_file = _resolve_relative(Path(structure_file), lobster_dir)
        self._control_file = _resolve_relative(Path(control_file), lobster_dir)
        self._core_surface_file = (
            _resolve_relative(Path(core_surface_file), lobster_dir) if core_surface_file else None
        )
        self.lobster_dir = lobster_dir
        self.structure: AtomStructure | None = None
        self.core_surface: CoreSurfaceSelection | None = None
        self.control: SelectLobsterInput | None = None
        self.cohp_header: CohpHeader | None = None
        self.coop_header: CohpHeader | None = None
        self.cohp_data: np.ndarray | None = None
        self.coop_data: np.ndarray | None = None
        self.icohp: np.ndarray | None = None
        self.icoop: np.ndarray | None = None
        self.icobi: np.ndarray | None = None
        self.cobi_data: np.ndarray | None = None
        self.doe_data: pd.DataFrame | None = None
        self.energy_grid_source: str = "header of COHPCAR.lobster"
        self.total_dos: np.ndarray | None = None
        self.atom_blocks: list[DoscarAtomBlock] | None = None
        self.cohp_coop_profiles: dict[int, pd.DataFrame] = {}
        self.pdos_profiles: dict[int, pd.DataFrame] = {}
        self.charges: pd.DataFrame | None = None
        self.fragment_charges: pd.DataFrame | None = None
        self.fragment_bonds: pd.DataFrame | None = None
        self.outcar_electron_count: tuple[float, float] | None = None
        self.ef_mid_gap = ef_mid_gap
        self.gaussian_from_input = True
        self.gaussian_mode = "value"
        self.gaussian_opt: dict | None = None
        self.mid_gap: dict | None = None
        self.mos: MolecularOrbitals | None = None
        self.timings: dict[str, float] = {}
        if auto_run:
            self.run()

    # -- reading -----------------------------------------------------------

    def read_control(self) -> None:
        self.control = SelectLobsterInput.from_file(self._control_file)

    def read_inputs(self) -> None:
        """Read the structure, optional core/surface file, control file and
        OUTCAR -- everything needed before COHP/COOP or DOS can be read.
        """
        self.structure = AtomStructure.from_file(self._structure_file)
        core_surface_file = self._core_surface_file
        if core_surface_file is None:
            # Not given explicitly (``--core-surface``): auto-discover a
            # CoreSurfaceAtoms.dat sitting in lobster_dir, same as the other
            # optional LOBSTER/VASP files (OUTCAR, CHARGE.lobster, ...).
            try:
                core_surface_file = _find_lobster_file(self.lobster_dir, "CoreSurfaceAtoms.dat")
            except FileNotFoundError:
                core_surface_file = None
        self.core_surface = (
            CoreSurfaceSelection.from_file(core_surface_file)
            if core_surface_file else None
        )
        if (self.core_surface is None and self.core_surface_of_product is not None
                and self.atom_translation_factory is not None):
            tr = self.atom_translation_factory(self.structure.symbols)
            prod = self.core_surface_of_product
            self.core_surface = CoreSurfaceSelection(
                core=np.array(sorted({tr[int(a)] for a in prod.core if int(a) in tr}), dtype=int),
                surface=np.array(sorted({tr[int(a)] for a in prod.surface if int(a) in tr}), dtype=int))
        # control file is parsed once GAUSSIAN is known, so headers can use the right smearing width
        self.read_control()
        # Integration offset above the limit ("GAUSSIAN"): a number, "lobster"
        # (smearing width of LOBSTER) or "auto" (optimised, the default).
        arg = self._gaussian_arg
        mode, value = self.control.gaussian_mode, self.control.gaussian_width
        if arg is not None:
            if isinstance(arg, str) and arg.lower() in ("auto", "lobster"):
                mode, value = arg.lower(), None
            else:
                mode, value = "value", float(arg)
        if mode is None:
            mode = "auto"
        self.gaussian_mode = mode
        self.gaussian_from_input = mode == "value"
        self.control.gaussian_mode = mode
        self.control.gaussian_width = value if mode == "value" else None
        self.lobster_sigma = read_lobster_smearing(self.lobster_dir)
        if mode != "value":
            sigma = self.lobster_sigma
            if sigma is None:
                if mode == "lobster":
                    raise FileNotFoundError(
                        "no Gaussian smearing width found in lobsterout or lobsterin in "
                        f"{self.lobster_dir}: add the missing file or a 'GAUSSIAN width' "
                        "line to the control file."
                    )
                sigma = 0.1  # starting value of the optimisation, replaced afterwards
            self.control.gaussian_width = sigma
        if self.clip_to_structure:
            for spec in self.control.pdos_specs:
                spec.max_atom = self.structure.n_atoms
        if self.atom_translation_factory is not None:
            translation = self.atom_translation_factory(self.structure.symbols)
            for spec in self.control.pdos_specs:
                spec.atom_translation = translation
        self.apply_pdos_palette()
        self.read_outcar_summary()

    def apply_pdos_palette(self) -> None:
        """Give each pDOS set without ``color`` the colour of its element, and set the default translucency.

        The palette is that of ``PDOSCOLORS`` (Jmol by default; ``default`` keeps the cycle of
        matplotlib). A set whose atoms are all of one element takes the colour of that element,
        the next sets of the same element take darker and lighter shades of it. A set with
        several elements, and an element that the palette does not know, keep the cycle of
        matplotlib. ``PDOSCOLORS ... translucency t`` sets the opacity ``1 - t/100`` of the
        fill of the sets that have no ``alpha`` of their own.
        """
        specs = self.control.pdos_specs
        palette = self.control.pdos_palette or "jmol"
        if palette != "default":
            table = {**ELEMENT_PALETTES["jmol"], **ELEMENT_PALETTES[palette]}   # RasMol has 28 elements only
            symbols = [str(x).capitalize() for x in self.structure.symbols]
            todo: list[tuple["PdosSpec", str]] = []
            taken: list[str] = []
            for spec in specs:
                if spec.color:
                    if re.fullmatch(r"#[0-9a-fA-F]{6}", spec.color):
                        taken.append(spec.color.lower())
                    continue
                try:
                    atoms = spec.atom_indices(self.core_surface, specs, self.structure.symbols)
                except ValueError:
                    continue
                elements = {symbols[int(a) - 1] for a in atoms if 0 < int(a) <= len(symbols)}
                if len(elements) != 1:
                    continue
                element = next(iter(elements))
                if element in table:
                    todo.append((spec, table[element]))
            for (spec, _), color in zip(todo, distinct_set_colors([b for _, b in todo], taken)):
                spec.color = color
        translucency = self.control.pdos_translucency
        if translucency is not None:
            for spec in specs:
                if not spec.alpha_explicit:
                    spec.alpha = 1.0 - translucency / 100.0

    def read_outcar_summary(self) -> None:
        """Read VASP's total electron count/magnetization from OUTCAR, if present.

        Sets `self.outcar_electron_count` to ``(n_electron, magnetization)``,
        or leaves it ``None`` if no OUTCAR (plain or ``.gz``) is found in
        `lobster_dir`. This is optional, informational data: its absence
        does not prevent the rest of the analysis from running.
        """
        try:
            path = _find_lobster_file(self.lobster_dir, "OUTCAR")
        except FileNotFoundError:
            self.outcar_electron_count = None
            return
        self.outcar_electron_count = read_outcar_electron_count(path)

    def apply_mid_gap(self) -> None:
        """Integrate the pDOS up to the middle of the HOMO-LUMO gap.

        Active by default; switched off by ``ef_mid_gap=False`` (CLI:
        ``--ef-no-mid-gap``). VASP puts the Fermi level of a molecule or of
        an insulator anywhere in the gap, often just above the HOMO, so
        that a broadened HOMO peak is cut when the pDOS is integrated up to
        it. The shift is applied only for a non-metallic system whose gap
        is read from OUTCAR; `self.mid_gap` then holds the details
        (``homo``, ``lumo``, ``gap``, ``e_fermi``, ``shift``), else None.
        """
        self.mid_gap = None
        if not self.ef_mid_gap:
            return
        try:
            path = _find_lobster_file(self.lobster_dir, "OUTCAR")
            info = read_outcar_gap(path, self.cohp_header.n_spin)
        except (FileNotFoundError, OSError, ValueError):
            return
        if info is None or info["metallic"]:
            return
        info["shift"] = 0.5 * (info["homo"] + info["lumo"]) - info["e_fermi"]
        self.cohp_header.set_integration_level(info["shift"])
        self.mid_gap = info

    def optimise_gaussian(self) -> None:
        """Choose the integration offset (``GAUSSIAN``) by electron conservation.

        Only in the ``auto`` mode. The pDOS of all the atoms is integrated up
        to ``E_lim + x``, where ``E_lim`` is the Fermi level of VASP (or the
        middle of the gap, see `apply_mid_gap`), and ``x`` is searched between
        -0.3 and +0.5 eV so that the integrated number of electrons equals the
        sum of the valence charges (``ZEFF``). When the curve is flat around
        the target (a gap), the middle of the plateau is taken.

        The result is checked against LOBSTER: the mean absolute error (MAE)
        of the atomic charges versus the Mulliken charges of ``CHARGE.lobster``
        is reported at the optimum, at ``x = 0`` and at ``x`` = the smearing
        width of LOBSTER. Details are stored in `self.gaussian_opt`.
        """
        self.gaussian_opt = None
        if self.gaussian_mode != "auto" or self.atom_blocks is None:
            return
        h = self.cohp_header
        d_e = h.delta_e
        zeff = self.control.zeff
        symbols = list(self.structure.symbols)
        if all(sym.upper() in zeff for sym in symbols):
            z = np.array([zeff[sym.upper()] for sym in symbols], dtype=float)
            target = float(z.sum())
        elif self.outcar_electron_count is not None:
            z = np.array([zeff.get(sym.upper(), 0.0) for sym in symbols], dtype=float)
            target = float(self.outcar_electron_count[0])
        else:
            self.gaussian_opt = {"failed": "no ZEFF for every element and no OUTCAR: optimisation skipped"}
            self._use_lobster_sigma()
            return
        curves = np.zeros((len(symbols), h.n_bands))
        for i, block in enumerate(self.atom_blocks):
            for oi, orb in enumerate(block.orbitals):
                if _orbital_kind(orb) not in ("S", "P", "D"):
                    continue
                for ispin in range(h.n_spin):
                    curves[i] += block.dos[:, oi, ispin]
        # cumulative integral from the bottom of the window to each grid energy
        cum = np.zeros_like(curves)
        cum[:, 1:] = np.cumsum((curves[:, 1:] + curves[:, :-1]) * d_e / 2.0, axis=1)

        def pops_at(x: float) -> np.ndarray:
            """Per-atom populations integrated up to E_lim + x (continuous x)."""
            energy = level + x
            pos = (energy - h.energies[0]) / d_e
            k = int(min(max(np.floor(pos), 0), h.n_bands - 2))
            frac = min(max(pos - k, 0.0), 1.0)
            return cum[:, k] + frac * (cum[:, k + 1] - cum[:, k])

        shift = self.mid_gap["shift"] if self.mid_gap is not None else 0.0
        level = h.e_fermi + shift
        xs = np.round(np.arange(-0.3, 0.5001, 0.001), 4)
        total = np.array([pops_at(x).sum() for x in xs])
        dn = total - target
        tol = 0.02
        k0 = int(np.argmin(np.abs(dn)))
        converged = bool(abs(dn[k0]) <= tol)
        a = b = k0
        if converged:
            while a > 0 and abs(dn[a - 1]) <= tol:
                a -= 1
            while b < len(xs) - 1 and abs(dn[b + 1]) <= tol:
                b += 1
        x_opt = float(round(0.5 * (xs[a] + xs[b]), 3))
        slope = float((pops_at(x_opt + 0.05).sum() - pops_at(x_opt - 0.05).sum()) / 0.1)
        mulliken = None
        try:
            path = _find_lobster_file(self.lobster_dir, "CHARGE.lobster")
            mulliken = np.asarray(read_charge_lobster(path, self.structure.n_atoms), dtype=float)
        except (FileNotFoundError, OSError, ValueError):
            pass

        def mae_at(x: float) -> float | None:
            if mulliken is None:
                return None
            return float(np.mean(np.abs((z - pops_at(x)) - mulliken)))

        sigma = self.lobster_sigma
        scan = []
        for xv in np.round(np.arange(-0.10, 0.4001, 0.02), 3):
            n_x = float(pops_at(float(xv)).sum())
            scan.append({"x": float(xv), "n_electrons": n_x, "delta_n": n_x - target, "mae": mae_at(float(xv))})
        self.gaussian_opt = {
            "x": x_opt, "target": target, "n_electrons": float(pops_at(x_opt).sum()),
            "converged": converged, "slope": slope,
            "plateau_width": float(xs[b] - xs[a]) if converged else 0.0,
            "base_shift": shift, "mae": mae_at(x_opt), "mae_zero": mae_at(0.0),
            "mae_sigma": mae_at(float(sigma)) if sigma else None,
            "n_electrons_zero": float(pops_at(0.0).sum()),
            "sigma_lobster": sigma, "scan": scan, "step": d_e,
        }
        self.control.gaussian_width = x_opt
        h.gsw = x_opt
        h.set_integration_level(shift)
        if self.coop_header is not None:
            self.coop_header.gsw = x_opt

    def _use_lobster_sigma(self) -> None:
        """Fall back to the smearing width of LOBSTER as integration offset."""
        sigma = self.lobster_sigma if self.lobster_sigma is not None else 0.1
        self.control.gaussian_width = sigma
        self.cohp_header.gsw = sigma
        self.cohp_header.set_integration_level(self.mid_gap["shift"] if self.mid_gap is not None else 0.0)

    def read_cohp_coop(self) -> None:
        """Read COHPCAR.lobster (always) and, only if ``self.compute_coop``,
        COOPCAR.lobster/ICOOPLIST.lobster too. COOP is never plotted and is
        otherwise unused, so reading and computing it is opt-in (``--coop``
        on the CLI) rather than automatic.
        """
        gsw = self.control.gaussian_width
        cohp_path = _find_lobster_file(self.lobster_dir, "COHPCAR.lobster")
        self.cohp_header = CohpHeader.from_file(cohp_path, gsw=gsw)
        if self.cohp_header.decimal_places <= 5:
            # Leading "\n": this runs inside a _timed_step, whose "Starting:
            # ..." line has no trailing newline yet -- break onto a new line
            # before this note rather than appending to it.
            print(
                f"\n{color.YELLOW}Note: LOBSTER wrote only "
                f"{self.cohp_header.decimal_places} decimal place(s) in its output "
                f"(its default). With Gaussian smearing this can cost precision -- "
                f"consider adding 'useDecimalPlaces 7' to your lobsterin and "
                f"rerunning LOBSTER.{color.OFF}"
            )
        self.cohp_data = self.cohp_header.read_data(cohp_path)
        self.energy_grid_source = "header of COHPCAR.lobster"
        for name, first_row in (("DOSCAR.lobster", 6), ("DensityOfEnergy.lobster", 6)):
            try:
                column = read_energy_column(_find_lobster_file(self.lobster_dir, name),
                                            self.cohp_header.n_bands, first_row)
            except (FileNotFoundError, OSError):
                continue
            if column is not None and self.cohp_header.use_energy_grid(column):
                self.energy_grid_source = name
                break
        self.apply_mid_gap()
        n_pairs = self.cohp_header.n_pairs - 1
        icohp_path = _find_lobster_file(self.lobster_dir, "ICOHPLIST.lobster")
        self.icohp = read_pair_list(icohp_path, self.cohp_header.n_spin, n_pairs)
        self.icobi = self._read_icobi_pairs(n_pairs)

        if self.compute_coop:
            coop_path = _find_lobster_file(self.lobster_dir, "COOPCAR.lobster")
            self.coop_header = CohpHeader.from_file(coop_path, gsw=gsw)
            self.coop_data = self.coop_header.read_data(coop_path)
            icoop_path = _find_lobster_file(self.lobster_dir, "ICOOPLIST.lobster")
            self.icoop = read_pair_list(icoop_path, self.coop_header.n_spin, n_pairs)

    def has_cobicar(self) -> bool:
        """True if a ``COBICAR.lobster`` file is present in `lobster_dir`."""
        try:
            _find_lobster_file(self.lobster_dir, "COBICAR.lobster")
        except (FileNotFoundError, OSError):
            return False
        return True

    def read_cobi(self) -> None:
        """Read ``COBICAR.lobster`` into `cobi_data` (None if absent or unusable).

        Needs `read_cohp_coop` to have run first, since the COBI file must
        match the COHP one. It is a separate step so that its time is
        reported on its own.
        """
        self.cobi_data = self._read_cobicar()

    def has_doe(self) -> bool:
        """True if a ``DensityOfEnergy.lobster`` file is present in `lobster_dir`."""
        try:
            _find_lobster_file(self.lobster_dir, "DensityOfEnergy.lobster")
        except (FileNotFoundError, OSError):
            return False
        return True

    def read_doe(self) -> None:
        """Read ``DensityOfEnergy.lobster`` into `doe_data` (None if absent or unusable).

        Needs `read_cohp_coop` to have run first (same energy grid). The
        band energy, integral of the DOE up to the Fermi level, is in
        ``doe_data.attrs["band_energy"]``.
        """
        try:
            path = _find_lobster_file(self.lobster_dir, "DensityOfEnergy.lobster")
        except (FileNotFoundError, OSError):
            self.doe_data = None
            return
        ref = self.cohp_header
        self.doe_data = read_density_of_energy(path, ref.energies, ref.e_fermi, ref.n_spin)

    def _read_cobicar(self) -> np.ndarray | None:
        """COBI of every pair as a function of energy, or None if not usable.

        ``COBICAR.lobster`` has the layout of ``COHPCAR.lobster``. It is
        used only if it has the same pairs, spins and energy grid.

        Returns
        -------
        numpy.ndarray or None
            Shape ``(n_bands, n_spin, n_pairs, 2)``, as `CohpHeader.read_data`.
        """
        try:
            path = _find_lobster_file(self.lobster_dir, "COBICAR.lobster")
            header = CohpHeader.from_file(path, gsw=self.control.gaussian_width)
            data = header.read_data(path)
        except (FileNotFoundError, OSError, ValueError, IndexError):
            return None
        ref = self.cohp_header
        same = (header.n_pairs, header.n_spin, header.n_bands) == (ref.n_pairs, ref.n_spin, ref.n_bands)
        if not same or not np.allclose((header.e_start, header.e_end), (ref.e_start, ref.e_end)):
            return None
        return data

    def _read_icobi_pairs(self, n_pairs: int) -> np.ndarray | None:
        """ICOBI of the pairs of the COHP analysis, or None if not usable.

        ``ICOBILIST.lobster`` is optional. It is used only if it lists the
        same atom pairs, in the same order, as ``COHPCAR.lobster``.
        """
        try:
            path = _find_lobster_file(self.lobster_dir, "ICOBILIST.lobster")
            listed = read_icobilist_pairs(path, self.cohp_header.n_spin)
            values = read_pair_list(path, self.cohp_header.n_spin, n_pairs)
        except (FileNotFoundError, OSError, ValueError, IndexError):
            return None
        labels = self.cohp_header.pair_labels
        if len(listed) != len(labels):
            return None
        for (_, i1, _, i2, _), a1, a2 in zip(labels, listed["atom1"], listed["atom2"]):
            if (i1, i2) != (a1, a2):
                return None
        return values

    def read_dos(self) -> None:
        self.total_dos, self.atom_blocks = read_doscar(
            _find_lobster_file(self.lobster_dir, "DOSCAR.lobster"),
            self.cohp_header.n_bands, self.cohp_header.n_spin, self.structure.n_atoms,
        )

    # -- COHP/COOP analysis --------------------------------------------------

    def _select_pairs(self, spec: AnalysisSpec) -> list[int]:
        """Return 0-indexed pair indices (into pair_labels / icohp columns) matching ``spec``."""
        selected = []
        n_t2 = n_b2 = n_b1 = None
        if spec.bridging is not None and spec.boundto is None:
            n_t2 = self.structure.neighbor_counts(spec.type2, spec.type1, spec.r_to)
        elif spec.boundto is not None:
            n_b2 = self.structure.neighbor_counts(spec.type2, spec.boundto, spec.boundto_r)
            n_b1 = self.structure.neighbor_counts(spec.type1, spec.boundto, spec.boundto_r)
        for p, (s1, i1, s2, i2, d) in enumerate(self.cohp_header.pair_labels):
            if not (spec.r_from < d < spec.r_to):
                continue
            e1, e2 = s1.upper(), s2.upper()
            forward = e1 == spec.type1 and e2 == spec.type2
            backward = e1 == spec.type2 and e2 == spec.type1
            if not (forward or backward):
                continue
            if n_t2 is not None and not (
                (e2 == spec.type2 and n_t2[i2 - 1] == spec.bridging)
                or (e1 == spec.type2 and n_t2[i1 - 1] == spec.bridging)
            ):
                continue
            if n_b2 is not None:
                ok2 = ((e2 == spec.type2 and n_b2[i2 - 1] == spec.boundto_n)
                       or (e1 == spec.type2 and n_b2[i1 - 1] == spec.boundto_n))
                ok1 = ((e2 == spec.type1 and n_b1[i2 - 1] == 0)
                       or (e1 == spec.type1 and n_b1[i1 - 1] == 0))
                if not (ok1 and ok2):
                    continue
            if self.core_surface is not None:
                cs = self.core_surface
                # Same-element pairs (Ru-Ru) match in both orientations, so the
                # core/surface constraints are tried in each possible order.
                orientations = []
                if forward:
                    orientations.append((i1, i2))
                if backward:
                    orientations.append((i2, i1))
                if not any(
                    (not spec.core1 or ia in cs.core)
                    and (not spec.surface1 or ia in cs.surface)
                    and (not spec.core2 or ib in cs.core)
                    and (not spec.surface2 or ib in cs.surface)
                    for ia, ib in orientations
                ):
                    continue
            selected.append(p)
        return selected

    def compute_cohp_coop_profiles(self) -> dict[int, pd.DataFrame]:
        """Build one COHP profile DataFrame per `AnalysisSpec`.

        Each DataFrame has columns ``energy``, ``cohp`` plus
        ``attrs["integrated"]`` holding a dict with the calculated and
        directly-read integrated COHP (total, and per selected
        interaction). COHP is the only property ever plotted or shown
        in the report; COOP is computed too (same columns/attrs, with a
        ``"coop"`` key/column added) only when ``self.compute_coop`` is
        set (``--coop`` on the CLI) -- it is still never plotted, but is
        then available in the numeric report and the exported CSV.
        """
        header = self.cohp_header
        n_f = header.n_bands_f
        d_e = header.delta_e
        profiles = {}
        for i, spec in enumerate(self.control.analysis_specs, start=1):
            sel = self._select_pairs(spec)
            n_sel = len(sel)
            if n_sel == 0:
                cohp_profile = np.zeros(header.n_bands)
                coop_profile = np.zeros(header.n_bands) if self.compute_coop else None
            else:
                pair_cols = 1 + np.array(sel)  # column 0 is "Average"
                cohp_profile = self.cohp_data[:, :, pair_cols, 0].sum(axis=(1, 2))
                coop_profile = (
                    self.coop_data[:, :, pair_cols, 0].sum(axis=(1, 2))
                    if self.compute_coop else None
                )
            norm = 1.0 / n_sel if (spec.averaged and n_sel) else 1.0

            i_cohp_calc = d_e / 2.0 * np.sum(cohp_profile[1:n_f] + cohp_profile[0: n_f - 1])
            i_cohp_read = sum(self.icohp[:, p].sum() for p in sel)

            data = {"energy": header.energies, "cohp": -cohp_profile * norm}
            integrated = {
                "cohp_calc": -i_cohp_calc,
                "cohp_calc_per_interaction": -i_cohp_calc / n_sel if n_sel else 0.0,
                "cohp_read": -i_cohp_read,
                "cohp_read_per_interaction": -i_cohp_read / n_sel if n_sel else 0.0,
            }
            if self.cobi_data is not None:
                cobi_profile = (
                    self.cobi_data[:, :, 1 + np.array(sel), 0].sum(axis=(1, 2))
                    if n_sel else np.zeros(header.n_bands)
                )
                data["cobi"] = cobi_profile * norm
            if self.icobi is not None:
                i_cobi_read = sum(self.icobi[:, p].sum() for p in sel)
                integrated["cobi_read"] = i_cobi_read
                integrated["cobi_read_per_interaction"] = i_cobi_read / n_sel if n_sel else 0.0
            if self.compute_coop:
                i_coop_calc = d_e / 2.0 * np.sum(coop_profile[1:n_f] + coop_profile[0: n_f - 1])
                i_coop_read = sum(self.icoop[:, p].sum() for p in sel)
                data["coop"] = coop_profile * norm
                integrated["coop_calc"] = i_coop_calc
                integrated["coop_calc_per_interaction"] = i_coop_calc / n_sel if n_sel else 0.0
                integrated["coop_read"] = i_coop_read
                integrated["coop_read_per_interaction"] = i_coop_read / n_sel if n_sel else 0.0

            df = pd.DataFrame(data)
            df.attrs["comment"] = spec.comment
            df.attrs["legend"] = spec.legend
            df.attrs["color"] = spec.color
            df.attrs["e_fermi"] = header.e_fermi
            df.attrs["n_selected_pairs"] = n_sel
            df.attrs["integrated"] = integrated
            profiles[i] = df
        return profiles

    # -- pDOS ----------------------------------------------------------------

    def compute_pdos(self) -> dict[int, pd.DataFrame]:
        """Build one pDOS profile DataFrame per `PdosSpec`, plus a 'total' entry.

        Each DataFrame has columns ``energy``, ``dos_alpha``,
        ``dos_beta`` (beta omitted for a spin-unpolarized run), and
        ``attrs`` holding integrated DOS, band centers and bandwidths
        (with and without the Fermi-smearing window), for each spin and
        their average and for their sum (``"sum"``, the band moments of the
        alpha + beta DOS).
        """
        header = self.cohp_header
        n_spin = header.n_spin
        profiles: dict[int, pd.DataFrame] = {}
        band_metrics = lambda dos: _band_metrics(dos, header)  # noqa: E731

        def build_profile(dos_alpha, dos_beta, n_atoms_set, comment, legend=None) -> pd.DataFrame:
            cols = {"energy": header.energies, "dos_alpha": dos_alpha}
            metrics = {"alpha": band_metrics(dos_alpha)}
            if n_spin == 2:
                cols["dos_beta"] = -dos_beta  # sign flip for plotting (beta shown as negative DOS)
                metrics["beta"] = band_metrics(dos_beta)
                avg = {k: (metrics["alpha"][k] + metrics["beta"][k]) / 2.0 for k in metrics["alpha"]}
                metrics["average"] = avg
                metrics["sum"] = band_metrics(dos_alpha + dos_beta)
            df = pd.DataFrame(cols)
            df.attrs["comment"] = comment
            df.attrs["legend"] = legend
            df.attrs["e_fermi"] = header.e_fermi
            df.attrs["n_atoms"] = n_atoms_set
            df.attrs["band_metrics"] = metrics
            return df

        all_specs = self.control.pdos_specs
        raw_dos: dict[int, tuple] = {}  # 1-based index -> (dos_alpha, dos_beta)

        # Phase 1: plain PDOS specs (base sets), whatever their position in the file.
        for k, spec in enumerate(all_specs, start=1):
            if spec.add_refs is not None:
                continue
            atoms = spec.atom_indices(self.core_surface, symbols=self.structure.symbols)
            dos_alpha = np.zeros(header.n_bands)
            dos_beta = np.zeros(header.n_bands) if n_spin == 2 else None
            for at in atoms:
                block = self.atom_blocks[at - 1]
                for orb_idx, orb in enumerate(block.orbitals):
                    if orb in spec.orbitals:
                        dos_alpha += block.dos[:, orb_idx, 0]
                        if n_spin == 2:
                            dos_beta += block.dos[:, orb_idx, 1]
            raw_dos[k] = (dos_alpha, dos_beta)
            profiles[k] = build_profile(dos_alpha, dos_beta, len(atoms), spec.comment, spec.legend)
            profiles[k].attrs["color"] = spec.color

        # Phase 2: PDOSADD specs, summing the raw (already computed) profiles they reference.
        # Fidelity note: the original Fortran sets natoms=1 for a PDOSADD set, so its printed
        # "integrated / per atom" value is really just the raw (un-normalised) total; we keep
        # that behaviour (attrs["n_atoms"] == 1) but also expose the real fragment atom count
        # and list in attrs["fragment_atoms"] for clarity.
        for k, spec in enumerate(all_specs, start=1):
            if spec.add_refs is None:
                continue
            dos_alpha = np.zeros(header.n_bands)
            dos_beta = np.zeros(header.n_bands) if n_spin == 2 else None
            for ref in spec.add_refs:
                ref_alpha, ref_beta = raw_dos[ref]
                dos_alpha += ref_alpha
                if n_spin == 2:
                    dos_beta += ref_beta
            df = build_profile(dos_alpha, dos_beta, 1, spec.comment, spec.legend)
            df.attrs["fragment_atoms"] = spec.atom_indices(
                self.core_surface, all_specs, self.structure.symbols
            ).tolist()
            df.attrs["color"] = spec.color
            profiles[k] = df

        dos_alpha_total = self.total_dos[:, 1]
        dos_beta_total = self.total_dos[:, 2] if n_spin == 2 else None
        profiles["total"] = build_profile(
            dos_alpha_total, dos_beta_total, self.structure.n_atoms, "TOTAL DOS"
        )
        return profiles

    def per_atom_band_center_f(self, k: int, spin: str = "alpha", region: str = "valence") -> np.ndarray:
        """Each atom's own BandC_F (Fermi-window band center, absolute
        energy) for pDOS set `k`'s orbital selection -- one value per
        atom in the whole structure, not just set `k`'s own fragment.

        This is the atom-resolved quantity the original Fortran wrote to
        its ``bc<nnn>F.dat``/``bc<nnn>F-EF.dat`` recall files when
        ``PLOTC`` is set on a pDOS line: computed from each atom's own
        DOS over the *same* orbitals as set `k` (so an atom outside
        set `k`'s own fragment, but with matching orbitals, still gets a
        real value here -- only `jmol_coupling_lines`/`write_jmol_data_files`
        mask those out for the Jmol recall, exactly as the Fortran did).
        Returns 0.0 for an atom with no matching orbital in its DOSCAR
        block (e.g. an H atom when set `k` selects C-type orbitals).

        Only defined for a plain (non-PDOSADD) spec -- `PLOTC` on a
        PDOSADD set is not supported (it references several specs, each
        possibly with different orbitals, so "the same orbitals" is
        ambiguous) and raises `ValueError`.

        With ``region="conduction"`` the center is that of the empty states,
        the part of the window above the integration level (NaN for an atom
        that has no state there).
        """
        spec = self.control.pdos_specs[k - 1]
        if spec.add_refs is not None:
            raise ValueError(f"PLOTC is not supported on PDOSADD set {k}")
        spin_idx = 0 if spin == "alpha" else 1
        header = self.cohp_header
        out = np.zeros(self.structure.n_atoms)
        for i, block in enumerate(self.atom_blocks):
            dos = np.zeros(header.n_bands)
            for orb_idx, orb in enumerate(block.orbitals):
                if orb in spec.orbitals:
                    dos += block.dos[:, orb_idx, spin_idx]
            bm = _band_metrics(dos, header)
            out[i] = bm["band_center_conduction" if region == "conduction" else "band_center_fermi_window"]
        return out

    def per_atom_electrons(self, k: int) -> np.ndarray:
        """Electrons of the orbitals of pDOS set `k` on each atom, integrated to E_F + the smearing offset.

        Sum of the two spins; the same integration level as the ``Int.(>EF+smearing)`` line of the report.
        """
        spec = self.control.pdos_specs[k - 1]
        if spec.add_refs is not None:
            raise ValueError(f"PLOTC is not supported on PDOSADD set {k}")
        header = self.cohp_header
        n_spin = 1 if header.n_spin == 1 else 2
        out = np.zeros(self.structure.n_atoms)
        for i, block in enumerate(self.atom_blocks):
            for spin_idx in range(n_spin):
                dos = np.zeros(header.n_bands)
                for orb_idx, orb in enumerate(block.orbitals):
                    if orb in spec.orbitals:
                        dos += block.dos[:, orb_idx, spin_idx]
                out[i] += _band_metrics(dos, header)["integrated_dos_smearing"]
        return out

    # -- charges / magnetic moments -------------------------------------------

    def compute_charges_magnetic_moments(self) -> pd.DataFrame:
        """Atomic s/p/d orbital populations, charges and (if spin-polarized) magnetic moments.

        Returns
        -------
        pandas.DataFrame
            One row per atom, with columns ``symbol``, ``pop_s``,
            ``pop_p``, ``pop_d``, ``pop_total``, ``charge`` (computed
            without the Fermi-smearing window), and the same four with a
            ``_smearing`` suffix (computed with it); plus ``magmom_s``,
            ``magmom_p``, ``magmom_d``, ``magmom`` and their
            ``_smearing`` counterparts, for a spin-polarized run; plus
            ``charge_lobster`` -- LOBSTER's own Mulliken charge for that
            atom, read directly from ``CHARGE.lobster`` -- if that file
            is present in ``lobster_dir`` (omitted otherwise); and
            ``charge_loewdin_lobster``, LOBSTER's own Loewdin charge from
            the same file.
        """
        header = self.cohp_header
        n_f, n_fs = header.n_bands_int, header.n_bands_int_smearing
        d_e = header.delta_e
        n_spin = header.n_spin
        zeff = self.control.zeff
        try:
            charge_lobster_path = _find_lobster_file(self.lobster_dir, "CHARGE.lobster")
        except FileNotFoundError:
            charge_lobster_path = None
        mulliken = (
            read_charge_lobster(charge_lobster_path, self.structure.n_atoms)
            if charge_lobster_path is not None else None
        )
        loewdin = (
            read_charge_lobster(charge_lobster_path, self.structure.n_atoms, "loewdin")
            if charge_lobster_path is not None else None
        )
        rows = []
        for i, (sym, block) in enumerate(zip(self.structure.symbols, self.atom_blocks), start=1):
            pop = {"S": [0.0, 0.0], "P": [0.0, 0.0], "D": [0.0, 0.0]}
            mag = {"S": [0.0, 0.0], "P": [0.0, 0.0], "D": [0.0, 0.0]}
            for orb_idx, orb in enumerate(block.orbitals):
                kind = _orbital_kind(orb)
                if kind not in pop:
                    continue
                for ispin in range(n_spin):
                    dos_band = block.dos[:, orb_idx, ispin]
                    no_smear = _integral_to_energy(dos_band, header, header.int_level)
                    smear = _integral_to_energy(dos_band, header, header.int_level_smearing)
                    sign = 1.0 if ispin == 0 else -1.0  # magmom = alpha - beta, as VASP
                    pop[kind][0] += no_smear
                    pop[kind][1] += smear
                    mag[kind][0] += sign * no_smear
                    mag[kind][1] += sign * smear
            tot = {k: sum(pop[orb][k] for orb in pop) for k in (0, 1)}
            zeff_at = zeff.get(sym.upper(), 0.0)
            row = {
                "atom": i, "symbol": sym,
                "pop_s": pop["S"][0], "pop_p": pop["P"][0], "pop_d": pop["D"][0],
                "pop_total": tot[0], "charge": zeff_at - tot[0],
                "pop_s_smearing": pop["S"][1], "pop_p_smearing": pop["P"][1], "pop_d_smearing": pop["D"][1],
                "pop_total_smearing": tot[1], "charge_smearing": zeff_at - tot[1],
            }
            if mulliken is not None:
                row["charge_lobster"] = mulliken[i - 1]
                row["charge_loewdin_lobster"] = loewdin[i - 1]
            if n_spin == 2:
                row["magmom_s"] = mag["S"][0]
                row["magmom_p"] = mag["P"][0]
                row["magmom_d"] = mag["D"][0]
                row["magmom"] = sum(mag[orb][0] for orb in mag)
                row["magmom_s_smearing"] = mag["S"][1]
                row["magmom_p_smearing"] = mag["P"][1]
                row["magmom_d_smearing"] = mag["D"][1]
                row["magmom_smearing"] = sum(mag[orb][1] for orb in mag)
            rows.append(row)
        return pd.DataFrame(rows)

    def compute_fragment_charges(self) -> pd.DataFrame | None:
        """Per-fragment charge/population/magnetic-moment summary for every PDOSADD spec.

        Pools the atoms referenced by each ``PDOSADD`` directive (as
        resolved by ``PdosSpec.atom_indices``) and sums their per-atom
        rows from `self.charges`. If `CHARGE.lobster` is present in
        `lobster_dir`, also reports LOBSTER's own Mulliken-derived
        electron count and charge for the same fragment, as a
        cross-check independent of the pDOS integration.

        Returns
        -------
        pandas.DataFrame or None
            One row per ``PDOSADD`` spec, or None if the control file has
            none.
        """
        add_specs = [(k, s) for k, s in enumerate(self.control.pdos_specs, start=1) if s.add_refs is not None]
        if not add_specs:
            return None
        try:
            charge_lobster_path = _find_lobster_file(self.lobster_dir, "CHARGE.lobster")
        except FileNotFoundError:
            charge_lobster_path = None
        mulliken = (
            read_charge_lobster(charge_lobster_path, self.structure.n_atoms)
            if charge_lobster_path is not None else None
        )
        rows = []
        for k, spec in add_specs:
            atoms = spec.atom_indices(
                self.core_surface, self.control.pdos_specs, self.structure.symbols
            )
            sub = self.charges[self.charges["atom"].isin(atoms)]
            row = {
                "set": k, "comment": spec.comment, "n_atoms": len(atoms),
                "n_electrons": sub["pop_total"].sum(),
                "n_electrons_smearing": sub["pop_total_smearing"].sum(),
                "charge": sub["charge"].sum(),
                "charge_smearing": sub["charge_smearing"].sum(),
            }
            if "magmom" in sub:
                row["magmom"] = sub["magmom"].sum()
                row["magmom_smearing"] = sub["magmom_smearing"].sum()
            if mulliken is not None:
                zeff = self.control.zeff
                frag_zeff = sum(zeff.get(self.structure.symbols[a - 1].upper(), 0.0) for a in atoms)
                frag_mulliken_charge = mulliken[atoms - 1].sum()
                row["n_electrons_lobster"] = frag_zeff - frag_mulliken_charge
                row["charge_lobster"] = frag_mulliken_charge
            rows.append(row)
        return pd.DataFrame(rows)

    def compute_fragment_bonds(self) -> pd.DataFrame | None:
        """Bonding between the ``PDOSADD`` fragments, from every pair of COHPCAR.

        Each pair of atoms of the cohpGenerator lines is assigned to the two
        fragments that hold its atoms (an atom that is in no fragment belongs to
        ``other``), and -ICOHP (eV, summed over the spins, bonding positive) and
        ICOBI are summed per couple of fragments. A fragment with itself is its
        internal bonding. A pair that two cohpGenerator lines select is counted once.

        Returns
        -------
        pandas.DataFrame or None
            Columns ``a``, ``b`` (fragment names, ``a`` before ``b`` in the control
            file), ``n_pairs``, ``neg_icohp`` and ``icobi`` (NaN without
            ``ICOBILIST.lobster``); None without ``PDOSADD`` or without pairs.
        """
        add_specs = [(k, s) for k, s in enumerate(self.control.pdos_specs, start=1) if s.add_refs is not None]
        if not add_specs or self.icohp is None:
            return None
        owner: dict[int, int] = {}
        names: list[str] = []
        for order, (k, spec) in enumerate(add_specs):
            names.append(spec.legend or f"set {k}")
            for atom in spec.atom_indices(self.core_surface, self.control.pdos_specs, self.structure.symbols):
                owner.setdefault(int(atom), order)
        names.append("other")
        labels = self.cohp_header.pair_labels
        seen: set[tuple[int, int, float]] = set()
        sums: dict[tuple[int, int], list[float]] = {}
        for p in range(min(len(labels), self.icohp.shape[1])):
            _, i1, _, i2, dist = labels[p]
            key = (min(i1, i2), max(i1, i2), round(float(dist), 5))
            if key in seen:
                continue
            seen.add(key)
            a = owner.get(i1, len(names) - 1)
            b = owner.get(i2, len(names) - 1)
            cell = sums.setdefault((min(a, b), max(a, b)), [0.0, 0.0, 0.0])
            cell[0] += 1
            cell[1] += float(-self.icohp[:, p].sum())
            cell[2] += float(self.icobi[:, p].sum()) if self.icobi is not None else float("nan")
        if not sums:
            return None
        rows = [{"a": names[a], "b": names[b], "n_pairs": int(v[0]), "neg_icohp": v[1], "icobi": v[2]}
                for (a, b), v in sorted(sums.items())]
        return pd.DataFrame(rows)

    def compute_mos(
        self,
        coefficient_file: str = "coefficientMatricesLSO1.lobster",
        normalize_sto: bool = False,
    ) -> "MolecularOrbitals":
        """Read the molecular orbitals (LCAO coefficients on LOBSTER's basis).

        Needs ``basisFunctions.lobster``, the coefficient matrices and
        VASP's ``EIGENVAL`` in `lobster_dir`; see `read_molecular_orbitals`.
        The result is stored in ``self.mos`` and returned.
        """
        self.mos = read_molecular_orbitals(
            self.lobster_dir, self.cohp_header.n_spin,
            coefficient_file=coefficient_file, normalize_sto=normalize_sto,
        )
        return self.mos

    def band_edge(self, k: int, spin: str = "alpha") -> float | None:
        """Locate pDOS set `k`'s upper band edge by electron counting.

        Fully automatic: the target electron count (atoms x orbitals)
        is read directly from the control file's own ``PDOS`` directive
        for set `k` (no manual ``target_count`` needed). See
        `pdos_band_edge` for details, including the warning emitted if
        the energy window turns out to be too narrow.

        Parameters
        ----------
        k : int
            A key of `pdos_profiles`/`control.pdos_specs` (1-based), for
            a plain ``PDOS`` set. Not defined for a ``PDOSADD`` fragment
            or the ``"total"`` entry.
        spin : {"alpha", "beta"}, default "alpha"

        Returns
        -------
        float, or None
        """
        spec = self.control.pdos_specs[k - 1]
        if spec.add_refs is not None:
            raise ValueError(
                f"Set {k} is a PDOSADD fragment; band_edge() needs a single "
                "orbital manifold (atoms x orbitals), which a fragment combining "
                "several sets does not have."
            )
        n_atoms = len(spec.atom_indices(self.core_surface, symbols=self.structure.symbols))
        n_orbitals = len(spec.orbitals)
        return pdos_band_edge(self.pdos_profiles[k], n_atoms, n_orbitals, spin=spin)

    def custom_band_window(self, k: int, spin: str = "alpha") -> dict | None:
        """pDOS set `k`'s own ``SET_EMIN``/``SET_EMAX``/``INT``/``SEARCH4`` band window, if any.

        See `custom_band_window_metrics` for what each keyword means.
        Returns None if the set's control-file directive uses none of
        them -- the common case, for which nothing extra is computed
        or shown.
        """
        if not (1 <= k <= len(self.control.pdos_specs)):
            return None
        spec = self.control.pdos_specs[k - 1]
        if spec.add_refs is not None:
            return None
        n_atoms = len(spec.atom_indices(self.core_surface, symbols=self.structure.symbols))
        return custom_band_window_metrics(
            self.pdos_profiles[k], spec, n_atoms, self.cohp_header.e_fermi, spin=spin,
        )

    # -- orchestration ---------------------------------------------------------

    @staticmethod
    def _timed_step(label: str, func):
        """Run `func`, printing one single-line, two-color "Starting:
        <label>... done in <duration>" message: "Starting: ..." in cyan,
        printed (and flushed) before `func` runs, then " done in ..." in
        green appended to that same line once it returns.

        Returns `func`'s return value and the elapsed time in seconds, so
        the caller can both use the result and record the timing.
        """
        print(f"{color.CYAN}Starting: {label}...{color.OFF}", end="", flush=True)
        t0 = time.perf_counter()
        result = func()
        dt = time.perf_counter() - t0
        print(f"{color.GREEN} done in {_format_duration(dt)}{color.OFF}")
        return result, dt

    def run(self) -> None:
        """Run the full Phase-1+PDOSADD pipeline.

        Five steps are individually timed (wall-clock, via
        `time.perf_counter`) and printed live -- a colored "Starting: ..."
        message as each one begins, a "done in ..." message as it ends --
        and recorded in `self.timings`, in seconds, under the keys
        ``"read_inputs"``, ``"read_cohp_coop"``, ``"compute_cohp_coop"``,
        ``"read_dos"`` and ``"compute_pdos"``: structure/control/OUTCAR
        first, then reading and computing COHP/COOP, then reading and
        computing pDOS -- useful to see where time goes on large files,
        as the run progresses rather than only at the end.
        """
        _, self.timings["read_inputs"] = self._timed_step(
            "Read CONTCAR/OUTCAR/selectLOBSTER.in", self.read_inputs
        )
        _, self.timings["read_cohp_coop"] = self._timed_step(
            "Read COHP/COOP", self.read_cohp_coop
        )
        if self.has_cobicar():
            _, self.timings["read_cobi"] = self._timed_step("Read COBI", self.read_cobi)
        if self.has_doe():
            _, self.timings["read_doe"] = self._timed_step("Read DOE", self.read_doe)
        self.cohp_coop_profiles, self.timings["compute_cohp_coop"] = self._timed_step(
            "Calc COHP/COOP", self.compute_cohp_coop_profiles
        )
        _, self.timings["read_dos"] = self._timed_step("Read DOS", self.read_dos)
        self.optimise_gaussian()
        self.pdos_profiles, self.timings["compute_pdos"] = self._timed_step(
            "Calc pDOS", self.compute_pdos
        )

        self.charges = self.compute_charges_magnetic_moments()
        self.fragment_charges = self.compute_fragment_charges()


# ---------------------------------------------------------------------------
# Band-edge location by electron counting
# ---------------------------------------------------------------------------

def find_band_edge(
    energies: np.ndarray, dos: np.ndarray, target_count: float, from_bottom: bool = True
) -> tuple[float, bool]:
    """Locate the energy at which the cumulative integral of a DOS reaches a count.

    Integrates ``|dos|`` (trapezoidal rule) starting from the bottom of
    the energy window (or the top, if ``from_bottom=False``) and
    returns the energy at which the running total first reaches
    ``target_count``. Meant to locate the upper edge of a fully-occupied
    orbital manifold by electron counting, rather than by a fixed
    energy window (Fermi level or Gaussian smearing).

    Parameters
    ----------
    energies : numpy.ndarray
        Band energies, shape ``(n_bands,)``, evenly spaced.
    dos : numpy.ndarray
        Per-band DOS for a *single spin channel* (e.g. ``dos_alpha``
        alone), same shape as `energies`.
    target_count : float
        The cumulative integral value to stop at. For one spin channel,
        a fully occupied 1s + 3p manifold holds 4 electrons (one per
        orbital, one per spin channel): use ``target_count=4`` on
        ``dos_alpha`` or ``dos_beta`` separately, not on their sum
        (which would need ``target_count=8``).
    from_bottom : bool, default True
        Integrate from the bottom of the window upward (the usual
        case) or from the top downward.

    Returns
    -------
    edge : float
        The energy at which the cumulative integral first reaches
        `target_count`. If the total integral never reaches it, the
        last energy in the (possibly reversed) window is returned.
    reached : bool
        False if the cumulative integral over the *whole* window never
        reaches `target_count` -- usually a sign the energy window read
        from COHPCAR/DOSCAR is too narrow to contain the full manifold.
    """
    d_e = float(energies[1] - energies[0])
    absd = np.abs(dos)
    cumulative = np.concatenate(([0.0], np.cumsum((absd[1:] + absd[:-1]) / 2.0 * d_e)))
    scan_energies = energies
    if not from_bottom:
        cumulative = cumulative[-1] - cumulative[::-1]
        scan_energies = energies[::-1]
    reached = bool(cumulative[-1] >= target_count)
    idx = min(int(np.searchsorted(cumulative, target_count)), len(scan_energies) - 1)
    return float(scan_energies[idx]), reached


def pdos_band_edge(
    df: pd.DataFrame, n_atoms: int, n_orbitals: int, spin: str = "alpha",
) -> float | None:
    """Locate a pDOS set's upper band edge by electron counting.

    The target electron count for one spin channel is derived
    automatically from the control file's own ``PDOS`` directive --
    ``n_atoms * n_orbitals`` (one electron per orbital per atom, per
    spin channel, at full occupation) -- so no manual ``target_count``
    is needed.

    Parameters
    ----------
    df : pandas.DataFrame
        One entry of ``SelectLobster.pdos_profiles`` (not the ``"total"``
        entry, which has no single well-defined orbital manifold).
    n_atoms : int
        Number of atoms actually selected for this pDOS set. Use the
        real atom count (e.g. ``len(spec.atom_indices(...))``), not the
        PDOSADD fidelity placeholder ``df.attrs["n_atoms"] == 1``.
    n_orbitals : int
        Number of distinct orbital labels requested (``len(spec.orbitals)``).
    spin : {"alpha", "beta"}, default "alpha"

    Returns
    -------
    float, or None
        The band-edge energy, or None (with a `UserWarning`) if the
        manifold's electron count is never reached over the full
        energy window -- likely because the COHPCAR/DOSCAR energy
        window is too narrow.
    """
    col = "dos_alpha" if spin == "alpha" else "dos_beta"
    if col not in df:
        raise ValueError(f"No {col!r} column in this pDOS profile (spin-unpolarized run?).")
    target = n_atoms * n_orbitals
    edge, reached = find_band_edge(df["energy"].to_numpy(), df[col].to_numpy(), target)
    if not reached:
        warnings.warn(
            f"{df.attrs.get('comment', '')!r}: {col} integral never reached "
            f"{target:.0f} electrons ({n_atoms} atoms x {n_orbitals} orbitals) over "
            f"the full energy window; the COHPCAR/DOSCAR energy window may be too "
            f"narrow to contain this orbital manifold.",
            stacklevel=2,
        )
        return None
    return edge


# ---------------------------------------------------------------------------
# Per-set custom band-center window (``SET_EMIN``/``SET_EMAX``/``INT``/``SEARCH4``)
# ---------------------------------------------------------------------------

def resolve_custom_window(
    spec: PdosSpec, e_fermi: float, e_start: float, e_end: float,
) -> tuple[float, float]:
    """Resolve a ``PDOS`` set's ``SET_EMIN``/``SET_EMAX``/``INT`` window to concrete energies.

    Mirrors the original Fortran's token resolution for the ``INT``
    keyword (``EF`` -> the Fermi energy, ``EMIN``/``EMAX`` -> the full
    read window's own bounds, anything else -> a literal energy),
    falling back to the plain ``SET_EMIN``/``SET_EMAX`` value, then to
    the full window. Both bounds are clamped to ``[e_start, e_end]``.
    """
    lo = e_start
    if spec.int_emin is not None:
        lo = e_fermi if spec.int_emin == "EF" else (e_start if spec.int_emin == "EMIN" else float(spec.int_emin))
    elif spec.set_emin is not None:
        lo = spec.set_emin
    hi = e_end
    if spec.int_emax is not None:
        hi = e_fermi if spec.int_emax == "EF" else (e_end if spec.int_emax == "EMAX" else float(spec.int_emax))
    elif spec.set_emax is not None:
        hi = spec.set_emax
    return max(lo, e_start), min(hi, e_end)


def custom_band_window_metrics(
    df: pd.DataFrame, spec: PdosSpec, n_atoms: int, e_fermi: float, spin: str = "alpha",
) -> dict | None:
    """Band center/width over a set's own custom window, if it defines one.

    Reproduces the original Fortran's ``SET_EMIN``/``SET_EMAX``/``INT``/
    ``SEARCH4`` behaviour: these keywords narrow (or relocate) the
    energy window used for a *mean-and-variance* band center/width
    calculation -- the same calculation as the full-window ``BandC``/
    ``BandW`` that this port's CLI summary no longer prints by default
    (per request: it doesn't carry separate information once the
    Fermi-window ``BandC_F``/``BandW_F0`` are shown). Unlike those,
    this one is only computed, and only shown, for a set that
    explicitly asks for it with one of the four keywords above.

    ``SEARCH4 <av_nel>`` is handled as an automatic upper bound: the
    window's upper edge is the energy at which the cumulative DOS
    integral (from the bottom of the full window) first reaches
    ``av_nel * n_atoms`` electrons -- the same electron-counting
    mechanism as `find_band_edge`, but with a manually chosen target
    instead of one derived from the ``OA``/atom count (see
    `pdos_band_edge` for the automatic version).

    Parameters
    ----------
    df : pandas.DataFrame
        One entry of ``SelectLobster.pdos_profiles``.
    spec : PdosSpec
        The set's own control-file directive.
    n_atoms : int
        Number of atoms actually selected for this set.
    e_fermi : float
        Needed to resolve an ``INT ... EF ...`` token.
    spin : {"alpha", "beta"}, default "alpha"

    Returns
    -------
    dict, or None
        None if `spec` defines no custom window at all. Otherwise a
        dict with ``e_min``, ``e_max``, ``band_center``, ``bandwidth``
        (eV²), ``integrated_dos``, and, for ``SEARCH4``, ``target``
        and ``reached`` (False if the integral never reached the
        target over the full window).
    """
    if not spec.has_custom_window():
        return None
    col = "dos_alpha" if spin == "alpha" else "dos_beta"
    energies = df["energy"].to_numpy()
    dos = df[col].to_numpy()
    e_start, e_end = float(energies[0]), float(energies[-1])

    reached = None
    target = None
    if spec.search4_target is not None:
        target = spec.search4_target * n_atoms
        e_max, reached = find_band_edge(energies, dos, target, from_bottom=True)
        e_min = e_start
    else:
        e_min, e_max = resolve_custom_window(spec, e_fermi, e_start, e_end)

    mask = (energies >= e_min) & (energies <= e_max)
    absd = np.abs(dos[mask])
    e_sel = energies[mask]
    sum_dos = absd.sum()
    band_center = (absd * e_sel).sum() / sum_dos if sum_dos else 0.0
    bandwidth = (absd * (e_sel - band_center) ** 2).sum() / sum_dos if sum_dos else 0.0
    d_e = float(energies[1] - energies[0])
    integrated_dos = d_e / 2.0 * np.sum(absd[1:] + absd[:-1]) if len(absd) > 1 else 0.0

    result = {
        "e_min": e_min, "e_max": e_max,
        "band_center": band_center, "bandwidth": bandwidth,
        "integrated_dos": integrated_dos,
    }
    if target is not None:
        result["target"] = target
        result["reached"] = reached
        if not reached:
            warnings.warn(
                f"{spec.comment.strip()!r}: SEARCH4 target ({spec.search4_target:.2f} /atom) "
                "never reached over the full energy window; the COHPCAR/DOSCAR energy window "
                "may be too narrow.",
                stacklevel=2,
            )
    return result


# ---------------------------------------------------------------------------
# Atomic population / magnetic moment summary tables
# ---------------------------------------------------------------------------

def _banner(title: str, char: str = "-", width: int = REPORT_WIDTH) -> list[str]:
    """A three-line ``char``-ruled, centered section banner, `width` columns wide."""
    return [char * width, title.center(width), char * width]


def format_atomic_population_table(
    charges: pd.DataFrame,
    descriptors: pd.DataFrame | None = None,
    show_wo_smearing: bool = False,
) -> str:
    """Format the per-atom population and charge recall table.

    The block "w. smearing" (s, p, d, total population and charge, from the
    pDOS integrated with the Gaussian smearing window) is always shown. The
    block "w.o. smearing" is added with ``show_wo_smearing``. If
    ``charges`` has a ``charge_lobster`` column, LOBSTER's own Mulliken
    charge follows, as an independent cross-check. If ``descriptors`` is
    given (see `atom_descriptor_table`), the table ends with the LOBSTER
    valence, the oxidation score, the number of contacts, the sum and
    the mean of their -ICOHP in eV, the sum of their ICOBI and the far
    valence (valence minus that sum). A missing value is shown as ``-``.
    A totals row sums the populations and the charges.

    Parameters
    ----------
    charges : pandas.DataFrame
        `SelectLobster.charges`.
    descriptors : pandas.DataFrame, optional
        Output of `atom_descriptor_table`, indexed by the atom number.
    show_wo_smearing : bool, default False
        Also show the block computed without the smearing window.

    Returns
    -------
    str
    """
    has_lobster = "charge_lobster" in charges.columns
    extras = descriptors is not None
    block_w = 39
    n_blocks = 2 if show_wo_smearing else 1
    body_w = 8 + n_blocks * block_w + (n_blocks - 1) * 3
    if has_lobster:
        body_w += 3 + 7
    if extras:
        body_w += 2 + 7 + 2 + 5 + 2 + 4 + 2 + 8 + 2 + 8 + 2 + 10 + 2 + 7 + 2 + 6
    width = max(REPORT_WIDTH, body_w)

    def block(r: "pd.Series | pd.DataFrame", suffix: str, fmt: str = "{:6.2f}", tot_fmt: str = "{:8.2f}") -> str:
        return (
            f"{fmt.format(r['pop_s' + suffix])} {fmt.format(r['pop_p' + suffix])} "
            f"{fmt.format(r['pop_d' + suffix])} {tot_fmt.format(r['pop_total' + suffix])} "
            f"({r['charge' + suffix]:7.2f})"
        )

    def cell(value: float, fmt: str, w: int) -> str:
        return f"{'-':>{w}}" if pd.isna(value) else format(value, fmt).rjust(w)

    # Built by hand, not via `_banner`, to match the original Fortran's own
    # line order: rule, title, the smearing label line (no rule between it
    # and the title), then a rule before the column header.
    title = "Atomic Descriptors" if extras else "Atomic Population (Mulliken)"
    lines = ["-" * width, title.center(width)]
    labels = " " * 8
    if show_wo_smearing:
        labels += "w.o. smearing".center(block_w) + " " * 3
        labels += "w. smearing".center(block_w)
    elif extras:
        labels += "Mulliken Population".center(block_w)
    else:
        labels += "w. smearing".center(block_w)
    if has_lobster:
        labels += " " * (3 + 7)
    lines.append(labels
                 + (f"  {'valence':>7}  {'ox':>5}  {'cn':>4}  {'-ICOHPs':>8}  {'-ICOHPm':>8}  {'-ICOHPm':>10}  {'ICOBIs':>7}  {'Vfar':>6}"
                    if extras else ""))
    if extras:
        lines.append(" " * (len(labels) + 2 + 7 + 2 + 5 + 2 + 4)
                     + f"  {'eV':>8}  {'eV':>8}  {'kcal.mol-1':>10}  {'bond order':^15}")
    lines.append("-" * width)
    one_block = f"{'s':>6} {'p':>6} {'d':>6} {'Total':>8} {'(charge)':>9}"
    header = f"{'':>7} " + "   ".join([one_block] * n_blocks)
    if has_lobster:
        header += f"   {'LOBSTER':>7}"
    lines.append(header)
    for _, r in charges.iterrows():
        atom = int(r["atom"])
        parts = []
        if show_wo_smearing:
            parts.append(block(r, ""))
        parts.append(block(r, "_smearing"))
        line = f"{str(r['symbol']):<2} {atom:>3}. " + "   ".join(parts)
        if has_lobster:
            line += f"   {r['charge_lobster']:7.2f}"
        if extras:
            d = descriptors.loc[atom] if atom in descriptors.index else None
            if d is None:
                d = pd.Series(dtype=float)
            n_cont = d.get("n_contacts", np.nan)
            line += (
                "  " + cell(d.get("valence", np.nan), ".2f", 7)
                + "  " + cell(d.get("oxidation_score", np.nan), ".2f", 5)
                + "  " + cell(n_cont, ".0f", 4)
                + "  " + cell(d.get("-icohp_sum / eV", np.nan), ".1f", 8)
                + "  " + cell(d.get("-icohp_mean / eV", np.nan), ".1f", 8)
                + "  " + cell(ev_to_kcal_per_mol(d.get("-icohp_mean / eV", np.nan)), ".1f", 10)
                + "  " + cell(d.get("icobi_sum", np.nan), ".2f", 7)
                + "  " + cell(d.get("valence_far", np.nan), ".2f", 6)
            )
        lines.append(line)
    lines.append("-" * width)
    sum_cols = ["pop_s", "pop_p", "pop_d", "pop_total", "charge"]
    sum_cols += [c + "_smearing" for c in sum_cols]
    if has_lobster:
        sum_cols.append("charge_lobster")
    tot = charges[sum_cols].sum()
    parts = []
    if show_wo_smearing:
        parts.append(block(tot, "", "{:6.1f}", "{:8.1f}"))
    parts.append(block(tot, "_smearing", "{:6.1f}", "{:8.1f}"))
    totals_line = f"{'':>7} " + "   ".join(parts)
    if has_lobster:
        totals_line += f"   {tot['charge_lobster']:7.2f}"
    if extras and "oxidation_score" in descriptors:
        ox = descriptors["oxidation_score"].to_numpy(dtype=float)
        if np.isfinite(ox).any():
            ox_sum = round(float(np.nansum(ox)), 2) + 0.0
            totals_line += "  " + " " * 7 + "  " + cell(ox_sum, ".2f", 5)
    lines.append(totals_line)
    return "\n".join(lines)


CHARGE_ANOMALY_THRESHOLD = 0.05


def gaussian_summary_lines(run: "SelectLobster") -> list[str]:
    """The two Gaussian widths: the one of LOBSTER and the integration offset used here.

    Returns
    -------
    list of str
        Plain-text lines (no colours), also used in the window.
    """
    sigma = getattr(run, "lobster_sigma", None)
    x = run.control.gaussian_width
    s_l = f"{sigma:g} eV" if sigma is not None else "not found (tetrahedron?)"
    mode = {"auto": "optimised", "lobster": "from LOBSTER", "value": "from the input"}[run.gaussian_mode]
    lines = [f"Gaussian smearing of LOBSTER:       sigma = {s_l}",
             f"Integration offset of selectLOBSTER: GAUSSIAN = {x:+.3f} eV ({mode})"]
    g = run.gaussian_opt
    if g is not None and "failed" in g:
        lines.append(g["failed"])
    elif g is not None:
        base = "the middle of the gap" if g["base_shift"] else "E_F"
        how = (f"plateau of {g['plateau_width']:.2f} eV, middle taken" if g["plateau_width"] > 0.05
               else f"slope {g['slope']:.1f} e/eV")
        lines.append(f"  N = {g['n_electrons']:.3f} e at {base} {x:+.3f} eV, target {g['target']:.0f} e ({how})")
        if not g["converged"]:
            lines.append("  Warning: the number of electrons is not reached within -0.3 to +0.5 eV.")
        if g["mae"] is not None:
            tail = f", {g['mae_sigma']:.4f} e at sigma" if g["mae_sigma"] is not None else ""
            lines.append(f"  MAE of the charges vs LOBSTER (Mulliken): {g['mae']:.4f} e here, "
                         f"{g['mae_zero']:.4f} e at offset 0{tail}")
    return lines


def charge_anomaly_lines(
    run: "SelectLobster", threshold: float = CHARGE_ANOMALY_THRESHOLD
) -> list[str]:
    """Red warning lines when the total pDOS charge departs from LOBSTER's.

    Compares the sum over the atoms of the charge integrated here (column
    ``charge_smearing``, the one printed in the population table) with the
    sum of LOBSTER's Mulliken charges. A difference larger than `threshold`
    (in `e`) is flagged as an anomaly, most often caused by a ``GAUSSIAN``
    width that does not match the smearing used by LOBSTER.

    Parameters
    ----------
    run : SelectLobster
        A run whose charges were computed.
    threshold : float, default 0.05
        Largest tolerated absolute difference, in `e`.

    Returns
    -------
    list of str
        The message lines, empty when the charges agree or when LOBSTER's
        charges are not available.
    """
    charges = run.charges
    if charges is None or "charge_lobster" not in charges.columns:
        return []
    total = float(charges["charge_smearing"].sum())
    total_lobster = float(charges["charge_lobster"].sum())
    diff = total - total_lobster
    if not np.isfinite(diff) or abs(diff) <= threshold:
        return []
    sigma = run.control.gaussian_width
    sigma_lobster = read_lobster_smearing(run.lobster_dir)
    head = (f"{color.RED}Anomaly: the total charge ({total:.2f} e) differs from the total Mulliken "
            f"charge of LOBSTER ({total_lobster:.2f} e) by {diff:+.2f} e (threshold {threshold:g} e).{color.OFF}")
    user_value_differs = (run.gaussian_from_input and sigma_lobster is not None
                          and abs(sigma - sigma_lobster) > 1e-9)
    if user_value_differs:
        tail = (f"GAUSSIAN ({sigma:g} eV) in the selectlobster input differs from the smearing of "
                f"LOBSTER ({sigma_lobster:g} eV): remove the directive to use the value of LOBSTER.")
    elif run.gaussian_mode == "auto":
        tail = (f"GAUSSIAN was optimised ({sigma:+.3f} eV) from the electron count; the remaining "
                "difference is probably a spilling or projection effect, not the integration limit.")
    elif run.gaussian_from_input:
        tail = (f"GAUSSIAN ({sigma:g} eV) matches the smearing of LOBSTER, so the charges are expected "
                "to agree: try another value of GAUSSIAN in the selectlobster input.")
    else:
        tail = (f"GAUSSIAN ({sigma:g} eV) was read from LOBSTER, so the charges are expected to agree: "
                "try defining another value of GAUSSIAN in the selectlobster input.")
    return [head, f"{color.RED}{tail}{color.OFF}"]


OS_SUM_THRESHOLD = 0.05


BOND_ORDER_COVERAGE_WARNING = 0.90


def bond_order_coverage_lines(
    atoms_table: "pd.DataFrame | None",
    threshold: float = BOND_ORDER_COVERAGE_WARNING,
) -> list[str]:
    """Share of the total bond order that the listed contacts carry.

    The valence of an atom is the sum of its bond orders with all the
    other atoms, and the ICOBI sum of its contacts counts only the pairs
    of the ``cohpGenerator`` lines. Summed over the atoms, both count
    every pair twice, so their ratio is the share of the total bond order
    that the listed pairs carry. Below `threshold` the line is yellow and
    a wider distance range is suggested.

    Parameters
    ----------
    atoms_table : pandas.DataFrame or None
        Output of `atom_descriptor_table`.
    threshold : float, default 0.90
        Coverage under which the line is highlighted.

    Returns
    -------
    list of str
        One line, or nothing when the valences or the ICOBI are missing.
    """
    if atoms_table is None or not {"valence", "icobi_sum"} <= set(atoms_table.columns):
        return []
    both = atoms_table[["valence", "icobi_sum"]].dropna()
    total = float(both["valence"].sum())
    if both.empty or total <= 0.0:
        return []
    listed = float(both["icobi_sum"].sum())
    share = listed / total
    line = (f"Bond order of the listed contacts: {listed:.1f} of {total:.1f} "
            f"(sum of the valences), {100.0 * share:.0f} %")
    if share < threshold:
        return [f"{color.YELLOW}{line}{color.OFF}",
                f"{color.YELLOW}The other pairs are not in the cohpGenerator lines: a wider "
                f"distance range includes them.{color.OFF}"]
    return [line]


def oxidation_score_sum_lines(
    run: "SelectLobster",
    atoms_table: "pd.DataFrame | None",
    threshold: float = OS_SUM_THRESHOLD,
) -> list[str]:
    """Flag a sum of the oxidation scores that departs from the total charge.

    The ab initio oxidation scores of Reitz, Mueller and Dronskowski
    redistribute the electrons of the system, so their sum must equal the
    total charge of the system (0 for a neutral one), like the sum of the
    Mulliken charges of LOBSTER. A larger discrepancy than `threshold`
    (in `e`) is flagged in red.

    Parameters
    ----------
    run : SelectLobster
        A run whose charges were computed.
    atoms_table : pandas.DataFrame or None
        Output of `atom_descriptor_table`.
    threshold : float, default 0.05
        Largest tolerated absolute difference, in `e`.

    Returns
    -------
    list of str
        The red warning lines, empty when the sum is consistent or when the
        scores are not available. The sum itself is printed at the bottom of
        the ``ox`` column of the Atomic Descriptors table.
    """
    if atoms_table is None or "oxidation_score" not in atoms_table:
        return []
    scores = atoms_table["oxidation_score"].to_numpy(dtype=float)
    if not np.isfinite(scores).any():
        return []
    total = float(np.nansum(scores))
    charges = run.charges
    total_lobster = None
    if charges is not None and "charge_lobster" in charges.columns:
        total_lobster = float(charges["charge_lobster"].sum())
    ref = 0.0 if total_lobster is None else total_lobster
    if abs(total - ref) > threshold:
        return [f"{color.RED}Anomaly: the sum of the oxidation scores ({round(total, 2) + 0.0:.2f} e) "
                f"differs from the total Mulliken charge of LOBSTER ({round(ref, 2) + 0.0:.2f} e) "
                f"by more than {threshold:g} e.{color.OFF}",
                f"{color.RED}The sum should match the total charge of the system: check the "
                f"OxidationScores.lobster file.{color.OFF}"]
    return []


def read_lobster_spilling(lobster_dir: str | Path) -> list[tuple[float, float]]:
    """Absolute total and charge spilling (%) of LOBSTER, one tuple per spin.

    Read from ``lobsterout``; an empty list when the file or the lines are
    missing.
    """
    try:
        text = "\n".join(_read_lines(_find_lobster_file(lobster_dir, "lobsterout")))
    except (FileNotFoundError, OSError):
        return []
    found = re.findall(
        r"abs\. total\s+spilling:\s*([0-9.]+)%\s*abs\. charge spilling:\s*([0-9.]+)%", text)
    return [(float(t), float(c)) for t, c in found]


def format_electron_summary(run: "SelectLobster") -> str:
    """Total electron count and total magnetic moment below the Atomic
    Population table, for the two integration limits.

    The limit is the Fermi level of VASP, or the middle of the HOMO-LUMO
    gap (word "midgap" in blue) when `SelectLobster.apply_mid_gap` shifted
    it. The percentage in parentheses is the integrated number of
    electrons minus the VASP electron count, over that count, times 100
    (omitted without OUTCAR). The absolute charge spilling of LOBSTER,
    read from ``lobsterout``, is recalled below.
    """
    total = run.pdos_profiles["total"].attrs["band_metrics"]
    n_spin = run.cohp_header.n_spin
    n_elect = run.outcar_electron_count[0] if run.outcar_electron_count is not None else None
    blue = getattr(color, "BLUE", "\033[94m")
    midgap = f"{blue}midgap{color.OFF}"
    shifted = run.mid_gap is not None
    labels = (
        ("EF + " + midgap + " only" if shifted else "EF only", "integrated_dos_fermi"),
        ("EF + " + midgap + " + smearing" if shifted else "EF+smearing", "integrated_dos_smearing"),
    )

    lines = []
    for label, key in labels:
        i_alpha = total["alpha"][key]
        i_beta = total["beta"][key] if n_spin == 2 else 0.0
        n_total = i_alpha + i_beta
        lines.append(f"-----> {label}")
        text = f"Total number of electrons: {n_total:7.1f}"
        if n_elect:
            text += f" (%spilling: {round(100.0 * (n_total - n_elect) / n_elect, 1) + 0.0:.1f})"
        lines.append(text)
        if n_spin == 2:
            lines.append(f"Total magnetic moment: {i_alpha - i_beta:6.1f}")
    for spin, (_, chg) in enumerate(read_lobster_spilling(run.lobster_dir), start=1):
        suffix = f" (spin {spin})" if n_spin == 2 else ""
        lines.append(f"LOBSTER spilling{suffix}: abs. charge {chg:.2f} %")
    return "\n".join(lines)


def read_lobster_smearing(lobster_dir: str | Path) -> float | None:
    """Gaussian smearing width (eV) that LOBSTER actually used.

    Read from ``lobsterout`` ("Gaussian smearing integration (sigma=0.2eV)"),
    else from ``gaussianSmearingWidth`` in ``lobsterin``. Returns None when
    neither file gives it (e.g. tetrahedron integration).
    """
    lobster_dir = Path(lobster_dir)
    for name, pattern in (
        ("lobsterout", r"Gaussian smearing integration \(sigma=\s*([0-9.eE+-]+)\s*eV"),
        ("lobsterin", r"(?im)^\s*gaussianSmearingWidth\s+([0-9.eE+-]+)"),
    ):
        try:
            text = _find_lobster_file(lobster_dir, name).read_text(errors="replace")
        except FileNotFoundError:
            continue
        m = re.search(pattern, text)
        if m:
            return float(m.group(1))
    return None


def lobster_settings_lines(lobster_dir: str | Path) -> list[str]:
    """Summary of the LOBSTER run, in a simplified format.

    The settings come from ``lobsterin`` (energy window and step, basis set
    and functions, smearing, decimals, bonds, other keywords) and a few
    facts from ``lobsterout`` (version, threads, spilling, wall time).
    Nothing is printed for a file that cannot be found.

    Parameters
    ----------
    lobster_dir : str or Path
        Directory with the LOBSTER output files.

    Returns
    -------
    list of str
        The lines to print, empty if neither file is available.
    """
    lobster_dir = Path(lobster_dir)

    def read(name: str) -> str:
        try:
            return _find_lobster_file(lobster_dir, name).read_text(errors="replace")
        except (FileNotFoundError, OSError):
            return ""

    text_in, text_out = read("lobsterin"), read("lobsterout")
    if not text_in and not text_out:
        return []

    values: dict[str, list[str]] = {}
    basis: list[str] = []
    bonds: list[str] = []
    others: list[str] = []
    handled = {"cohpstartenergy", "cohpendenergy", "cohpsteps", "basisset",
               "gaussiansmearingwidth", "usedecimalplaces"}
    for raw in text_in.splitlines():
        line = re.split(r"[!#]", raw, maxsplit=1)[0].strip()
        if not line:
            continue
        tokens = line.split()
        key = tokens[0].lower()
        if key in handled:
            values[key] = tokens[1:]
        elif key == "basisfunctions":
            basis.append(" ".join(tokens[1:]))
        elif key == "cohpgenerator":
            low = [t.lower() for t in tokens]
            try:
                r1, r2 = tokens[low.index("from") + 1], tokens[low.index("to") + 1]
                types = [tokens[i + 1] for i, t in enumerate(low) if t == "type"]
                bonds.append(f"{'-'.join(types)} {r1}-{r2} A")
            except (ValueError, IndexError):
                bonds.append(" ".join(tokens[1:]))
        else:
            others.append(" ".join(tokens))

    lines = ["LOBSTER settings (lobsterin, simplified)"]
    first = text_out.splitlines()[0].strip() if text_out else ""
    threads = re.search(r"using (\d+) threads", text_out)
    if first.startswith("LOBSTER"):
        lines.append(f"  version:        {first}" + (f", {threads.group(1)} threads" if threads else ""))
    if "basisset" in values:
        lines.append(f"  basis set:      {values['basisset'][0]}")
    if basis:
        lines.append(f"  basis functions: {' | '.join(basis)}")
    window = [values.get(k, ["?"])[0] for k in ("cohpstartenergy", "cohpendenergy")]
    if "cohpstartenergy" in values or "cohpendenergy" in values:
        steps = values.get("cohpsteps", [""])[0]
        extra = ""
        if steps.isdigit() and window[0] != "?" and window[1] != "?":
            try:
                extra = f", {steps} points (step {(float(window[1]) - float(window[0])) / int(steps):.4f} eV)"
            except ValueError:
                extra = ""
        lines.append(f"  energy window: {window[0]} to {window[1]} eV{extra}")
    sigma = read_lobster_smearing(lobster_dir)
    lines.append("  smearing:       "
                 + (f"Gaussian, {sigma:g} eV" if sigma is not None else "not found (tetrahedron?)"))
    lines.append(f"  decimal places: {values['usedecimalplaces'][0] if 'usedecimalplaces' in values else '5 (default)'}")
    if bonds:
        lines.append(f"  bonds ({len(bonds)}):     " + "; ".join(bonds))
    if others:
        lines.append("  other keywords: " + ", ".join(others))
    spill = re.findall(r"abs\. total\s+spilling:\s*([0-9.]+)%\s*abs\. charge spilling:\s*([0-9.]+)%",
                       text_out)
    if spill:
        shown = "; ".join(f"spin {i}: {t}% total, {c}% charge" for i, (t, c) in enumerate(spill, 1))
        lines.append(f"  spilling:       {shown}")
    wall = re.search(r"finished in\s+(\d+) h\s+(\d+) min\s+(\d+) s", text_out)
    if wall:
        lines.append(f"  wall time:      {wall.group(1)} h {wall.group(2)} min {wall.group(3)} s")
    return lines


# Elements of the d block: the d-band center is only meaningful for them.
TRANSITION_METALS = frozenset(
    "Sc Ti V Cr Mn Fe Co Ni Cu Zn Y Zr Nb Mo Tc Ru Rh Pd Ag Cd "
    "La Hf Ta W Re Os Ir Pt Au Hg Ac Rf Db Sg Bh Hs Mt Ds Rg Cn".split()
)


def read_valences(path: str | Path, n_atoms: int) -> np.ndarray:
    """Total valence of each atom from ``Valences.lobster``.

    The orbital valences (IDOV) of an atom are summed over its basis
    functions and over the spin channels.

    Parameters
    ----------
    path : str or Path
        ``Valences.lobster``.
    n_atoms : int
        Number of atoms.

    Returns
    -------
    numpy.ndarray, shape (n_atoms,)
        Total valence, NaN for an atom that is not in the file.
    """
    total = np.full(n_atoms, np.nan)
    current = None
    for line in _read_lines(path):
        tokens = line.split()
        if tokens and tokens[0].lower() == "total":
            continue  # per-atom total row, already the sum of the orbital rows
        if len(tokens) >= 4 and tokens[0].isdigit() and tokens[1].isalpha():
            current = int(tokens[0]) - 1
            if not 0 <= current < n_atoms:
                current = None
                continue
            total[current] = 0.0
            values = tokens[3:]
        elif current is not None and len(tokens) >= 2:
            values = tokens[1:]
        else:
            continue
        try:
            total[current] += sum(float(v) for v in values)
        except ValueError:
            continue
    return total


def read_oxidation_scores(path: str | Path, n_atoms: int) -> np.ndarray:
    """Oxidation score of each atom from ``OxidationScores.lobster``.

    Parameters
    ----------
    path : str or Path
    n_atoms : int

    Returns
    -------
    numpy.ndarray, shape (n_atoms,)
        NaN for an atom that is not in the file.
    """
    scores = np.full(n_atoms, np.nan)
    for line in _read_lines(path):
        tokens = line.split()
        if len(tokens) >= 3 and tokens[0].isdigit() and tokens[1].isalpha():
            index = int(tokens[0]) - 1
            if 0 <= index < n_atoms:
                try:
                    scores[index] = float(tokens[2])
                except ValueError:
                    pass
    return scores


def read_icohplist_pairs(path: str | Path, n_spin: int) -> pd.DataFrame:
    """Atoms, distance and integrated COHP of each pair of ``ICOHPLIST.lobster``.

    Handles the layout of LOBSTER 6 (both spins in columns of one block)
    and the older one (one block per spin).

    Parameters
    ----------
    path : str or Path
    n_spin : int

    Returns
    -------
    pandas.DataFrame
        Columns ``atom1``, ``atom2`` (1-indexed), ``distance`` / Angstrom and
        ``icohp`` / eV, summed over the spins.
    """
    return _read_integrated_pairs(path, n_spin, "icohp")


def read_icobilist_pairs(path: str | Path, n_spin: int) -> pd.DataFrame:
    """Atoms, distance and integrated COBI of each pair of ``ICOBILIST.lobster``.

    The integrated COBI at the Fermi level is the bond order of the pair.
    Same layouts as `read_icohplist_pairs`.

    Parameters
    ----------
    path : str or Path
    n_spin : int

    Returns
    -------
    pandas.DataFrame
        Columns ``atom1``, ``atom2`` (1-indexed), ``distance`` / Angstrom and
        ``icobi``, summed over the spins.
    """
    return _read_integrated_pairs(path, n_spin, "icobi")


def _read_integrated_pairs(path: str | Path, n_spin: int, name: str) -> pd.DataFrame:
    """Shared reader of ``ICOHPLIST.lobster`` and ``ICOBILIST.lobster``."""
    rows = [t for t in (l.split() for l in _read_lines(path))
            if len(t) >= 8 and t[0].isdigit()]
    label = re.compile(r"^[A-Za-z]+(\d+)$")
    records = []
    n_pairs = len(rows)
    blocks = 1
    if n_spin == 2 and n_pairs % 2 == 0 and all(len(t) == len(rows[0]) for t in rows):
        # old layout: the same pair list written twice, once per spin
        first = [t[1:3] for t in rows[: n_pairs // 2]]
        second = [t[1:3] for t in rows[n_pairs // 2:]]
        if first == second:
            blocks = 2
    n_unique = n_pairs // blocks
    for p in range(n_unique):
        tokens = rows[p]
        m1, m2 = label.match(tokens[1]), label.match(tokens[2])
        if not (m1 and m2):
            continue
        if blocks == 2:
            icohp = float(tokens[-1]) + float(rows[p + n_unique][-1])
        else:
            icohp = sum(float(v) for v in tokens[len(tokens) - n_spin:])
        records.append((int(m1.group(1)), int(m2.group(1)), float(tokens[3]), icohp))
    return pd.DataFrame(records, columns=["atom1", "atom2", "distance", name])


def atom_descriptor_table(run: "SelectLobster") -> pd.DataFrame:
    """One row per atom with the descriptors that LOBSTER gives, for ML or Jmol.

    Columns: element, role (core or surface, from ``CoreSurfaceAtoms.dat``
    when there is one), Mulliken and Loewdin charges, magnetic moment,
    total valence, oxidation score, and the statistics of the integrated
    -COHP of the contacts of the atom (number, sum, mean, strongest,
    weakest). For the atoms of a transition metal only, the d-band center
    relative to the Fermi level (window of the BandC_F of the report) and
    the number of d electrons below the Fermi level; both are left empty
    for the other elements, since a d band is not defined for them. The
    files that are missing give empty columns.

    Parameters
    ----------
    run : SelectLobster
        A run that has been completed (charges and pDOS are needed).

    Returns
    -------
    pandas.DataFrame
        Indexed by the atom number, from 1.
    """
    n_atoms = run.structure.n_atoms
    charges = run.charges
    table = pd.DataFrame(index=np.arange(1, n_atoms + 1))
    table.index.name = "atom"
    table["element"] = list(run.structure.symbols)
    role = np.full(n_atoms, "", dtype=object)
    if run.core_surface is not None:
        role[np.asarray(run.core_surface.core, dtype=int) - 1] = "core"
        role[np.asarray(run.core_surface.surface, dtype=int) - 1] = "surface"
    table["role"] = role
    nan = np.full(n_atoms, np.nan)
    table["q_mulliken / e"] = (
        charges["charge_lobster"].to_numpy() if "charge_lobster" in charges else nan)
    table["q_loewdin / e"] = (
        charges["charge_loewdin_lobster"].to_numpy()
        if "charge_loewdin_lobster" in charges else nan)
    table["magmom / muB"] = charges["magmom"].to_numpy() if "magmom" in charges else nan

    for column, name, reader in (
        ("valence", "Valences.lobster", read_valences),
        ("oxidation_score", "OxidationScores.lobster", read_oxidation_scores),
    ):
        try:
            table[column] = reader(_find_lobster_file(run.lobster_dir, name), n_atoms)
        except (FileNotFoundError, OSError, ValueError, IndexError):
            table[column] = nan

    contacts = ["n_contacts", "-icohp_sum / eV", "-icohp_mean / eV",
                "-icohp_max / eV", "-icohp_min / eV"]
    for column in contacts:
        table[column] = np.nan
    try:
        pairs = read_icohplist_pairs(
            _find_lobster_file(run.lobster_dir, "ICOHPLIST.lobster"), run.cohp_header.n_spin)
    except (FileNotFoundError, OSError, ValueError, IndexError):
        pairs = pd.DataFrame(columns=["atom1", "atom2", "distance", "icohp"])
    if len(pairs):
        long = pd.concat([
            pairs[["atom1", "icohp"]].rename(columns={"atom1": "atom"}),
            pairs[["atom2", "icohp"]].rename(columns={"atom2": "atom"}),
        ])
        long["bond"] = -long["icohp"]
        stats = long.groupby("atom")["bond"].agg(["count", "sum", "mean", "max", "min"])
        stats.columns = contacts
        table.update(stats)
        table["n_contacts"] = table["n_contacts"].fillna(0)

    bond_orders = ["icobi_sum", "icobi_mean", "icobi_max"]
    for column in bond_orders:
        table[column] = np.nan
    try:
        cobi = read_icobilist_pairs(
            _find_lobster_file(run.lobster_dir, "ICOBILIST.lobster"), run.cohp_header.n_spin)
    except (FileNotFoundError, OSError, ValueError, IndexError):
        cobi = pd.DataFrame(columns=["atom1", "atom2", "distance", "icobi"])
    if len(cobi):
        long = pd.concat([
            cobi[["atom1", "icobi"]].rename(columns={"atom1": "atom"}),
            cobi[["atom2", "icobi"]].rename(columns={"atom2": "atom"}),
        ])
        stats = long.groupby("atom")["icobi"].agg(["sum", "mean", "max"])
        stats.columns = bond_orders
        table.update(stats)
    # The valence is the sum of the ICOBI with all the other atoms, so the
    # difference with the contacts of the lines is the bond order with the
    # atoms that they do not list (second neighbours, ...). NaN when the
    # valences or the bond orders are missing.
    table["valence_far"] = table["valence"] - table["icobi_sum"]

    table["d_center / eV"] = np.nan
    table["d_electrons"] = np.nan
    table["d_center_cond / eV"] = np.nan
    table["d_center_full / eV"] = np.nan
    header = run.cohp_header
    for i, block in enumerate(run.atom_blocks):
        if run.structure.symbols[i].capitalize() not in TRANSITION_METALS:
            continue
        d_cols = [k for k, orb in enumerate(block.orbitals)
                  if orb.upper().lstrip("0123456789").startswith("D")]
        if not d_cols:
            continue
        dos = block.dos[:, d_cols, :].sum(axis=1)  # shape (n_bands, n_spin)
        total = _band_metrics(dos.sum(axis=1), header)
        table.loc[i + 1, "d_center / eV"] = total["band_center_fermi_window"] - header.e_fermi
        table.loc[i + 1, "d_electrons"] = total["integrated_dos_fermi"]
        table.loc[i + 1, "d_center_cond / eV"] = total["band_center_conduction"] - header.e_fermi
        table.loc[i + 1, "d_center_full / eV"] = total["band_center"] - header.e_fermi
    return table


def format_atom_table(table: pd.DataFrame) -> str:
    """Fixed-width text of `atom_descriptor_table`, empty cells shown as ``-``."""
    return table.to_string(float_format=lambda x: f"{x:.3f}", na_rep="-")


def band_center_scan(
    df: pd.DataFrame,
    e_fermi: float,
    emax_offsets: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0),
    e_min: float | None = None,
    n_orbitals: float | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Band center and integrated DOS versus the upper integration limit.

    For each spin channel, the band center is the mean energy, weighted
    by the absolute value of the DOS, over ``[e_min, E_F + offset]``,
    for every offset in `emax_offsets`. This is the scan one does by hand with repeated
    ``INT EMIN EMAX SET_EMIN x SET_EMAX y`` lines.

    Parameters
    ----------
    df : pandas.DataFrame
        One entry of ``SelectLobster.pdos_profiles``.
    e_fermi : float
        Fermi energy / eV (same scale as ``df['energy']``).
    emax_offsets : tuple of float
        Upper limits relative to E_F / eV.
    e_min : float, optional
        Lower limit / eV. Default: the bottom of the energy grid.
    n_orbitals : float, optional
        Unused for the numbers; kept so callers can pass the expected
        number of states per set for their own checks.

    Returns
    -------
    dict
        ``{"alpha": {...}, "beta": {...}}`` where each inner dict has
        arrays ``emax`` (absolute, eV), ``center`` (eV) and ``integral``
        (number of states), one entry per offset.
    """
    energies = df["energy"].to_numpy()
    lo = float(energies[0]) if e_min is None else max(e_min, float(energies[0]))
    d_e = float(energies[1] - energies[0])
    out: dict[str, dict[str, np.ndarray]] = {}
    for spin, col in (("alpha", "dos_alpha"), ("beta", "dos_beta")):
        if col not in df:
            continue
        absd = np.abs(df[col].to_numpy())
        emax = np.array([e_fermi + off for off in emax_offsets])
        centers = np.zeros(len(emax))
        integrals = np.zeros(len(emax))
        for i, hi in enumerate(emax):
            mask = (energies >= lo) & (energies <= hi)
            w = absd[mask]
            tot = w.sum()
            centers[i] = (w * energies[mask]).sum() / tot if tot else 0.0
            integrals[i] = d_e / 2.0 * np.sum(w[1:] + w[:-1]) if len(w) > 1 else 0.0
        out[spin] = {"emax": emax, "center": centers, "integral": integrals}
    return out


def format_band_center_scan(
    run: "SelectLobster",
    emax_offsets: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0),
    tol: float = 0.01,
) -> str:
    """Text report of `band_center_scan` for every atom-based pDOS set.

    The lower limit is the set's own ``SET_EMIN``/``INT`` value if it
    has one, otherwise the bottom of the grid. For each spin the
    report gives the band center (eV) and the integrated number of
    states per atom, then the smallest offset above which the center
    stays within `tol` eV of its value at the largest offset.
    """
    e_fermi = run.cohp_header.e_fermi
    lines = [f"Band-center scan versus the upper limit (E_F + offset), tolerance {tol:.2f} eV"]
    head = "  offset / eV " + " ".join(f"{o:7.2f}" for o in emax_offsets)
    for k, df in run.pdos_profiles.items():
        if not isinstance(k, int) or not (1 <= k <= len(run.control.pdos_specs)):
            continue
        spec = run.control.pdos_specs[k - 1]
        if spec.add_refs is not None:
            continue
        n_atoms = max(df.attrs.get("n_atoms", 1), 1)
        e_min = None
        if spec.set_emin is not None:
            e_min = spec.set_emin
        elif spec.int_emin not in (None, "EMIN"):
            e_min = e_fermi if spec.int_emin == "EF" else float(spec.int_emin)
        scan = band_center_scan(df, e_fermi, emax_offsets, e_min=e_min)
        low = "grid bottom" if e_min is None else f"{e_min:.2f} eV"
        lines.append(f"  {k}: {df.attrs['comment']}")
        lines.append(f"     lower limit: {low}")
        lines.append("  " + head)
        for spin, res in scan.items():
            lines.append(f"     {spin:<5} BandC / eV " + " ".join(f"{c:7.2f}" for c in res["center"]))
            lines.append(f"     {spin:<5} Int./atom  " + " ".join(f"{i / n_atoms:7.2f}" for i in res["integral"]))
            ok = np.abs(res["center"] - res["center"][-1]) <= tol
            first = next((i for i in range(len(ok)) if ok[i:].all()), len(ok) - 1)
            lines.append(f"     {spin:<5} converged from E_F + {emax_offsets[first]:.2f} eV")
        if len(scan) == 2:
            diff = scan["beta"]["center"] - scan["alpha"]["center"]
            lines.append("     beta-alpha BandC / eV " + " ".join(f"{d:+7.2f}" for d in diff))
    return "\n".join(lines)


def format_convergence_report(run: "SelectLobster", max_step_over_sigma: float = 1.0 / 3.0) -> str:
    """Numerical-convergence diagnostics for the pDOS/pCOHP energy grid.

    Reports the energy grid and decimals, the step/smearing ratio, the
    electrons lying below the energy window (from the integrated total
    DOS), and, for each COHP analysis, the gap between the integral
    recomputed from the profile ("calc") and LOBSTER's analytic one
    ("read"). The "read" values do not depend on the grid, so the gap
    measures the discretization and window errors of the profiles.

    Parameters
    ----------
    run : SelectLobster
        A run whose COHP/COOP profiles were computed.
    max_step_over_sigma : float, default 1/3
        Empirical limit on step / Gaussian width above which a warning
        is printed (a rule of thumb, not a LOBSTER criterion).
    """
    h = run.cohp_header
    sigma_in = run.control.gaussian_width
    sigma_lobster = read_lobster_smearing(run.lobster_dir)
    sigma = sigma_lobster if sigma_lobster is not None else max(sigma_in, 0.01)
    ratio = h.delta_e / sigma if sigma > 0 else float("inf")
    lines = _banner("Numerical convergence of the energy grid")
    lines.append(f"Energy window: {h.e_start - h.e_fermi:9.3f} to {h.e_end - h.e_fermi:7.3f} eV"
                 f" (relative to E_F), {h.n_bands} points")
    origin = "lobsterout/lobsterin" if sigma_lobster is not None else "GAUSSIAN keyword"
    lines.append(f"Energy step:   {h.delta_e:9.5f} eV   Gaussian width: {sigma:6.3f} eV ({origin})"
                 f"   step / width: {ratio:5.2f}")
    lines.append(f"Decimals written by LOBSTER: {h.decimal_places}")
    notes = []
    if ratio > max_step_over_sigma:
        notes.append(f"step / width > {max_step_over_sigma:.2f}: profiles are coarsely "
                     f"sampled; use COHPSteps so the step is <= {sigma * max_step_over_sigma:.4f} eV.")
    if run.gaussian_mode == "value" and sigma_lobster is not None and abs(sigma_lobster - sigma_in) > 1e-9:
        notes.append(f"LOBSTER smearing ({sigma_lobster:g} eV) differs from GAUSSIAN "
                     f"({sigma_in:g} eV) in selectLOBSTER.in: set 'gaussianSmearingWidth' "
                     f"in the lobsterin and the same GAUSSIAN value here.")
    if h.decimal_places < 7:
        notes.append("fewer than 7 decimals: add 'useDecimalPlaces 7' to the lobsterin.")
    if run.total_dos is not None and run.outcar_electron_count is not None:
        n_spin = h.n_spin
        idos = run.total_dos[:, 1 + n_spin:1 + 2 * n_spin]
        inside = float(np.sum(idos[max(h.n_bands_f - 1, 0)]))
        n_elec = run.outcar_electron_count[0]
        below = n_elec - inside
        lines.append(f"Electrons below the window (from VASP count and integrated DOS): {below:8.3f}")
    gaps = []
    for k, df in run.cohp_coop_profiles.items():
        integ = df.attrs["integrated"]
        calc, read = integ["cohp_calc"], integ["cohp_read"]
        gaps.append((k, df.attrs["comment"], calc, read))
    lines.append("")
    lines.append(f"{'#':>2} {'ICOHP calc':>11} {'ICOHP read':>11} {'diff':>9} {'diff / %':>9}  analysis")
    for k, comment, calc, read in gaps:
        diff = calc - read
        pct = 100.0 * diff / read if read != 0.0 else float("nan")
        lines.append(f"{k:2d} {calc:11.4f} {read:11.4f} {diff:9.4f} {pct:9.2f}  {comment[:40]}")
    worst = max((abs(c - r) / abs(r) * 100.0 for _, _, c, r in gaps if r != 0.0), default=0.0)
    lines.append(f"Largest relative gap calc/read: {worst:.2f} %")
    if worst > 1.0:
        notes.append("calc/read gap above 1 %: refine the step and/or lower COHPStartEnergy.")
    for n in notes:
        lines.append(f"{color.YELLOW}Warning: {n}{color.OFF}")
    return "\n".join(lines)


def format_fragment_table(frag: pd.DataFrame, show_wo_smearing: bool = False) -> str:
    """Format the PDOSADD fragment summary, two lines per fragment.

    Line 1 is the set number and the full control-file directive; line 2
    is a compact recall of, in this order: electron count, charge and
    magnetic moment without smearing (only if `show_wo_smearing`), the
    same with smearing, and LOBSTER's own electron count and charge (each
    group only if the corresponding columns exist).

    Parameters
    ----------
    frag : pandas.DataFrame
        `SelectLobster.fragment_charges`.
    show_wo_smearing : bool, default False
        Also print the group without smearing (``--print-wo-smearing``).
    """
    width = REPORT_WIDTH
    lines = ["-" * width, "Fragment Analysis".center(width), "-" * width]
    has_mag = "magmom" in frag
    has_lob = "n_electrons_lobster" in frag
    for _, r in frag.iterrows():
        lines.append(f"{int(r['set']):>2}: {r['comment']}")
        parts = []
        if show_wo_smearing:
            parts.append(
                f"w.o. smearing: Ne {r['n_electrons']:7.2f} Q {r['charge']:5.2f}"
                + (f" mu {r['magmom']:5.2f}" if has_mag else "")
            )
        label = "w. smearing: " if show_wo_smearing else ""
        parts += [
            f"{label}Ne {r['n_electrons_smearing']:7.2f} Q {r['charge_smearing']:5.2f}"
            + (f" mu {r['magmom_smearing']:5.2f}" if has_mag else ""),
        ]
        if has_lob:
            parts.append(f"LOBSTER: Ne {r['n_electrons_lobster']:7.2f} Q {r['charge_lobster']:5.2f}")
        lines.append("    " + " | ".join(parts))
    return "\n".join(lines)


def format_fragment_bond_table(bonds: pd.DataFrame) -> str:
    """Format `SelectLobster.fragment_bonds`: one line per couple of fragments."""
    width = REPORT_WIDTH
    lines = ["-" * width, "Bonding between fragments (pairs of the cohpGenerator lines)".center(width), "-" * width,
             f"{'fragments':<44}{'pairs':>7}{'-ICOHP / eV':>14}{'ICOBI':>10}"]
    for _, r in bonds.iterrows():
        name = r["a"] if r["a"] == r["b"] else f"{r['a']} - {r['b']}"
        label = f"{name} (intra)" if r["a"] == r["b"] else f"{name} (inter)"
        lines.append(f"{label:<44}{int(r['n_pairs']):>7}{r['neg_icohp']:>14.3f}{r['icobi']:>10.3f}")
    return "\n".join(lines)


def format_magnetic_moment_table(
    charges: pd.DataFrame,
    show_wo_smearing: bool = False,
    vasp_magnetization: float | None = None,
) -> str | None:
    """Format the per-atom s/p/d magnetic-moment recall table.

    Only the block computed with smearing is printed by default. The
    moments are alpha - beta, as in the OUTCAR magnetization printed on
    the last line.

    Parameters
    ----------
    charges : pandas.DataFrame
        `SelectLobster.charges`.
    show_wo_smearing : bool, default False
        Also print the block computed without smearing
        (``--print-wo-smearing``).
    vasp_magnetization : float, optional
        Total magnetization read from the OUTCAR, printed under the totals
        with two decimals.

    Returns
    -------
    str, or None
        None if the run is spin-unpolarized (no ``magmom`` column).
    """
    if "magmom" not in charges:
        return None
    width = REPORT_WIDTH
    blocks = [("magmom_s", "magmom_p", "magmom_d", "magmom")]
    if not show_wo_smearing:
        blocks = []
    blocks.append(tuple(c + "_smearing" for c in ("magmom_s", "magmom_p", "magmom_d", "magmom")))

    def row_text(r: "pd.Series") -> str:
        return "   ".join(
            f"{round(r[a], 2) + 0.0:6.2f} {round(r[b], 2) + 0.0:6.2f} "
            f"{round(r[c], 2) + 0.0:6.2f} {round(r[d], 2) + 0.0:8.2f}" for a, b, c, d in blocks
        )

    lines = ["-" * width, "Magnetic Moment (alpha - beta)".center(width)]
    if show_wo_smearing:
        lines.append(" " * 5 + "w.o. smearing".center(29) + " " * 3 + "w. smearing".center(29))
    lines.append("-" * width)
    lines.append(f"{'':>4} " + "   ".join(f"{'s':>6} {'p':>6} {'d':>6} {'Total':>8}" for _ in blocks))
    for _, r in charges.iterrows():
        lines.append(f"{int(r['atom']):>4} {row_text(r)}")
    lines.append("-" * width)
    cols = [c for block in blocks for c in block]
    tot = charges[cols].sum()
    lines.append(f"{'':>4} {row_text(tot)}")
    if vasp_magnetization is not None:
        lines.append(f"VASP magnetization: {vasp_magnetization:.2f}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# jMol coupling: Mulliken-charge and band-center color-script recall
# ---------------------------------------------------------------------------

#: Jmol color gradient (dark blue -> white -> dark red, 15 steps), used for
#: both the Mulliken-charge and the band-center recall scripts below.
_JMOL_COLOR_GRADIENT = (
    'color "colorcharge = [x0000FF] [x2424FF] [x4848FF] [x6D6DFF] '
    "[x9191FF] [xB6B6FF] [xDADAFF] [xFFFFFF] [xFFDADA] [xFFB6B6] "
    '[xFF9191] [xFF6D6D] [xFF4848] [xFF2424] [xFF0000]";'
)


#: Jmol color gradient of the ICOHP script (ColorBrewer BuGn, very pale -> dark green, 15 steps): a weak
#: bond is nearly white, a strong one is dark. Red and blue are kept for the charges.
_JMOL_ICOHP_GRADIENT = (
    'color "colorcohp = [xF0F9FB] [xE6F5F9] [xD9F1F0] [xCCECE6] [xAFE1D5] '
    "[x94D6C5] [x77C9B0] [x5EBE9B] [x4BB382] [x38A367] "
    '[x28914D] [x16803C] [x026F2E] [x005A24] [x00441B]";'
)


def _jmol_section(title: str, data_file: str, lo: float, hi: float, icohp: bool = False,
                  decimals: int = 2, bold: bool = True, label_color: str | None = None) -> list[str]:
    """One Jmol recall block: a title, underline, color gradient, the
    ``load()``/``color atoms`` command (with its ``RANGE``), and the label
    offset -- same four-line shape for both Mulliken charges and band
    centers. With ``icohp=True`` the pale-to-dark-green gradient and black labels
    of the ICOHP script are used instead of the blue-white-red ones. `decimals` is the number of
    decimals of the labels, `bold` writes them in bold and `label_color` overrides their color.
    """
    gradient, name, label = ((_JMOL_ICOHP_GRADIENT, "colorcohp", "black") if icohp
                             else (_JMOL_COLOR_GRADIENT, "colorcharge", "black"))
    return [
        f" {title}",
        f" {'-' * len(title)}",
        "",
        f" {gradient}",
        f' {{*}}.partialCharge = load("{data_file}") ; color atoms property '
        f'partialcharge "{name}" RANGE {lo:.2f} {hi:.2f} ; label %3.{decimals}P;',
        f" color label {label_color or label} ; font label 24{' SansSerif Bold' if bold else ''} ; set labeloffset 7 0 ; background white;",
    ]


def _plotc_keys(run: "SelectLobster") -> list[int]:
    """Plain (non-PDOSADD) pDOS set indices with ``PLOTC`` set.

    ``PLOTC`` on a PDOSADD set is skipped (not supported -- see
    `SelectLobster.per_atom_band_center_f`), rather than raising.
    """
    return [
        k for k in run.pdos_profiles
        if isinstance(k, int)
        and run.control.pdos_specs[k - 1].plot_band_center
        and run.control.pdos_specs[k - 1].add_refs is None
    ]


def jmol_coupling_lines(run: "SelectLobster") -> list[str]:
    """Build the "jMol coupling" recall block for the CLI summary.

    Two kinds of ready-to-paste Jmol script: one coloring atoms by
    Mulliken charge (``run.charges["charge"]``, one value per atom, blue
    = most positive, red = most negative), from ``charges-LOBSTER.dat``
    -- the fixed name the original Fortran itself writes its own charges
    to -- and, one per pDOS set with ``PLOTC`` set in the control file,
    one coloring atoms by that set's own atom-resolved band center
    (BandC_F0, computed from each atom's own DOS over the set's
    orbitals -- see `SelectLobster.per_atom_band_center_f`), masked to
    that set's own fragment (blue = lowest/deepest, red = highest/
    closest to E_Fermi). Both RANGE bounds are computed from this run's
    own data, not fixed constants. The data file name, ``bc<nnn>F-EF.dat``
    (``<nnn>`` = the pDOS set's own index, zero-padded to 3 digits), is
    the same naming the original Fortran used (``fbc = "bc" // i2c(3, k)``).

    The per-atom data these scripts ``load()`` is written by
    `write_jmol_data_files`; this function only builds the text, so it
    is always shown even when that hasn't been called.
    """
    lines = list(_banner("jMol coupling"))

    if "charge_lobster" in run.charges:
        for title, data_file, column in (
            ("Mulliken Charges", "CHARGESM.dat", "charge_lobster"),
            ("Loewdin Charges", "CHARGESL.dat", "charge_loewdin_lobster"),
        ):
            max_abs = float(np.ceil(np.abs(run.charges[column].to_numpy()).max() * 10) / 10)
            if lines[-1] != "" and not lines[-1].startswith("-"):
                lines.append("")
            lines += _jmol_section(title, data_file, max_abs, -max_abs)
    else:
        max_abs_charge = float(
            np.ceil(np.abs(run.charges["charge"].to_numpy()).max() * 10) / 10
        )
        lines += _jmol_section(
            "Mulliken Charges", "charges-LOBSTER.dat", max_abs_charge, -max_abs_charge
        )

    for k in _plotc_keys(run):
        spec = run.control.pdos_specs[k - 1]
        atoms = spec.atom_indices(
            run.core_surface, all_specs=run.control.pdos_specs, symbols=run.structure.symbols
        )
        band_c_f0 = run.per_atom_band_center_f(k) - run.cohp_header.e_fermi
        fragment_values = band_c_f0[atoms - 1]
        lines.append("")
        lines += _jmol_section(
            f"Band Centers, set {k}"
            + (f": {(spec.legend or spec.comment or '').strip()}" if (spec.legend or spec.comment) else "")
            + f" ({len(atoms)} atom{'s' if len(atoms) != 1 else ''})", f"bc{k:03d}F-EF.dat",
            float(fragment_values.min()), float(fragment_values.max()),
        )
    for item in jmol_script_items(run):
        if item["key"] in ("oxidation_score", "valence"):
            lines.append("")
            ox = item["key"] == "oxidation_score"
            lines += _jmol_section(item["title"], item["data_file"], item["lo"], item["hi"],
                                   decimals=1 if ox else 2, bold=ox, label_color="black" if ox else None)
        elif item.get("kind") == "bonds":
            lines.append("")
            lines += _jmol_section("ICOHP of the atoms (sum over their bonds)",
                                   item["data_file"], item["lo"], item["hi"], icohp=True)
            lines.append(f" One color per bond too: see jmol_{item['key']}.spt ({len(item['bonds'])} bonds)")
    return lines


_GRADIENT_HEX = re.findall(r"\[x([0-9A-Fa-f]{6})\]", _JMOL_COLOR_GRADIENT)
_ICOHP_GRADIENT_HEX = re.findall(r"\[x([0-9A-Fa-f]{6})\]", _JMOL_ICOHP_GRADIENT)


def _gradient_hex(value: float, lo: float, hi: float, icohp: bool = False) -> str:
    """Color of the Jmol gradient ``colorcharge`` for `value` in ``[lo, hi]``.

    Same mapping as ``color atoms property ... RANGE lo hi``: `lo` gives the
    first color (blue), `hi` the last one (red); values outside are clipped.
    """
    t = 0.5 if hi == lo else (value - lo) / (hi - lo)
    colors = _ICOHP_GRADIENT_HEX if icohp else _GRADIENT_HEX
    return colors[int(round(min(max(t, 0.0), 1.0) * (len(colors) - 1)))]


def _jmol_atom_arrays(run: "SelectLobster") -> dict[str, np.ndarray]:
    """Per-atom descriptors shown by the Jmol scripts (empty when unavailable).

    Keys ``oxidation_score``, ``valence`` and ``icohp_sum`` (the sum of the
    -ICOHP of the contacts of each atom, in eV); a key is absent when its
    file is missing or its values are not all finite.
    """
    try:
        table = atom_descriptor_table(run)
    except Exception:
        return {}
    out: dict[str, np.ndarray] = {}
    for key, column in (("oxidation_score", "oxidation_score"), ("valence", "valence"),
                        ("icohp_sum", "-icohp_sum / eV")):
        values = table[column].to_numpy(dtype=float)
        if len(values) and np.all(np.isfinite(values)):
            out[key] = values
    return out


def _icohp_bond_list(run: "SelectLobster") -> tuple[list[tuple[int, int, float]], int]:
    """Bonds of ``ICOHPLIST.lobster`` for the Jmol bond script.

    Returns
    -------
    bonds : list of (int, int, float)
        Atom numbers (from 1) and -ICOHP / eV of each pair that lies inside the
        cell (the distance of the structure matches the listed one).
    n_skipped : int
        Number of pairs left out because they go through a periodic boundary.
    """
    try:
        pairs = read_icohplist_pairs(
            _find_lobster_file(run.lobster_dir, "ICOHPLIST.lobster"), run.cohp_header.n_spin)
    except (FileNotFoundError, OSError, ValueError, IndexError):
        return [], 0
    xyz = np.asarray(run.structure.xyz, dtype=float)
    bonds, skipped = [], 0
    for a, b, d, icohp in pairs.itertuples(index=False):
        if a == b or max(a, b) > len(xyz) or abs(np.linalg.norm(xyz[a - 1] - xyz[b - 1]) - d) > 0.1:
            skipped += 1
            continue
        bonds.append((int(a), int(b), float(-icohp)))
    return bonds, skipped


def jmol_script_items(run: "SelectLobster") -> list[dict]:
    """The Jmol color scripts of the run, one item per script.

    Same scripts as `jmol_coupling_lines` (Mulliken and Loewdin charges, and
    one band-center script per pDOS set with ``PLOTC``), but as data, so that
    each one can be written to its own file and launched on its own.

    Returns
    -------
    list of dict
        Keys ``key`` (file-name stem, e.g. ``"charges_mulliken"``), ``title``,
        ``data_file`` (the per-atom ``.dat`` file the script loads), ``lo`` and
        ``hi`` (the ``RANGE`` bounds of the color scale).
    """
    items: list[dict] = []
    if "charge_lobster" in run.charges:
        for key, title, data_file, column in (
            ("charges_mulliken", "Mulliken charges", "CHARGESM.dat", "charge_lobster"),
            ("charges_loewdin", "Loewdin charges", "CHARGESL.dat", "charge_loewdin_lobster"),
        ):
            bound = float(np.ceil(np.abs(run.charges[column].to_numpy()).max() * 10) / 10)
            items.append({"key": key, "title": title, "data_file": data_file, "lo": bound, "hi": -bound})
    else:
        bound = float(np.ceil(np.abs(run.charges["charge"].to_numpy()).max() * 10) / 10)
        items.append({"key": "charges_mulliken", "title": "Mulliken charges",
                      "data_file": "charges-LOBSTER.dat", "lo": bound, "hi": -bound})
    for k in _plotc_keys(run):
        spec = run.control.pdos_specs[k - 1]
        atoms = spec.atom_indices(
            run.core_surface, all_specs=run.control.pdos_specs, symbols=run.structure.symbols
        )
        values = (run.per_atom_band_center_f(k) - run.cohp_header.e_fermi)[atoms - 1]
        what = (spec.legend or spec.comment or "").strip()
        items.append({"key": f"bandcenter_set{k}",
                      "title": f"Band centers, set {k}" + (f": {what}" if what else "") + f" ({len(atoms)} atom{'s' if len(atoms) != 1 else ''})",
                      "data_file": f"bc{k:03d}F-EF.dat", "lo": float(values.min()), "hi": float(values.max())})
    arrays = _jmol_atom_arrays(run)
    for key, title, data_file in (
        ("oxidation_score", "Oxidation scores", "OXSCORE.dat"),
        ("valence", "Valences (sum of the bond orders)", "VALENCE.dat"),
    ):
        if key in arrays:
            bound = float(np.ceil(np.abs(arrays[key]).max() * 10) / 10) or 1.0
            lo, hi = (bound, -bound) if key == "oxidation_score" else (float(arrays[key].min()), float(arrays[key].max()))
            items.append({"key": key, "title": title, "data_file": data_file, "lo": lo, "hi": hi})
    bonds, skipped = _icohp_bond_list(run)
    if bonds and "icohp_sum" in arrays:
        values = [v for _, _, v in bonds]
        items.append({
            "key": "icohp_bonds", "kind": "bonds",
            "title": "ICOHP of the bonds (one color per bond) and of the atoms (sum over their bonds)",
            "data_file": "ICOHPATOMS.dat",
            "lo": float(arrays["icohp_sum"].min()), "hi": float(arrays["icohp_sum"].max()),
            "bonds": bonds, "bond_lo": float(min(values)), "bond_hi": float(max(values)),
            "skipped": skipped})
    return items


def _jmol_bond_lines(item: dict) -> list[str]:
    """Jmol commands that draw and color the bonds of the ``icohp_bonds`` item.

    The bonds of Jmol are replaced by the pairs of ``ICOHPLIST.lobster``.
    ``set bondmode AND`` makes ``color bonds`` act only on the bonds whose two
    atoms are selected, so each pair is selected and colored on its own.
    """
    lines = [
        "# bonds: -ICOHP / eV, %.2f (pale) to %.2f (dark green), atoms: sum over their bonds" % (
            item["bond_lo"], item["bond_hi"]),
        "background white; connect delete; set bondmode AND; wireframe 0.15; spacefill 23%;",
        'set echo top left; font echo 16; color echo black; echo "bonds: -ICOHP / eV, %.2f (pale) to %.2f (dark green)'
        ' / atoms: sum over their bonds";' % (item["bond_lo"], item["bond_hi"]),
    ]
    if item.get("skipped"):
        lines.append("# %d pair(s) through a periodic boundary are not drawn" % item["skipped"])
    for a, b, value in item["bonds"]:
        color = _gradient_hex(value, item["bond_lo"], item["bond_hi"], icohp=True)
        lines.append("connect {atomno=%d} {atomno=%d} single; select atomno=%d,atomno=%d; "
                     "color bonds [x%s];" % (a, b, a, b, color))
    lines.append("select all;")
    return lines


def write_jmol_script_files(run: "SelectLobster", output_dir: Path) -> list[dict]:
    """Write one ``jmol_<key>.spt`` script per item of `jmol_script_items`.

    Each script starts by loading the structure (``CONTCAR.xyz``, else
    ``CONTCAR.cif``, else the structure file itself), then colors the atoms.
    File names are relative to `output_dir`: run the script from that folder,
    for instance ``jmol -s jmol_charges_mulliken.spt``. The ``.dat`` files are
    written by `write_jmol_data_files`.

    Returns
    -------
    list of dict
        The items of `jmol_script_items`, each with the added keys ``file``
        (script file name) and ``text`` (script content).
    """
    output_dir = Path(output_dir)
    structure = next((n for n in ("CONTCAR.xyz", "CONTCAR.cif") if (output_dir / n).exists()),
                     Path(run._structure_file).name)
    items = jmol_script_items(run)
    for item in items:
        shown = _titled_xyz(output_dir, structure, item["key"], item["title"]) if structure.endswith(".xyz") else structure
        lines = [f'load "{shown}";']
        ox = item["key"] == "oxidation_score"   # oxidation scores: one decimal, bold, black
        lines += [t.strip() for t in _jmol_section(item["title"], item["data_file"], item["lo"], item["hi"],
                                                    icohp=item.get("kind") == "bonds",
                                                    decimals=1 if ox else 2, bold=ox, label_color="black" if ox else None)
                  if t.strip() and not t.strip().startswith("-")]
        lines[1] = "# " + lines[1]
        if item.get("kind") == "bonds":
            lines += _jmol_bond_lines(item)
        item["file"] = f"jmol_{item['key']}.spt"
        item["text"] = "\n".join(lines) + "\n"
        (output_dir / item["file"]).write_text(item["text"])
    return items


def write_jmol_data_files(run: "SelectLobster", output_dir: Path) -> None:
    """Write the per-atom ``.dat`` files that `jmol_coupling_lines`'s
    recall scripts ``load()`` -- plain, one value per line, in atom order.

    ``charges-LOBSTER.dat`` always; ``CHARGESM.dat`` (Mulliken) and
    ``CHARGESL.dat`` (Loewdin), the per-atom charges of LOBSTER's own
    ``CHARGE.lobster``, when that file is present. For every pDOS set with ``PLOTC``
    set (see `_plotc_keys`): ``bc<nnn>F.dat`` (each atom's own absolute
    BandC_F, for every atom in the structure -- not just that set's own
    fragment, matching the original Fortran) and ``bc<nnn>F-EF.dat``
    (the same, shifted by ``-E_Fermi`` and masked to 0.0 outside that
    set's own fragment -- the one `jmol_coupling_lines` recalls).
    """
    charges = run.charges.sort_values("atom")["charge"].to_numpy()
    (output_dir / "charges-LOBSTER.dat").write_text(
        "\n".join(f"{c:.6f}" for c in charges) + "\n"
    )
    if "charge_lobster" in run.charges:
        by_atom = run.charges.sort_values("atom")
        for file_name, column in (
            ("CHARGESM.dat", "charge_lobster"),
            ("CHARGESL.dat", "charge_loewdin_lobster"),
        ):
            (output_dir / file_name).write_text(
                "\n".join(f"{c:.6f}" for c in by_atom[column]) + "\n"
            )

    for key, file_name in (("oxidation_score", "OXSCORE.dat"), ("valence", "VALENCE.dat"),
                           ("icohp_sum", "ICOHPATOMS.dat")):
        values = _jmol_atom_arrays(run).get(key)
        if values is not None:
            (output_dir / file_name).write_text("\n".join(f"{v:.6f}" for v in values) + "\n")

    for k in _plotc_keys(run):
        spec = run.control.pdos_specs[k - 1]
        atoms = spec.atom_indices(
            run.core_surface, all_specs=run.control.pdos_specs, symbols=run.structure.symbols
        )
        band_c_f = run.per_atom_band_center_f(k)
        (output_dir / f"bc{k:03d}F.dat").write_text(
            "\n".join(f"{v:.6f}" for v in band_c_f) + "\n"
        )
        masked_f0 = np.zeros(run.structure.n_atoms)
        masked_f0[atoms - 1] = band_c_f[atoms - 1] - run.cohp_header.e_fermi
        (output_dir / f"bc{k:03d}F-EF.dat").write_text(
            "\n".join(f"{v:.6f}" for v in masked_f0) + "\n"
        )


# ---------------------------------------------------------------------------
# pDOS set colors (``COLOR`` directive in the control file)
# ---------------------------------------------------------------------------

#: matplotlib's default ("tab10") color cycle, used as a fallback for any
#: pDOS set with no explicit ``COLOR`` in the control file.
_MPL_DEFAULT_COLOR_CYCLE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]


# Colours of the elements for the pDOS sets (``PDOSCOLORS`` directive). Jmol: the CPK table of Jmol
# (org.jmol.c.PAL.argbsCpk, elements 1 to 109); RasMol: the table of RasMol as listed in Jmol
# (PAL.argbsCpkRasmol, strong colours, light grey carbon). Avogadro: the table of Avogadro 2 (avogadrolibs,
# elementdata.h), which is the Jmol one with a few changes for contrast (H, C, N, F).
_PALETTE_JMOL = (
    "H ffffff He d9ffff Li cc80ff Be c2ff00 B ffb5b5 C 909090 N 3050f8 O ff0d0d F 90e050 Ne "
    "b3e3f5 Na ab5cf2 Mg 8aff00 Al bfa6a6 Si f0c8a0 P ff8000 S ffff30 Cl 1ff01f Ar 80d1e3 K "
    "8f40d4 Ca 3dff00 Sc e6e6e6 Ti bfc2c7 V a6a6ab Cr 8a99c7 Mn 9c7ac7 Fe e06633 Co f090a0 Ni "
    "50d050 Cu c88033 Zn 7d80b0 Ga c28f8f Ge 668f8f As bd80e3 Se ffa100 Br a62929 Kr 5cb8d1 Rb "
    "702eb0 Sr 00ff00 Y 94ffff Zr 94e0e0 Nb 73c2c9 Mo 54b5b5 Tc 3b9e9e Ru 248f8f Rh 0a7d8c Pd "
    "006985 Ag c0c0c0 Cd ffd98f In a67573 Sn 668080 Sb 9e63b5 Te d47a00 I 940094 Xe 429eb0 Cs "
    "57178f Ba 00c900 La 70d4ff Ce ffffc7 Pr d9ffc7 Nd c7ffc7 Pm a3ffc7 Sm 8fffc7 Eu 61ffc7 Gd "
    "45ffc7 Tb 30ffc7 Dy 1fffc7 Ho 00ff9c Er 00e675 Tm 00d452 Yb 00bf38 Lu 00ab24 Hf 4dc2ff Ta "
    "4da6ff W 2194d6 Re 267dab Os 266696 Ir 175487 Pt d0d0e0 Au ffd123 Hg b8b8d0 Tl a6544d Pb "
    "575961 Bi 9e4fb5 Po ab5c00 At 754f45 Rn 428296 Fr 420066 Ra 007d00 Ac 70abfa Th 00baff Pa "
    "00a1ff U 008fff Np 0080ff Pu 006bff Am 545cf2 Cm 785ce3 Bk 8a4fe3 Cf a136d4 Es b31fd4 Fm "
    "b31fba Md b30da6 No bd0d87 Lr c70066 Rf cc0059 Db d1004f Sg d90045 Bh e00038 Hs e6002e Mt "
    "eb0026"
)
_PALETTE_RASMOL = (
    "H ffffff He ffc0cb Li b22222 B 00ff00 C c8c8c8 N 8f8fff O f00000 F daa520 Na 0000ff Mg "
    "228b22 Al 808090 Si daa520 P ffa500 S ffc832 Cl 00ff00 Ca 808090 Ti 808090 Cr 808090 Mn "
    "808090 Fe ffa500 Ni a52a2a Cu a52a2a Zn a52a2a Br a52a2a Ag 808090 I a020f0 Ba ffa500 Au "
    "daa520"
)
_PALETTE_AVOGADRO = (
    "H f0f0f0 He d9ffff Li cc80ff Be c2ff00 B ffb5b5 C 7f7f7f N 3050ff O ff0d0d F b2ffff Ne "
    "b2e3f5 Na ab5bf2 Mg 8aff00 Al bfa6a6 Si f0c8a0 P ff8000 S ffff30 Cl 1ff01f Ar 80d1e3 K "
    "8f40d4 Ca 3dff00 Sc e6e6e6 Ti bfc2c7 V a6a6ab Cr 8a99c7 Mn 9c7ac7 Fe e06633 Co f090a0 Ni "
    "50d050 Cu c88033 Zn 7d80b0 Ga c28f8f Ge 668f8f As bd80e3 Se ffa100 Br a62929 Kr 5cb8d1 Rb "
    "702eb0 Sr 00ff00 Y 94ffff Zr 94e0e0 Nb 73c2c9 Mo 54b5b5 Tc 3b9e9e Ru 248f8f Rh 0a7d8c Pd "
    "006985 Ag c0c0c0 Cd ffd98f In a67573 Sn 668080 Sb 9e63b5 Te d37a00 I 940094 Xe 429eb0 Cs "
    "57178f Ba 00c900 La 70d4ff Ce ffffc7 Pr d9ffc7 Nd c7ffc7 Pm a3ffc7 Sm 8fffc7 Eu 61ffc7 Gd "
    "45ffc7 Tb 30ffc7 Dy 1fffc7 Ho 00ff9c Er 00e675 Tm 00d452 Yb 00bf38 Lu 00ab24 Hf 4dc2ff Ta "
    "4da6ff W 2194d6 Re 266696 Os 266696 Ir 175487 Pt d0d0e0 Au ffd123 Hg b8c2d0 Tl a6544d Pb "
    "575961 Bi 9e4fb5 Po ab5c00 At 754f45 Rn 428296 Fr 420066 Ra 007c00 Ac 70aaf9 Th 00baff Pa "
    "00a0ff U 008eff Np 007fff Pu 006bff Am 545bf2 Cm 775be2 Bk 894fe2 Cf a035d3 Es b21ed3 Fm "
    "b21eba Md b20ca5 No bc0c87 Lr c60066 Rf cc0059 Db d1004f Sg d80044 Bh e00038 Hs e5002d Mt "
    "e80026 Ds ea0023 Rg ed0021 Cn ef001e Nh f2001c Fl f40019 Mc f70016 Lv f90014 Ts fc0011 Og "
    "ff000f"
)


def _parse_palette(text: str) -> dict[str, str]:
    """Dictionary element -> hex colour (without ``#``) of a palette written as ``"H ffffff He d9ffff ..."``."""
    words = text.split()
    return {words[i]: "#" + words[i + 1] for i in range(0, len(words), 2)}


ELEMENT_PALETTES: dict[str, dict[str, str]] = {
    "jmol": _parse_palette(_PALETTE_JMOL),
    "avogadro": _parse_palette(_PALETTE_AVOGADRO),
    "rasmol": _parse_palette(_PALETTE_RASMOL),
}


def _luminance(hex_color: str) -> float:
    """Relative luminance (0 to 1) of ``#rrggbb``."""
    r, g, b = (int(hex_color[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _mix(hex_color: str, other: tuple[int, int, int], fraction: float) -> str:
    """``hex_color`` mixed with the colour `other` (``fraction`` of it)."""
    rgb = [int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{int(round(c + (o - c) * fraction)):02x}" for c, o in zip(rgb, other))


def _lab(hex_color: str) -> tuple[float, float, float]:
    """CIELAB coordinates (D65) of ``#rrggbb``."""
    rgb = [int(hex_color[i:i + 2], 16) / 255.0 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    x = (0.4124 * lin[0] + 0.3576 * lin[1] + 0.1805 * lin[2]) / 0.95047
    y = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    z = (0.0193 * lin[0] + 0.1192 * lin[1] + 0.9505 * lin[2]) / 1.08883

    def f(v: float) -> float:
        return v ** (1 / 3) if v > 0.008856 else 7.787 * v + 16 / 116

    fx, fy, fz = f(x), f(y), f(z)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def color_distance(a: str, b: str) -> float:
    """Perceptual distance (CIE76 delta E) between two ``#rrggbb`` colours; about 20 is easy to tell apart."""
    return math.dist(_lab(a), _lab(b))


def _turn_hue(hex_color: str, degrees: float, saturation: float | None = None) -> str:
    """`hex_color` with its hue turned by `degrees` (and, for a grey, a given saturation)."""
    import colorsys
    r, g, b = (int(hex_color[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    if saturation is not None and s < 0.1:
        s = saturation
    r, g, b = colorsys.hls_to_rgb((h + degrees / 360.0) % 1.0, l, s)
    return "#" + "".join(f"{int(round(c * 255)):02x}" for c in (r, g, b))


def element_color_candidates(base: str) -> list[str]:
    """Colours to try, in order, for the pDOS sets of one element.

    The first is the colour of the element (made darker if it is too pale to be seen on a white
    page, as H in the Jmol table); then a darker and a lighter shade of it, then turns of its hue
    (a grey gets a tint to have a hue to turn), each with its darker and lighter shades.
    """
    first = base
    while _luminance(first) > 0.72:
        first = _mix(first, (0, 0, 0), 0.15)

    def shades(color: str) -> list[str]:
        light = _mix(color, (255, 255, 255), 0.45)
        if _luminance(light) > 0.85:
            light = _mix(color, (0, 0, 0), 0.60)
        return [color, _mix(color, (0, 0, 0), 0.40), light]

    out = shades(first)
    for degrees in (40, -40, 80, -80, 120, -120):
        out += shades(_turn_hue(first, degrees, saturation=0.45))
    return out


def distinct_set_colors(bases: list[str], taken: list[str] | None = None, min_distance: float = 20.0) -> list[str]:
    """Pick one colour per pDOS set, each one easy to tell from all the others.

    `bases` holds the colour of the element of each set, in the order of the sets, `taken` the colours that
    are already used (those the user chose). For each set the candidates of `element_color_candidates` are
    tried in order and the first one that is at least `min_distance` (delta E in CIELAB) from every colour
    already used is kept; when none is, the candidate that is the farthest from the others is. The sets of
    one element so keep its colour and then take shades and turns of it, and an element whose colour is
    close to that of another one (C and H are both grey) is told apart too.
    """
    used = list(taken or [])
    chosen: list[str] = []
    for base in bases:
        candidates = element_color_candidates(base)
        best, best_gap = candidates[0], -1.0
        for color in candidates:
            gap = min((color_distance(color, u) for u in used), default=1e9)
            if gap >= min_distance:
                best = color
                break
            if gap > best_gap:
                best, best_gap = color, gap
        chosen.append(best)
        used.append(best)
    return chosen


def element_set_color(base: str, n: int) -> str:
    """Colour of the `n`-th (0-based) pDOS set of the same element, ignoring the other elements.

    The first set has the colour of the element (darker if it is too pale to be seen on a white page);
    `distinct_set_colors` is what `SelectLobster.apply_pdos_palette` uses to keep all the sets apart.
    """
    return distinct_set_colors([base] * (n + 1))[n]


def resolve_pdos_color(color: str | None, index: int) -> str:
    """Resolve a pDOS set's plotting color.

    Parameters
    ----------
    color : str or None
        The ``COLOR`` value from the control file's ``PDOS``/``PDOSADD``
        directive (an HTML hex code such as ``"#c71417"`` or a standard
        color name such as ``"blue"``), or None if the directive had no
        ``COLOR`` keyword.
    index : int
        0-based position among the pDOS sets with no explicit color,
        used to pick from matplotlib's default color cycle as a
        fallback, so consecutive uncolored sets still get distinct colors.

    Returns
    -------
    str
        A color string usable by both matplotlib and Plotly.

    Notes
    -----
    The line itself uses this color at full opacity; `plot_pdos_cohp_figure`
    draws a filled-area version of the same profile at the set's own
    ``ALPHA`` opacity (50% by default), with the total DOS always drawn
    separately, in black with a ~0.3 opacity gray fill.
    """
    if color:
        return color
    return _MPL_DEFAULT_COLOR_CYCLE[index % len(_MPL_DEFAULT_COLOR_CYCLE)]


# ---------------------------------------------------------------------------
# Interactive plotting (replaces the original tool's xmgrace .agr output)
# ---------------------------------------------------------------------------

def plot_cohp_coop(df: pd.DataFrame, template: str = "plotly_white"):
    """Build an interactive Plotly figure of one COHP profile.

    Replaces the original Fortran tool's xmgrace (``.agr``) output: this
    returns a live ``plotly`` figure instead of a static plot file, with
    hover tooltips and pan/zoom. Call ``.show()`` on the result in a
    notebook, or ``.write_html(...)`` to save it.

    COHP is the only property ever drawn: COOP is a different quantity
    the user doesn't analyze, so it is never overlaid here even when it
    was computed (``df`` may still carry a ``"coop"`` column if
    `SelectLobster` was run with ``compute_coop=True``; use it
    numerically if wanted, but it isn't plotted).

    Parameters
    ----------
    df : pandas.DataFrame
        One entry of ``SelectLobster.cohp_coop_profiles`` (columns
        ``energy``, ``cohp``; metadata in ``df.attrs``, as set by
        `SelectLobster.compute_cohp_coop_profiles`).
    template : str, default "plotly_white"
        Plotly template name.

    Returns
    -------
    plotly.graph_objects.Figure
        Energy runs along the y-axis and -COHP along the x-axis (the
        usual convention for COHP diagrams), with a dotted vertical
        line at zero and a dashed horizontal line at E_Fermi.
    """
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["cohp"], y=df["energy"], mode="lines", name="-COHP",
        line=dict(color="#d62728"),
    ))
    fig.add_vline(x=0, line_dash="dot", line_color="gray")
    e_fermi = df.attrs.get("e_fermi")
    if e_fermi is not None:
        fig.add_hline(y=e_fermi, line_dash="dash", line_color="gray",
                       annotation_text="E_Fermi", annotation_position="top left")
    fig.update_layout(
        title=df.attrs.get("comment", ""),
        xaxis_title="-COHP / eV",
        yaxis_title="E / eV",
        template=template,
        hovermode="y unified",
    )
    return fig


def plot_pdos(df: pd.DataFrame, template: str = "plotly_white"):
    """Build an interactive Plotly figure of one pDOS profile.

    Replaces the original Fortran tool's xmgrace (``.agr``) output: this
    returns a live ``plotly`` figure instead of a static plot file, with
    hover tooltips and pan/zoom. Call ``.show()`` on the result in a
    notebook, or ``.write_html(...)`` to save it.

    Parameters
    ----------
    df : pandas.DataFrame
        One entry of ``SelectLobster.pdos_profiles`` (columns
        ``energy``, ``dos_alpha`` and, for a spin-polarized run,
        ``dos_beta``; metadata in ``df.attrs``, as set by
        `SelectLobster.compute_pdos`). ``dos_beta`` is already sign-
        flipped (negative) for display, as in the original tool.
    template : str, default "plotly_white"
        Plotly template name.

    Returns
    -------
    plotly.graph_objects.Figure
        Energy runs along the y-axis and the DOS along the x-axis, with
        a dotted vertical line at zero and a dashed horizontal line at
        E_Fermi.
    """
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["dos_alpha"], y=df["energy"], mode="lines", name="alpha",
        line=dict(color="#1f77b4"),
    ))
    if "dos_beta" in df:
        fig.add_trace(go.Scatter(
            x=df["dos_beta"], y=df["energy"], mode="lines", name="beta",
            line=dict(color="#d62728"),
        ))
    fig.add_vline(x=0, line_dash="dot", line_color="gray")
    e_fermi = df.attrs.get("e_fermi")
    if e_fermi is not None:
        fig.add_hline(y=e_fermi, line_dash="dash", line_color="gray",
                       annotation_text="E_Fermi", annotation_position="top left")
    fig.update_layout(
        title=df.attrs.get("comment", ""),
        xaxis_title="DOS",
        yaxis_title="E / eV",
        template=template,
        hovermode="y unified",
    )
    return fig


def plot_all_pdos(
    run: "SelectLobster", pdos_keys: list[int | str] | None = None, template: str = "plotly_white",
):
    """Build one interactive Plotly figure overlaying every pDOS set.

    Replaces looping `plot_pdos` over each set one HTML file at a time:
    one profile per plot carries no extra information once they share
    the same energy axis, so this draws them all on one figure
    instead, each in its own ``PDOS``/``PDOSADD`` ``COLOR`` (or the
    default color cycle if none was given).

    The beta curve (if spin-polarized), already sign-flipped so it
    falls on the opposite side of the alpha curve, is drawn solid in
    the same color -- not dashed, since which side it's on already
    disambiguates it -- and shares its set's single legend entry
    (toggling it hides/shows both curves together) rather than adding
    a separate "<set> beta" entry.

    Parameters
    ----------
    run : SelectLobster
        A completed run (``run.run()`` already called).
    pdos_keys : list of int or "total", optional
        Which entries of ``run.pdos_profiles`` to draw. Default: all of
        them, including ``"total"``.
    template : str, default "plotly_white"

    Returns
    -------
    plotly.graph_objects.Figure
    """
    import plotly.graph_objects as go

    if pdos_keys is None:
        pdos_keys = list(run.pdos_profiles.keys())
    fig = go.Figure()
    for i, k in enumerate(pdos_keys):
        df = run.pdos_profiles[k]
        spec = run.control.pdos_specs[k - 1] if isinstance(k, int) else None
        color = "black" if k == "total" else resolve_pdos_color(spec.color if spec is not None else None, i)
        name = df.attrs.get("legend") or df.attrs.get("comment", str(k))
        fig.add_trace(go.Scatter(x=df["dos_alpha"], y=df["energy"], mode="lines",
                                  name=name, legendgroup=name, line=dict(color=color)))
        if "dos_beta" in df:
            fig.add_trace(go.Scatter(x=df["dos_beta"], y=df["energy"], mode="lines",
                                      name=name, legendgroup=name, showlegend=False,
                                      line=dict(color=color)))
    fig.add_vline(x=0, line_dash="dot", line_color="gray")
    e_fermi = run.cohp_header.e_fermi
    fig.add_hline(y=e_fermi, line_dash="dash", line_color="gray",
                   annotation_text="E_Fermi", annotation_position="top left")
    fig.update_layout(
        title="pDOS",
        xaxis_title="DOS / states eV⁻¹",
        yaxis_title="E / eV",
        template=template,
        hovermode="y unified",
    )
    return fig


def plot_all_cohp(
    run: "SelectLobster", cohp_keys: list[int] | None = None, template: str = "plotly_white",
):
    """Build one interactive Plotly figure overlaying every COHP analysis.

    Same idea as `plot_all_pdos`: one figure for every analysis set
    instead of one HTML file each. COHP is the only property drawn --
    COOP is never overlaid, even if ``run`` was computed with
    ``compute_coop=True``.

    Parameters
    ----------
    run : SelectLobster
        A completed run (``run.run()`` already called).
    cohp_keys : list of int, optional
        Which entries of ``run.cohp_coop_profiles`` to draw. Default: all of them.
    template : str, default "plotly_white"

    Returns
    -------
    plotly.graph_objects.Figure
    """
    import plotly.graph_objects as go

    if cohp_keys is None:
        cohp_keys = list(run.cohp_coop_profiles.keys())
    fig = go.Figure()
    for i, k in enumerate(cohp_keys):
        df = run.cohp_coop_profiles[k]
        spec = run.control.analysis_specs[k - 1] if k <= len(run.control.analysis_specs) else None
        color = resolve_pdos_color(spec.color if spec is not None else None, i)
        name = df.attrs.get("legend") or df.attrs.get("comment", str(k))
        fig.add_trace(go.Scatter(x=df["cohp"], y=df["energy"], mode="lines",
                                  name=f"{name} -COHP", line=dict(color=color)))
    fig.add_vline(x=0, line_dash="dot", line_color="gray")
    e_fermi = next(iter(run.cohp_coop_profiles.values())).attrs.get("e_fermi") if run.cohp_coop_profiles else None
    if e_fermi is not None:
        fig.add_hline(y=e_fermi, line_dash="dash", line_color="gray",
                       annotation_text="E_Fermi", annotation_position="top left")
    fig.update_layout(
        title="COHP",
        xaxis_title="-COHP / eV",
        yaxis_title="E / eV",
        template=template,
        hovermode="y unified",
    )
    return fig


def _align_zero(ax_ref, ax_twin) -> None:
    """Give `ax_twin` horizontal limits whose zero falls where the zero of `ax_ref` falls.

    The twin keeps the data it already shows and only gets a common scale factor, so that
    the zero lines of the two scales coincide. Nothing is done if `ax_ref` does not have
    both signs.
    """
    a, b = ax_ref.get_xlim()
    c, d = ax_twin.get_xlim()
    if not (a < 0.0 < b):
        return
    k = max(c / a if c < 0.0 else 0.0, d / b if d > 0.0 else 0.0)
    if k > 0.0:
        ax_twin.set_xlim(k * a, k * b)


def total_cohp_profile(run: "SelectLobster") -> pd.DataFrame | None:
    """-COHP summed over every pair listed in ``COHPCAR.lobster``, and its running integral.

    The pairs are the ones of the ``cohpGenerator`` lines of the ``lobsterin``, each counted
    once, and the two spin channels are added. The total is therefore the interatomic part of
    the band energy for these pairs only, not for all the pairs of the cell.

    Returns
    -------
    pandas.DataFrame or None
        Columns ``energy``, ``cohp`` (-COHP, positive for a bonding level) and ``icohp``
        (-ICOHP, its integral from the bottom of the window, written by LOBSTER). ``attrs["icohp_fermi"]``
        is the ICOHP at the Fermi level (eV, negative for a bonding total). None if the
        COHP data are not available.
    """
    data = getattr(run, "cohp_data", None)
    if data is None or data.shape[2] < 2:
        return None
    header = run.cohp_header
    cohp = data[:, :, 1:, 0].sum(axis=(1, 2))   # LOBSTER writes COHP: negative for a bonding level
    icohp = data[:, :, 1:, 1].sum(axis=(1, 2))
    df = pd.DataFrame({"energy": header.energies, "cohp": -cohp, "icohp": -icohp})
    df.attrs["icohp_fermi"] = float(np.interp(header.e_fermi, header.energies, icohp))
    return df


def _draw_doe_panel(ax, run: "SelectLobster") -> list:
    """Fill the narrow DOE panel `ax`: total -COHP and -DOE, each with its integral.

    The energy axis is shared with the other panels. Three horizontal scales are used, since
    the DOE holds the on-site terms too and is 30 to 50 times larger than the COHP, and its
    integral, which starts at the bottom of the window, is much larger than the curve inside
    the window: the bottom scale belongs to the total -COHP of the listed pairs and its integral
    (black, the integral dashed), the first scale above to -DOE and the second one to -integral
    of DOE (blue, as in Kuepers et al.). Their zeros coincide. The legend gives ICOHP and the
    band energy, the integrals at the Fermi level.

    Returns
    -------
    list of Axes
        The two twin axes that carry the scales of the DOE, whose limits are to be aligned with `ax`.
    """
    doe = run.doe_data
    energy = doe["energy"].to_numpy()
    blue = "tab:blue"
    lines = []
    total = total_cohp_profile(run)
    if total is not None:
        lines.append(ax.plot(total["cohp"].to_numpy(), total["energy"].to_numpy(), color="black", lw=1.0,
                             label="-COHP")[0])
        lines.append(ax.plot(total["icohp"].to_numpy(), total["energy"].to_numpy(), color="black", lw=1.0,
                             linestyle="--", label=f"-ICOHP\nICOHP = {total.attrs['icohp_fermi']:.1f} eV")[0])
        ax.set_xlabel("-COHP, -ICOHP / eV")
    ax.axvline(0, color="0.3", lw=0.6)
    top = ax.twiny()
    lines.append(top.plot(-doe["doe"].to_numpy(), energy, color=blue, lw=1.0, label="-DOE")[0])
    top.set_xlabel("-DOE / eV.eV$^{-1}$", color=blue)
    top.tick_params(axis="x", colors=blue)
    top.spines["top"].set_color(blue)
    top2 = ax.twiny()
    top2.spines["top"].set_position(("outward", 42))
    for side in ("left", "right", "bottom"):
        top2.spines[side].set_visible(False)
    lines.append(top2.plot(-doe["idoe"].to_numpy(), energy, color=blue, lw=1.2, linestyle="--",
                           label=f"-$\\int$DOE dE\n$E_{{band}}$ = {doe.attrs['band_energy']:.1f} eV")[0])
    top2.set_xlabel("-$\\int$DOE dE / eV", color=blue)
    top2.tick_params(axis="x", colors=blue)
    top2.spines["top"].set_color(blue)
    top2.legend(lines, [h.get_label() for h in lines], fontsize=6.5, loc="center left",
                bbox_to_anchor=(0.0, 0.3), frameon=True, framealpha=0.85, edgecolor="none")
    return [top, top2]


def plot_pdos_cohp_html(
    run: "SelectLobster",
    pdos_keys: list[int | str] | None = None,
    cohp_keys: list[int] | None = None,
    template: str = "plotly_white",
):
    """One interactive Plotly figure: COHP panel (left) and pDOS panel (right).

    Replaces making one HTML file for all the pDOS sets and a separate
    one for all the COHP analyses: this puts both side by side, sharing
    one energy axis, mirroring `plot_pdos_cohp_figure`'s static layout.
    The two panels' y-axes are linked, so zooming or panning the energy
    axis on either one moves both; each panel keeps its own x-axis, so
    zooming the DOS/COHP axis only affects that panel. COHP is the only
    property drawn in the left panel -- COOP is never overlaid, even if
    ``run`` was computed with ``compute_coop=True``. Each panel has its
    own legend, placed just to its own right (the COHP legend sits in
    the gap between the two panels, not lumped together with the pDOS
    legend on the far right).

    Parameters
    ----------
    run : SelectLobster
        A completed run (``run.run()`` already called).
    pdos_keys : list of int or "total", optional
        Default: every entry of ``run.pdos_profiles``, ``"total"`` included.
    cohp_keys : list of int, optional
        Default: every entry of ``run.cohp_coop_profiles``.
    template : str, default "plotly_white"

    Returns
    -------
    plotly.graph_objects.Figure
    """
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go

    if pdos_keys is None:
        pdos_keys = list(run.pdos_profiles.keys())
    if cohp_keys is None:
        cohp_keys = list(run.cohp_coop_profiles.keys())

    fig = make_subplots(
        rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.03,
        column_widths=[0.55, 0.45], subplot_titles=("COHP", "pDOS"),
    )

    for i, k in enumerate(cohp_keys):
        df = run.cohp_coop_profiles[k]
        spec = run.control.analysis_specs[k - 1] if k <= len(run.control.analysis_specs) else None
        color = resolve_pdos_color(spec.color if spec is not None else None, i)
        name = df.attrs.get("legend") or df.attrs.get("comment", str(k))
        # legend="legend": this panel's own legend (set up below), kept
        # separate from the pDOS panel's "legend2" instead of one shared
        # legend lumping both panels together on the far right.
        fig.add_trace(go.Scatter(x=df["cohp"], y=df["energy"], mode="lines",
                                  name=f"{name} -COHP", line=dict(color=color),
                                  legend="legend"), row=1, col=1)

    for i, k in enumerate(pdos_keys):
        df = run.pdos_profiles[k]
        spec = run.control.pdos_specs[k - 1] if isinstance(k, int) else None
        color = "black" if k == "total" else resolve_pdos_color(spec.color if spec is not None else None, i)
        name = df.attrs.get("legend") or df.attrs.get("comment", str(k))
        fig.add_trace(go.Scatter(x=df["dos_alpha"], y=df["energy"], mode="lines",
                                  name=name, legendgroup=name, legend="legend2",
                                  line=dict(color=color)), row=1, col=2)
        if "dos_beta" in df:
            # Solid, same color, same legend entry: the side it falls on
            # (already sign-flipped) is enough to tell it from alpha, so
            # a dashed style and a second "<set> beta" entry are redundant.
            fig.add_trace(go.Scatter(x=df["dos_beta"], y=df["energy"], mode="lines",
                                      name=name, legendgroup=name, legend="legend2",
                                      showlegend=False, line=dict(color=color)), row=1, col=2)

    e_fermi = run.cohp_header.e_fermi
    for col in (1, 2):
        fig.add_hline(y=e_fermi, line_dash="dash", line_color="gray", row=1, col=col)
        fig.add_vline(x=0, line_dash="dot", line_color="gray", row=1, col=col)
    fig.update_xaxes(title_text="-COHP / eV", row=1, col=1)
    fig.update_xaxes(title_text="DOS / states eV⁻¹", row=1, col=2)
    fig.update_yaxes(title_text="E / eV", row=1, col=1)
    # Belt-and-braces: shared_yaxes=True above already links the two y-axes,
    # but explicitly matching them guarantees zoom/pan on one moves the other.
    fig.update_yaxes(matches="y", row=1, col=2)
    # Two separate legends, one right next to each panel it belongs to,
    # rather than one shared legend on the far right for both: "legend"
    # (COHP) sits in the gap between the panels, "legend2" (pDOS) sits at
    # the figure's right edge, where the combined legend used to be.
    fig.update_layout(
        template=template, hovermode="y unified",
        legend=dict(x=0.565, y=1.0, xanchor="left", yanchor="top"),
        legend2=dict(x=1.0, y=1.0, xanchor="left", yanchor="top"),
    )
    return fig


#: Fraction of the fill opacity that is kept above the Fermi level (empty states) in the figures.
ABOVE_FERMI_ALPHA = 0.35


def _fill_fermi_aware(ax, energy, values, color, alpha: float, e_fermi: float,
                      factor: float = ABOVE_FERMI_ALPHA) -> None:
    """Fill between the axis and a curve, fainter above the Fermi level.

    The part of the curve above `e_fermi` is filled with the opacity `alpha` times
    `factor`, so that the empty states recede with respect to the occupied ones.
    The fill above is drawn first: the legend tagging of the window hides the
    curve with the fill that comes just before it.
    """
    y = np.asarray(energy, dtype=float)
    x = np.asarray(values, dtype=float)
    ax.fill_betweenx(y, 0, x, where=y > e_fermi, interpolate=True, color=color, alpha=alpha * factor, linewidth=0)
    ax.fill_betweenx(y, 0, x, where=y <= e_fermi, interpolate=True, color=color, alpha=alpha, linewidth=0)


def _fit_x_to_window(ax, y_lo: float, y_hi: float, margin: float = 0.05) -> None:
    """Set the horizontal limits of `ax` from the curves inside the energy window.

    matplotlib scales the horizontal axis on all the points of a curve, also the
    ones below `y_lo`, where a narrow peak may be much larger than anything in
    the window. Lines of fewer than 10 points (the Fermi and zero lines) are
    ignored; 0 is always kept in the range.
    """
    xs = []
    for line in ax.get_lines():
        x, y = np.asarray(line.get_xdata(), dtype=float), np.asarray(line.get_ydata(), dtype=float)
        if len(x) < 10:
            continue
        keep = (y >= y_lo) & (y <= y_hi)
        if keep.any():
            xs.append(x[keep])
    if not xs:
        return
    x = np.concatenate(xs)
    lo, hi = min(float(x.min()), 0.0), max(float(x.max()), 0.0)
    pad = margin * (hi - lo) or 1.0
    ax.set_xlim(lo - pad if lo < 0 else 0.0, hi + pad if hi > 0 else 0.0)


def plot_pdos_cohp_figure(
    run: "SelectLobster",
    pdos_keys: list[int | str],
    cohp_keys: list[int] | None = None,
    e_min: float | None = None,
    e_max: float | None = None,
    show_fermi: bool = True,
    figsize: tuple[float, float] | None = None,
    width_ratios: tuple[float, float] = (1.3, 1.0),
    show_cobi: bool = True,
    show_doe: bool = True,
):
    """Static matplotlib figure: one combined pDOS panel, optionally next to a COHP panel.

    Built for a publication-style figure (one overlaid pDOS plot rather
    than one plot per projection, filled areas, optionally a COHP panel
    alongside), in the spirit of published pCOHP/pDOS figures such as
    those for Ru nanoparticles. Each projection is drawn as a thin line
    plus a filled area, in the color given by its directive's ``COLOR``
    keyword (or the default matplotlib color cycle if none was given,
    via `resolve_pdos_color`) and at the opacity given by its own
    ``ALPHA`` keyword (0-100, e.g. ``alpha 20`` for 20%; 50% if
    absent); its legend label is the directive's own ``LEGEND`` text if
    given, else the directive line itself.

    The total DOS is drawn as a black line, with a gray fill at 0.3
    opacity -- but, since it would otherwise be mostly hidden under (or
    redundant with) the colored projections, the gray fill is clipped
    to only the part of the total curve that sits *above* the envelope
    (the pointwise maximum) of the selected projections: the part of
    the total DOS that isn't accounted for by any of them. Where a
    projection's own fill already covers the total curve, no gray is
    drawn underneath it.

    Parameters
    ----------
    run : SelectLobster
        A completed run (``run.run()`` already called).
    pdos_keys : list of int or "total"
        Which entries of ``run.pdos_profiles`` to overlay as colored
        projections. The ``"total"`` entry is always drawn separately
        (as the black/gray envelope curve) and should not be repeated
        here.
    cohp_keys : list of int, optional
        If given, entries of ``run.cohp_coop_profiles`` to draw as a
        second panel (``-COHP``, filled) to the left of the pDOS panel,
        sharing its energy axis.
    e_min, e_max : float, optional
        Energy-axis limits (eV). Default to the control file's own
        ``EMIN``/``EMAX`` directives (``run.control.plot_emin/plot_emax``)
        if given, else the full read window.
    show_fermi : bool, default True
        Draw a horizontal line at ``E_Fermi`` on every panel (2 pt wide).
    figsize : tuple of float, optional
        Passed to ``matplotlib.pyplot.subplots``. Default (9.0, 7.0), or
        (12.0, 7.0) when the COBI panel is drawn.
    width_ratios : tuple of float, default (1.3, 1.0)
        Relative width of the COHP panel vs. the pDOS panel (COHP
        wider, as in the reference figures); only used if `cohp_keys`
        is given. The COBI panel has the width of the COHP one.
    show_cobi : bool, default True
        Draw the COBI of the same sets in a panel to the right of the COHP
        one, with the same colors, when `cohp_keys` is given and the run
        has a ``COBICAR.lobster`` (``run.cobi_data``).
    show_doe : bool, default True
        Add a narrow fourth panel to the right of the pDOS one, when `cohp_keys` is given and the
        run has a ``DensityOfEnergy.lobster`` (``run.doe_data``). It shows the total -COHP of the
        pairs listed in ``COHPCAR.lobster`` and ``-DOE`` (Kuepers et al., Angew. Chem. Int. Ed.
        2017, 56, 10204), each with its integral, on two scales whose zeros coincide. The legend
        gives -ICOHP and the band energy at the Fermi level. The twin axes of the second scale
        are ``fig.axes[-2:]`` and the panel is ``fig.axes[-3]``; the returned tuple is unchanged.

    Returns
    -------
    fig : matplotlib.figure.Figure
    axes : matplotlib.axes.Axes, or tuple of two or three
        ``ax_pdos`` alone, ``(ax_cohp, ax_pdos)`` if `cohp_keys` was given,
        or ``(ax_cohp, ax_cobi, ax_pdos)`` when the COBI panel is drawn.

    Notes
    -----
    Curves are spin-summed (alpha + beta) for a single, always-positive
    DOS per the reference figures, rather than the up/down split used
    by `plot_pdos`'s interactive view. The underlying ``dos_beta``
    column is already sign-flipped for that other display, so it is
    un-flipped back here before summing.
    """
    import matplotlib.pyplot as plt

    def combined_dos(df: pd.DataFrame) -> np.ndarray:
        alpha = df["dos_alpha"].to_numpy()
        return alpha - df["dos_beta"].to_numpy() if "dos_beta" in df else alpha

    def label_of(df: pd.DataFrame, k) -> str:
        return df.attrs.get("legend") or df.attrs.get("comment") or str(k)

    e_fermi = run.cohp_header.e_fermi
    total_df = run.pdos_profiles["total"]
    energy = total_df["energy"].to_numpy()
    total_curve = combined_dos(total_df)

    curves = {k: combined_dos(run.pdos_profiles[k]) for k in pdos_keys}
    envelope = np.maximum.reduce([np.abs(c) for c in curves.values()]) if curves else np.zeros_like(total_curve)

    with_cobi = bool(cohp_keys) and show_cobi and run.cobi_data is not None
    with_doe = bool(cohp_keys) and show_doe and getattr(run, "doe_data", None) is not None
    ax_cobi = ax_doe = None
    if cohp_keys:
        ratios = [width_ratios[0]] + ([width_ratios[0]] if with_cobi else []) + [width_ratios[1]]
        if with_doe:
            ratios.append(0.7 * width_ratios[1])
        default_width = 9.0 + (3.0 if with_cobi else 0.0) + (2.2 if with_doe else 0.0)
        fig, axs = plt.subplots(
            1, len(ratios), sharey=True, figsize=figsize or (default_width, 7.0), layout="constrained",
            gridspec_kw={"width_ratios": tuple(ratios), "wspace": 0.04},
        )
        axs = list(axs)
        ax_cohp = axs.pop(0)
        if with_cobi:
            ax_cobi = axs.pop(0)
        ax_pdos = axs.pop(0)
        if with_doe:
            ax_doe = axs.pop(0)
    else:
        fig, ax_pdos = plt.subplots(1, 1, figsize=figsize or (9.0, 7.0), layout="constrained")
        ax_cohp = None
    panels = [a for a in (ax_cohp, ax_cobi, ax_pdos, ax_doe) if a is not None]

    if ax_cohp is not None:
        for i, k in enumerate(cohp_keys):
            cdf = run.cohp_coop_profiles[k]
            spec = run.control.analysis_specs[k - 1] if k <= len(run.control.analysis_specs) else None
            color = resolve_pdos_color(spec.color if spec is not None else None, i)
            fill_alpha = spec.alpha if spec is not None else 0.5
            _fill_fermi_aware(ax_cohp, cdf["energy"], cdf["cohp"], color, fill_alpha, e_fermi)
            ax_cohp.plot(cdf["cohp"], cdf["energy"], color=color, lw=0.8, label=label_of(cdf, k))
        ax_cohp.axvline(0, color="0.3", lw=0.6)
        ax_cohp.set_xlabel("-COHP / eV")
        ax_cohp.set_ylabel("E / eV")
        ax_cohp.legend(fontsize=8, frameon=False)

    if ax_cobi is not None:
        # Same sets, colors and opacities as the COHP panel; the legend is
        # not repeated. COBI is positive for a bonding level.
        for i, k in enumerate(cohp_keys):
            cdf = run.cohp_coop_profiles[k]
            spec = run.control.analysis_specs[k - 1] if k <= len(run.control.analysis_specs) else None
            color = resolve_pdos_color(spec.color if spec is not None else None, i)
            fill_alpha = spec.alpha if spec is not None else 0.5
            _fill_fermi_aware(ax_cobi, cdf["energy"], cdf["cobi"], color, fill_alpha, e_fermi)
            ax_cobi.plot(cdf["cobi"], cdf["energy"], color=color, lw=0.8)
        ax_cobi.axvline(0, color="0.3", lw=0.6)
        ax_cobi.set_xlabel("COBI / eV$^{-1}$")

    doe_tops = _draw_doe_panel(ax_doe, run) if ax_doe is not None else []

    ax_pdos.fill_betweenx(
        energy, envelope, total_curve, where=(total_curve >= envelope),
        interpolate=True, color="0.5", alpha=0.3, linewidth=0,
    )
    ax_pdos.plot(total_curve, energy, color="black", lw=1.0, label="Total DOS")
    spin_key = "alpha" if run.cohp_header.n_spin == 1 else "sum"
    for i, k in enumerate(pdos_keys):
        spec = run.control.pdos_specs[k - 1] if isinstance(k, int) else None
        color = resolve_pdos_color(spec.color if spec is not None else None, i)
        fill_alpha = spec.alpha if spec is not None else 0.5
        df = run.pdos_profiles[k]
        curve = curves[k]
        _fill_fermi_aware(ax_pdos, energy, curve, color, fill_alpha, e_fermi)
        ax_pdos.plot(curve, energy, color=color, lw=0.6, label=label_of(df, k))
        if spec is not None and (spec.plot_band_center or spec.plot_band_width):
            # PLOTC/PLOTW on this set's PDOS directive: draw its (Fermi-window)
            # band center as a dashed line and/or its bandwidth as a shaded band
            # (+/- one standard deviation -- the square root of the variance
            # BandW_F0 is reported as), spanning both panels, in the set's color.
            bm = df.attrs["band_metrics"][spin_key]
            band_c = bm["band_center_fermi_window"]
            band_w = bm["bandwidth_fermi_window"] ** 0.5
            cond_c = bm["band_center_conduction"]
            cond_w = bm["bandwidth_conduction"] ** 0.5
            has_cond = cond_c == cond_c  # False for NaN: no state above the Fermi level in the window
            name = df.attrs.get("legend") or f"pdos #{k}"  # only the pDOS panel gets the legend entries
            for ax in panels:
                if spec.plot_band_width:
                    ax.axhspan(band_c - band_w, band_c + band_w, color=color, alpha=0.12, lw=0,
                               label=f"{name}, bandwidth (+/- 1 sigma)" if ax is ax_pdos else None)
                    if has_cond:
                        ax.axhspan(cond_c - cond_w, cond_c + cond_w, color=color, alpha=0.07, lw=0,
                                   label=f"{name}, conduction bandwidth (+/- 1 sigma)" if ax is ax_pdos else None)
                if spec.plot_band_center:
                    ax.axhline(band_c, color=color, lw=0.8, linestyle="--",
                               label=f"{name}, band center" if ax is ax_pdos else None)
                    if has_cond:
                        ax.axhline(cond_c, color=color, lw=0.8, linestyle=":",
                                   label=f"{name}, conduction band center" if ax is ax_pdos else None)
    ax_pdos.axvline(0, color="0.3", lw=0.6)
    ax_pdos.set_xlabel("DOS / states eV$^{-1}$")
    if ax_cohp is None:
        ax_pdos.set_ylabel("E / eV")

    if show_fermi:
        for ax in panels:
            ax.axhline(e_fermi, color="firebrick", lw=2.0,
                       label="Fermi level" if ax is ax_pdos else None)
    ax_pdos.legend(fontsize=8, frameon=False, loc="lower right")

    lo = e_min if e_min is not None else (run.control.plot_emin if run.control.plot_emin is not None else float(energy.min()))
    hi = e_max if e_max is not None else (run.control.plot_emax if run.control.plot_emax is not None else float(energy.max()))
    ax_pdos.set_ylim(lo, hi)
    if e_min is not None or e_max is not None or run.control.plot_emin is not None or run.control.plot_emax is not None:
        for ax in panels + doe_tops:
            _fit_x_to_window(ax, lo, hi)
    for ax in doe_tops:
        _align_zero(ax_doe, ax)
    if ax_cobi is not None:
        return fig, (ax_cohp, ax_cobi, ax_pdos)
    return fig, ((ax_cohp, ax_pdos) if ax_cohp is not None else ax_pdos)


def build_cohp_coop_csv(run: "SelectLobster") -> pd.DataFrame:
    """Wide-format table with every COHP analysis set as columns.

    One shared ``energy`` column (all sets are read against the same
    COHPCAR energy grid), then ``cohp_<k>`` for every analysis set `k`
    -- one file for everything, instead of one CSV per set. A
    ``coop_<k>`` column is added too, but only if ``run.compute_coop``
    was set (``--coop``); COOP is still never plotted.
    """
    out = {"energy": run.cohp_header.energies}
    for k, df in run.cohp_coop_profiles.items():
        out[f"cohp_{k}"] = df["cohp"].to_numpy()
        if "cobi" in df.columns:
            out[f"cobi_{k}"] = df["cobi"].to_numpy()
        if "coop" in df.columns:
            out[f"coop_{k}"] = df["coop"].to_numpy()
    doe = getattr(run, "doe_data", None)
    if doe is not None:
        out["doe"] = doe["doe"].to_numpy()
        out["idoe"] = doe["idoe"].to_numpy()
        total = total_cohp_profile(run)
        if total is not None:
            out["cohp_total"] = total["cohp"].to_numpy()
            out["icohp_total"] = total["icohp"].to_numpy()
    return pd.DataFrame(out)


def build_pdos_csv(run: "SelectLobster") -> pd.DataFrame:
    """Wide-format table with every pDOS set (including ``"total"``) as columns.

    One shared ``energy`` column, then ``dos_alpha_<k>`` (plus
    ``dos_beta_<k>`` if spin-polarized) for every pDOS set `k` --
    ``"total"`` included as ``dos_alpha_total``/``dos_beta_total`` --
    instead of one CSV per set.
    """
    out = {"energy": run.cohp_header.energies}
    for k, df in run.pdos_profiles.items():
        out[f"dos_alpha_{k}"] = df["dos_alpha"].to_numpy()
        if "dos_beta" in df.columns:
            out[f"dos_beta_{k}"] = df["dos_beta"].to_numpy()
    return pd.DataFrame(out)


def write_pdos_cohp_plot_script(
    run: "SelectLobster",
    script_path: str | Path,
    data_dir: str | Path,
    pdos_keys: list[int] | None = None,
    cohp_keys: list[int] | None = None,
    e_min: float | None = None,
    e_max: float | None = None,
) -> None:
    """Write a standalone, commented matplotlib script reproducing `plot_pdos_cohp_figure`.

    Per the user's own preference for matplotlib figures (the Python
    code that builds them, not just the rendered file), this writes
    out the actual plotting code -- plain pandas/matplotlib, with no
    dependency on this module -- so it can be opened, read and edited
    by hand. It reads its data from ``cohp_coop.csv``/``pdos.csv`` in
    `data_dir` (the same wide, one-file-per-category tables
    `build_cohp_coop_csv`/`build_pdos_csv` build -- written here if
    missing), rather than from `run` directly, so editing and rerunning
    the script needs nothing but those two CSVs and matplotlib.

    Parameters
    ----------
    run : SelectLobster
        A completed run (``run.run()`` already called).
    script_path : str or Path
        Where to write the ``.py`` script.
    data_dir : str or Path
        Directory holding (or to receive) ``cohp_coop.csv``/``pdos.csv``.
    pdos_keys : list of int, optional
        Default: every plain ``PDOS``/``PDOSADD`` set (not ``"total"``,
        which the script always draws separately).
    cohp_keys : list of int, optional
        Default: every COHP/COOP analysis set.
    e_min, e_max : float, optional
        Same defaulting as `plot_pdos_cohp_figure` (the control file's
        own ``EMIN``/``EMAX``, else the full read window).
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    if pdos_keys is None:
        pdos_keys = [k for k in run.pdos_profiles if k != "total"]
    if cohp_keys is None:
        cohp_keys = list(run.cohp_coop_profiles)

    # Make sure the two CSVs the script will read actually exist.
    build_pdos_csv(run).to_csv(data_dir / "pdos.csv", index=False)
    build_cohp_coop_csv(run).to_csv(data_dir / "cohp_coop.csv", index=False)

    def entry(k: int, df: pd.DataFrame, specs: list, color_index: int) -> dict:
        spec = specs[k - 1] if k <= len(specs) else None
        color = resolve_pdos_color(spec.color if spec is not None else None, color_index)
        try:  # always a hex code in the script, so that a color picker can read it
            from matplotlib.colors import to_hex

            color = to_hex(color)
        except (ImportError, ValueError):
            pass
        alpha = spec.alpha if spec is not None else 0.5
        label = df.attrs.get("legend") or df.attrs.get("comment") or str(k)
        band_label = df.attrs.get("legend") or f"pdos #{k}"
        band_center = band_width = cond_center = cond_width = None
        wants_band_center = spec is not None and getattr(spec, "plot_band_center", False)
        wants_band_width = spec is not None and getattr(spec, "plot_band_width", False)
        if wants_band_center or wants_band_width:
            # Both need the same band-center value: the width is a +/- span
            # drawn *around* it, even if the center line itself isn't shown.
            bm = df.attrs["band_metrics"]["alpha" if run.cohp_header.n_spin == 1 else "sum"]
            # float(...): bm's values are numpy scalars, whose repr() (recent
            # numpy) is "np.float64(...)", not a plain literal -- that would
            # break the generated script, which doesn't import numpy.
            center_value = float(bm["band_center_fermi_window"])
            band_center = center_value if wants_band_center else None
            band_width = (
                (center_value, float(bm["bandwidth_fermi_window"] ** 0.5))
                if wants_band_width else None
            )
            cond_value = float(bm["band_center_conduction"])
            if cond_value == cond_value:  # NaN: no state above the Fermi level in the window
                cond_center = cond_value if wants_band_center else None
                cond_width = (
                    (cond_value, float(bm["bandwidth_conduction"] ** 0.5)) if wants_band_width else None
                )
        return {
            "key": k, "color": color, "alpha": alpha, "label": label, "band_label": band_label,
            "band_center": band_center, "band_width": band_width,
            "cond_center": cond_center, "cond_width": cond_width,
        }

    pdos_entries = [
        entry(k, run.pdos_profiles[k], run.control.pdos_specs, i)
        for i, k in enumerate(pdos_keys)
    ]
    cohp_entries = [
        entry(k, run.cohp_coop_profiles[k], run.control.analysis_specs, i)
        for i, k in enumerate(cohp_keys)
    ]

    e_fermi = run.cohp_header.e_fermi
    lo = e_min if e_min is not None else (run.control.plot_emin if run.control.plot_emin is not None else None)
    hi = e_max if e_max is not None else (run.control.plot_emax if run.control.plot_emax is not None else None)
    lo_repr = "None" if lo is None else f"{lo!r}"
    hi_repr = "None" if hi is None else f"{hi!r}"

    pdos_list_repr = ",\n".join(
        f'    {{"col": "dos_alpha_{e["key"]}", "label": {e["label"]!r}, "color": {e["color"]!r}, '
        f'"alpha": {e["alpha"]!r}, "band_label": {e["band_label"]!r}, '
        f'"band_center": {e["band_center"]!r}, "band_width": {e["band_width"]!r}, '
        f'"cond_center": {e["cond_center"]!r}, "cond_width": {e["cond_width"]!r}}}'
        for e in pdos_entries
    )
    with_cobi = bool(cohp_entries) and run.cobi_data is not None
    doe = getattr(run, "doe_data", None)
    with_doe = doe is not None and bool(cohp_entries)
    e_band = float(doe.attrs["band_energy"]) if with_doe else 0.0
    total_cohp = total_cohp_profile(run) if with_doe else None
    with_doe = with_doe and total_cohp is not None
    icohp_fermi = float(total_cohp.attrs["icohp_fermi"]) if with_doe else 0.0
    cohp_list_repr = ",\n".join(
        f'    {{"col": "cohp_{e["key"]}", '
        + (f'"cobi_col": "cobi_{e["key"]}", ' if with_cobi else "")
        + f'"label": {e["label"]!r}, "color": {e["color"]!r}, '
        f'"alpha": {e["alpha"]!r}}}'
        for e in cohp_entries
    )
    # Built outside the f-string below: Python < 3.12 rejects a backslash
    # (the "\n") inside an f-string expression part.
    coop_note_line = (
        '# (This run also has a matching "coop_<k>" column in that CSV, not plotted.)\n'
        if run.compute_coop else ""
    )

    script = f'''"""Publication-style pDOS/COHP figure, generated by select_lobster.py.

This is a standalone script: it only needs pandas and matplotlib, and
reads its data from the two wide CSVs written next to it ("pdos.csv",
"cohp_coop.csv" -- one column per pDOS/COHP set, not one file per set).
Edit it freely -- colors, line widths, labels, energy range, figure
size -- and rerun it with ``python {Path(script_path).name}``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Directory holding the CSV files this script reads.
DATA_DIR = Path(__file__).parent

# One entry per pDOS set to overlay (not the total DOS, drawn separately below).
# "col" is its column in pdos.csv ("dos_alpha_<k>"; the matching "dos_beta_<k>"
# column, if present, is picked up automatically). "color", "alpha" (fill
# opacity, 0-1) and "label" come from the COLOR/ALPHA/LEGEND keywords in the
# selectLOBSTER.in control file, or from sensible defaults if those keywords
# were not used. "band_label" names the set in the legend entries of its dashed
# band-center line and shaded bandwidth (its LEGEND, else "pdos #<k>"). "band_center" (an energy, eV) and "band_width" (a (center,
# half_width) pair) are set only for a set whose PDOS directive used
# PLOTC/PLOTW; None otherwise. "cond_center" and "cond_width" are the same for
# the conduction band (the empty states of the energy window, above the Fermi level).
PDOS_SETS = [
{pdos_list_repr}
]

# One entry per COHP analysis set, for the left-hand panels. "col" is its
# "cohp_<k>" column in cohp_coop.csv -- the only property ever plotted here.
{coop_note_line}COHP_SETS = [
{cohp_list_repr}
]

# True when the COBI of the same sets is drawn in a panel to the right of the
# COHP one ("cobi_col" is the "cobi_<k>" column of cohp_coop.csv).
COBI_SHOWN = {with_cobi!r}

# True when a narrow fourth panel, right of the pDOS one, shows the total -COHP of the listed pairs and
# -DOE (Kuepers et al., Angew. Chem. Int. Ed. 2017, 56, 10204), each with its integral. The columns
# "cohp_total", "icohp_total", "doe" and "idoe" of cohp_coop.csv hold them (the first two are the
# curve and the integral of the -COHP of every pair of COHPCAR.lobster, the spins added). E_BAND (eV)
# is the integral of the DOE up to the Fermi level, and ICOHP_FERMI (eV) the one of the total COHP.
DOE_SHOWN = {with_doe!r}
E_BAND = {e_band!r}
ICOHP_FERMI = {icohp_fermi!r}

# Fermi energy (eV), drawn as a horizontal reference line of width FERMI_LW (pt).
E_FERMI = {e_fermi!r}
FERMI_LW = 2.0

# The fills are fainter above the Fermi level (empty states): fraction of the fill opacity kept there.
# Use 1.0 for the same opacity everywhere.
ABOVE_EF_ALPHA = {ABOVE_FERMI_ALPHA!r}

# Energy-axis limits (eV); None means "use the full range in the data".
E_MIN = {lo_repr}
E_MAX = {hi_repr}


def combined_dos(df: pd.DataFrame, col_alpha: str) -> "pd.Series":
    """Sum the alpha and beta spin channels into one always-positive DOS curve.

    The beta column (if present) is stored already sign-flipped
    (negative) for the other, spin-split interactive plot, so it is
    flipped back here before adding it to the alpha column.
    """
    col_beta = col_alpha.replace("dos_alpha", "dos_beta")
    if col_beta in df.columns:
        return df[col_alpha] - df[col_beta]
    return df[col_alpha]


def fill_fermi(ax, y, x, color, alpha: float) -> None:
    """Fill between the axis and a curve, fainter above the Fermi level."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    ax.fill_betweenx(y, 0, x, where=y > E_FERMI, interpolate=True, color=color, alpha=alpha * ABOVE_EF_ALPHA, linewidth=0)
    ax.fill_betweenx(y, 0, x, where=y <= E_FERMI, interpolate=True, color=color, alpha=alpha, linewidth=0)


def fit_x_to_window(ax, y_lo: float, y_hi: float, margin: float = 0.05) -> None:
    """Set the horizontal limits of `ax` from the curves inside the energy window.

    Without this, matplotlib scales the horizontal axis on all the points of a
    curve, also the ones below `y_lo`, where a narrow peak can dwarf the rest.
    """
    xs = []
    for line in ax.get_lines():
        x, y = np.asarray(line.get_xdata(), dtype=float), np.asarray(line.get_ydata(), dtype=float)
        if len(x) < 10:  # Fermi and zero lines
            continue
        keep = (y >= y_lo) & (y <= y_hi)
        if keep.any():
            xs.append(x[keep])
    if not xs:
        return
    x = np.concatenate(xs)
    lo, hi = min(float(x.min()), 0.0), max(float(x.max()), 0.0)
    pad = margin * (hi - lo) or 1.0
    ax.set_xlim(lo - pad if lo < 0 else 0.0, hi + pad if hi > 0 else 0.0)


def align_zero(ax_ref, ax_twin) -> None:
    """Give `ax_twin` limits whose zero falls where the zero of `ax_ref` falls."""
    a, b = ax_ref.get_xlim()
    c, d = ax_twin.get_xlim()
    if not (a < 0.0 < b):
        return
    k = max(c / a if c < 0.0 else 0.0, d / b if d > 0.0 else 0.0)
    if k > 0.0:
        ax_twin.set_xlim(k * a, k * b)


# --- Load the data -----------------------------------------------------------

pdos_df = pd.read_csv(DATA_DIR / "pdos.csv")
energy = pdos_df["energy"]
total_curve = combined_dos(pdos_df, "dos_alpha_total")

pdos_curves = [combined_dos(pdos_df, pdos_set["col"]) for pdos_set in PDOS_SETS]

# The total DOS is only shaded gray above this envelope (see below).
if pdos_curves:
    envelope = pd.concat(pdos_curves, axis=1).abs().max(axis=1)
else:
    envelope = pd.Series(0.0, index=total_curve.index)

cohp_df = pd.read_csv(DATA_DIR / "cohp_coop.csv")

# --- Build the figure ----------------------------------------------------------

ax_cobi = ax_doe = None
if COHP_SETS:
    # Panels sharing the energy axis: COHP, then COBI (same width and colors) if shown, pDOS, and a narrow
    # fourth panel for the total COHP and the density of energy if shown. The COHP panels are drawn wider
    # than the pDOS one, with a thin gap between them, matching the published figures this layout is
    # modeled on. layout="constrained" (rather than fig.tight_layout()) is what makes that small, explicit
    # gap actually stick instead of being silently re-adjusted.
    ratios = [1.3] + ([1.3] if COBI_SHOWN else []) + [1.0] + ([0.7] if DOE_SHOWN else [])
    fig, axs = plt.subplots(
        1, len(ratios), sharey=True, figsize=(9.0 + 3.0 * COBI_SHOWN + 2.2 * DOE_SHOWN, 7.0),
        layout="constrained", gridspec_kw={{"width_ratios": tuple(ratios), "wspace": 0.04}},
    )
    axs = list(axs)
    ax_cohp = axs.pop(0)
    if COBI_SHOWN:
        ax_cobi = axs.pop(0)
    ax_pdos = axs.pop(0)
    if DOE_SHOWN:
        ax_doe = axs.pop(0)
else:
    fig, ax_pdos = plt.subplots(1, 1, figsize=(9.0, 7.0), layout="constrained")
    ax_cohp = None
panels = [a for a in (ax_cohp, ax_cobi, ax_pdos, ax_doe) if a is not None]

# -- COHP panel (left) --
if ax_cohp is not None:
    for cohp_set in COHP_SETS:
        cohp_curve = cohp_df[cohp_set["col"]]
        fill_fermi(ax_cohp, cohp_df["energy"], cohp_curve, cohp_set["color"], cohp_set["alpha"])
        ax_cohp.plot(cohp_curve, cohp_df["energy"], color=cohp_set["color"], lw=0.8, label=cohp_set["label"])
    ax_cohp.axvline(0, color="0.3", lw=0.6)
    ax_cohp.set_xlabel("-COHP / eV")
    ax_cohp.set_ylabel("E / eV")
    ax_cohp.legend(fontsize=8, frameon=False)
    ax_cohp.axhline(E_FERMI, color="firebrick", lw=FERMI_LW)

# -- COBI panel (middle) --
if ax_cobi is not None:
    for cohp_set in COHP_SETS:
        cobi_curve = cohp_df[cohp_set["cobi_col"]]
        fill_fermi(ax_cobi, cohp_df["energy"], cobi_curve, cohp_set["color"], cohp_set["alpha"])
        ax_cobi.plot(cobi_curve, cohp_df["energy"], color=cohp_set["color"], lw=0.8)
    ax_cobi.axvline(0, color="0.3", lw=0.6)
    ax_cobi.set_xlabel("COBI / eV$^{{-1}}$")
    ax_cobi.axhline(E_FERMI, color="firebrick", lw=FERMI_LW)

# -- Fourth panel: total -COHP and -DOE, each with its integral --
# Three horizontal scales, with their zeros aligned: the total -COHP of the listed pairs and its integral
# (black, bottom), -DOE (blue, first scale above) and -integral of DOE (blue dashed, second scale above).
# The DOE holds the on-site terms too, so it is 30 to 50 times larger than the COHP.
doe_tops = []
if ax_doe is not None:
    BLUE = "tab:blue"
    ax_doe.plot(cohp_df["cohp_total"], cohp_df["energy"], color="black", lw=1.0, label="-COHP")
    ax_doe.plot(cohp_df["icohp_total"], cohp_df["energy"], color="black", lw=1.0, linestyle="--",
                label=f"-ICOHP\\nICOHP = {{ICOHP_FERMI:.1f}} eV")
    ax_doe.axvline(0, color="0.3", lw=0.6)
    ax_doe.set_xlabel("-COHP, -ICOHP / eV")
    top1 = ax_doe.twiny()
    top1.plot(-cohp_df["doe"], cohp_df["energy"], color=BLUE, lw=1.0, label="-DOE")
    top1.set_xlabel("-DOE / eV.eV$^{{-1}}$", color=BLUE)
    top1.tick_params(axis="x", colors=BLUE)
    top1.spines["top"].set_color(BLUE)
    top2 = ax_doe.twiny()
    top2.spines["top"].set_position(("outward", 42))
    for side in ("left", "right", "bottom"):
        top2.spines[side].set_visible(False)
    top2.plot(-cohp_df["idoe"], cohp_df["energy"], color=BLUE, lw=1.2, linestyle="--",
              label=rf"-$\\int$DOE dE" + "\\n" + rf"$E_{{{{band}}}}$ = {{E_BAND:.1f}} eV")
    top2.set_xlabel(r"-$\\int$DOE dE / eV", color=BLUE)
    top2.tick_params(axis="x", colors=BLUE)
    top2.spines["top"].set_color(BLUE)
    handles = [h for h in ax_doe.get_lines() + top1.get_lines() + top2.get_lines()
               if not h.get_label().startswith("_")]
    top2.legend(handles, [h.get_label() for h in handles], fontsize=6.5, loc="center left",
                bbox_to_anchor=(0.0, 0.3), frameon=True, framealpha=0.85, edgecolor="none")
    doe_tops = [top1, top2]

# -- pDOS panel (right) --
# Total DOS: black line, with a gray fill limited to where the total curve sits
# ABOVE the envelope of the colored projections -- not shaded all the way down
# to the baseline, since that part is already shown by the projections below it.
ax_pdos.fill_betweenx(
    energy, envelope, total_curve, where=(total_curve >= envelope),
    interpolate=True, color="0.5", alpha=0.3, linewidth=0,
)
ax_pdos.plot(total_curve, energy, color="black", lw=1.0, label="Total DOS")

for pdos_set, curve in zip(PDOS_SETS, pdos_curves):
    fill_fermi(ax_pdos, energy, curve, pdos_set["color"], pdos_set["alpha"])
    ax_pdos.plot(curve, energy, color=pdos_set["color"], lw=0.6, label=pdos_set["label"])
    # PLOTC/PLOTW on this set's PDOS directive: a dashed band-center line and/or
    # a shaded +/- one standard deviation band, in the set's own color, across
    # all panels; only the pDOS panel gets the legend entries.
    for ax in panels:
        if pdos_set["band_width"] is not None:
            center, half_width = pdos_set["band_width"]
            ax.axhspan(center - half_width, center + half_width, color=pdos_set["color"], alpha=0.12, lw=0,
                       label=pdos_set["band_label"] + ", bandwidth (+/- 1 sigma)" if ax is ax_pdos else None)
        if pdos_set["band_center"] is not None:
            ax.axhline(pdos_set["band_center"], color=pdos_set["color"], lw=0.8, linestyle="--",
                       label=pdos_set["band_label"] + ", band center" if ax is ax_pdos else None)
        if pdos_set["cond_width"] is not None:
            center, half_width = pdos_set["cond_width"]
            ax.axhspan(center - half_width, center + half_width, color=pdos_set["color"], alpha=0.07, lw=0,
                       label=pdos_set["band_label"] + ", conduction bandwidth (+/- 1 sigma)" if ax is ax_pdos else None)
        if pdos_set["cond_center"] is not None:
            ax.axhline(pdos_set["cond_center"], color=pdos_set["color"], lw=0.8, linestyle=":",
                       label=pdos_set["band_label"] + ", conduction band center" if ax is ax_pdos else None)

ax_pdos.axvline(0, color="0.3", lw=0.6)
ax_pdos.axhline(E_FERMI, color="firebrick", lw=FERMI_LW, label="Fermi level")
if ax_doe is not None:
    ax_doe.axhline(E_FERMI, color="firebrick", lw=FERMI_LW)
ax_pdos.set_xlabel("DOS / states eV$^{{-1}}$")
if ax_cohp is None:
    ax_pdos.set_ylabel("E / eV")
ax_pdos.legend(fontsize=8, frameon=False, loc="lower right")

ax_pdos.set_ylim(
    E_MIN if E_MIN is not None else energy.min(),
    E_MAX if E_MAX is not None else energy.max(),
)
if E_MIN is not None or E_MAX is not None:
    # Scale each panel on the data inside the energy window only.
    y_lo, y_hi = ax_pdos.get_ylim()
    for ax in panels + doe_tops:
        fit_x_to_window(ax, y_lo, y_hi)
for ax in doe_tops:
    align_zero(ax_doe, ax)

fig.savefig(Path(__file__).with_suffix(".svg"))
plt.show()
'''
    Path(script_path).write_text(script)


# ---------------------------------------------------------------------------
# Molecular orbitals: Molden (STO) export and largest AO components
# ---------------------------------------------------------------------------

_ELEMENT_SYMBOLS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni "
    "Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe "
    "Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au "
    "Hg Tl Pb Bi Po At Rn"
).split()

# (nx, ny, nz) of the Slater-type orbital in the WebMO/Jmol convention:
# psi = (x^nx)(y^ny)(z^nz)(r^q) exp(-zeta r), except nx == -2 -> d_z^2
# (2z^2 - x^2 - y^2) and ny == -2 -> d_x^2-y^2 (x^2 - y^2).
_AO_ANGULAR = {
    "s": (0, 0, 0),
    "p_x": (1, 0, 0), "p_y": (0, 1, 0), "p_z": (0, 0, 1),
    "d_xy": (1, 1, 0), "d_xz": (1, 0, 1), "d_yz": (0, 1, 1),
    "d_z^2": (-2, 0, 0), "d_x^2-y^2": (0, -2, 0),
}
_AO_LABEL_RE = re.compile(r"^(\d+)([a-z].*)$")

# Angular quantum number and normalization constant of the real harmonic
# written as the Cartesian monomial (divided by r^l) used by Jmol:
# s: 1/sqrt(4 pi); p: sqrt(3/4 pi) x/r; d_xy, d_xz, d_yz: sqrt(15/4 pi) xy/r^2;
# d_z^2: sqrt(5/16 pi) (2z^2-x^2-y^2)/r^2; d_x^2-y^2: sqrt(15/16 pi) (x^2-y^2)/r^2.
_AO_ANGULAR_NORM = {
    "s": (0, 1.0 / np.sqrt(4.0 * np.pi)),
    "p_x": (1, np.sqrt(3.0 / (4.0 * np.pi))),
    "p_y": (1, np.sqrt(3.0 / (4.0 * np.pi))),
    "p_z": (1, np.sqrt(3.0 / (4.0 * np.pi))),
    "d_xy": (2, np.sqrt(15.0 / (4.0 * np.pi))),
    "d_xz": (2, np.sqrt(15.0 / (4.0 * np.pi))),
    "d_yz": (2, np.sqrt(15.0 / (4.0 * np.pi))),
    "d_z^2": (2, np.sqrt(5.0 / (16.0 * np.pi))),
    "d_x^2-y^2": (2, np.sqrt(15.0 / (16.0 * np.pi))),
}


def _atomic_number(symbol: str) -> int:
    """Atomic number of an element symbol (H to Rn)."""
    try:
        return _ELEMENT_SYMBOLS.index(symbol.capitalize()) + 1
    except ValueError:
        raise ValueError(f"unknown element symbol {symbol!r}") from None


_BOHR_IN_ANGSTROM = 0.529177210903  # 1 bohr / angstrom
_NORM_S_TOLERANCE = 0.01  # |c.S.c - 1| above which the MO report warns


@dataclass
class BasisFunction:
    """One contracted Slater-type basis function from ``basisFunctions.lobster``.

    Attributes
    ----------
    symbol : str
        Element symbol.
    label : str
        Orbital label as written by LOBSTER, e.g. ``"4p_y"``.
    atom_index : int
        1-indexed atom number.
    nx, ny, nz : int
        Angular exponents in the Jmol/WebMO convention (see module notes).
    q, alpha, coeff : numpy.ndarray
        Radial power, exponent (1/angstrom) and contraction coefficients of
        each primitive. ``coeff`` is already normalized to unit sum of
        squares, which Jmol requires.
    """

    symbol: str
    label: str
    atom_index: int
    nx: int
    ny: int
    nz: int
    q: np.ndarray
    alpha: np.ndarray
    coeff: np.ndarray
    l: int = 0
    angular_norm: float = 1.0

    def jmol_terms(self) -> list[tuple[int, float, float]]:
        """Primitives as Jmol evaluates them.

        Jmol computes ``coef * x^nx y^ny z^nz r^d exp(-zeta r)`` per line,
        with the positions in bohr and `zeta` in bohr^-1. ``basisFunctions.lobster``
        gives the exponents `alpha` in angstrom^-1, so ``zeta = alpha *
        0.529177``. The LOBSTER radial part is
        ``sum_i c_i N_i r^(q_i - 1) exp(-zeta_i r)`` with the normalized
        STO constant ``N_i = (2 zeta_i)^(q_i + 1/2) / sqrt((2 q_i)!)``
        (computed with the exponent in bohr^-1), times a real harmonic whose
        Cartesian monomial already carries ``r^l``. Hence ``d = q_i - 1 - l``
        and the line coefficient is ``c_i N_i`` times the angular constant.

        This was checked numerically: the overlap matrix of the functions
        written for Jmol, integrated on a multicenter grid, equals the
        ``overlapMatrices.lobster`` of LOBSTER to four decimals (Ru-Ru, Ru-O,
        Ru-H, C-C and C-H pairs of the Ru13 test).

        Returns
        -------
        list of tuple
            ``(d, zeta, coef)`` for each primitive, in file order, with
            `zeta` in bohr^-1.
        """
        out = []
        for q, a, c in zip(self.q, self.alpha, self.coeff):
            q = int(q)
            zeta = float(a) * _BOHR_IN_ANGSTROM
            norm = (2.0 * zeta) ** (q + 0.5) / math.sqrt(float(math.factorial(2 * q)))
            out.append((q - 1 - self.l, zeta, float(c * norm * self.angular_norm)))
        return out


def read_basis_functions(path: str | Path, normalize: bool = False) -> list[BasisFunction]:
    """Read ``basisFunctions.lobster`` (written by ``writeBasisFunctions``).

    The coefficients are those of normalized STO primitives, so the
    contracted radial function already has unit norm (checked on the Ru
    basis). `normalize` rescales them to unit sum of squares instead; it
    is kept for comparison with older outputs and should not be used for
    Jmol.
    """
    lines = _read_lines(path)[2:]
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.strip():
            current.append(line)
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    basis = []
    for block in blocks:
        head = block[0].split()  # e.g. Ru 5s at atom 1
        symbol, label, atom_index = head[0], head[1], int(head[-1])
        match = _AO_LABEL_RE.match(label)
        if match is None or match.group(2) not in _AO_ANGULAR:
            raise ValueError(f"unsupported atomic orbital {label!r} in {path}")
        nx, ny, nz = _AO_ANGULAR[match.group(2)]
        l_ang, ang_norm = _AO_ANGULAR_NORM[match.group(2)]
        prim = np.array([[float(v) for v in ln.split()[:3]] for ln in block[2:]])
        coeff = prim[:, 2]
        if normalize:
            coeff = coeff / np.sqrt(np.sum(coeff ** 2))
        basis.append(BasisFunction(
            symbol=symbol, label=label, atom_index=atom_index, nx=nx, ny=ny, nz=nz,
            q=prim[:, 0].astype(int), alpha=prim[:, 1], coeff=coeff,
            l=l_ang, angular_norm=float(ang_norm),
        ))
    return basis


def read_coefficient_matrices(
    path: str | Path,
) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
    """Read a LOBSTER ``coefficientMatrices*.lobster`` file.

    Returns
    -------
    dict
        ``{(spin, kpoint): (real, imag)}`` (both 1-indexed), each array of
        shape ``(n_basis_functions, n_bands)``.
    """
    lines = _read_lines(path)
    out: dict[tuple[int, int], list] = {}
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("coefficient matrix"):
            tokens = line.split()
            spin = int(tokens[tokens.index("spin") + 1])
            kpoint = int(tokens[tokens.index("kpoint") + 1])
            kind = "re" if "real" in lines[i + 1].lower() else "im"
            rows = []
            j = i + 3  # skip title, "Real/Imag parts" and the band header
            while j < len(lines) and lines[j].strip() and not lines[j].startswith("coefficient"):
                rows.append([float(v) for v in lines[j].split()[1:]])
                j += 1
            entry = out.setdefault((spin, kpoint), [None, None])
            entry[0 if kind == "re" else 1] = np.array(rows)
            i = j
        else:
            i += 1
    return {k: (v[0], v[1]) for k, v in out.items()}


def read_overlap_matrix(path: str | Path) -> np.ndarray:
    """Read the real part of the first k-point of ``overlapMatrices.lobster``.

    Returns
    -------
    numpy.ndarray
        Overlap matrix of the LOBSTER basis functions, shape
        ``(n_basis, n_basis)``.
    """
    lines = _read_lines(path)
    rows = []
    j = 3  # title, "Real parts" and the header with the function names
    while j < len(lines) and lines[j].strip() and not lines[j].startswith("overlap"):
        rows.append([float(v) for v in lines[j].split()[1:]])
        j += 1
    return np.array(rows)


def read_eigenval(path: str | Path, n_spin: int, n_bands: int) -> dict:
    """Read VASP's ``EIGENVAL``: k-points, energies and occupations.

    Only the first `n_bands` bands (those LOBSTER wrote coefficients for)
    are kept. For a spin-unpolarized run the occupations are doubled, as
    in the original tool, to count electrons rather than orbitals.

    Returns
    -------
    dict
        ``kpoints`` (``(n_kp, 4)``: kx, ky, kz, weight), ``energies`` and
        ``occupations`` (both ``(n_kp, n_spin, n_bands)``).
    """
    lines = _read_lines(path)
    n_kp, n_bands_file = (int(v) for v in lines[5].split()[1:3])
    idx = 6
    kpoints = np.zeros((n_kp, 4))
    energies = np.zeros((n_kp, n_spin, n_bands))
    occupations = np.zeros((n_kp, n_spin, n_bands))
    for ik in range(n_kp):
        while not lines[idx].strip():
            idx += 1
        kpoints[ik] = [float(v) for v in lines[idx].split()[:4]]
        idx += 1
        for b in range(min(n_bands, n_bands_file)):
            parts = lines[idx + b].split()
            if n_spin == 1:
                energies[ik, 0, b] = float(parts[1])
                occupations[ik, 0, b] = 2.0 * float(parts[2])
            else:
                energies[ik, 0, b], energies[ik, 1, b] = float(parts[1]), float(parts[2])
                occupations[ik, 0, b], occupations[ik, 1, b] = float(parts[3]), float(parts[4])
        idx += n_bands_file
    return {"kpoints": kpoints, "energies": energies, "occupations": occupations}


def read_vasprun_eigenval(path: str | Path, n_spin: int, n_bands: int) -> dict:
    """Same result as `read_eigenval`, read from VASP's ``vasprun.xml``.

    Used when ``EIGENVAL`` is missing. The eigenvalues of the last ionic
    step are taken, with the k-points and weights of the run. As in
    `read_eigenval`, the occupations of a spin-unpolarized run are doubled.

    Returns
    -------
    dict
        ``kpoints`` (``(n_kp, 4)``), ``energies`` and ``occupations``
        (both ``(n_kp, n_spin, n_bands)``).
    """
    import xml.etree.ElementTree as ET

    kpoint_rows: list[list[float]] = []
    weights: list[float] = []
    last_eigen = None
    for _, elem in ET.iterparse(str(path), events=("end",)):
        if elem.tag == "varray" and elem.get("name") == "kpointlist" and not kpoint_rows:
            kpoint_rows = [[float(v) for v in r.text.split()] for r in elem.findall("v")]
        elif elem.tag == "varray" and elem.get("name") == "weights" and not weights:
            weights = [float(r.text.split()[0]) for r in elem.findall("v")]
        elif elem.tag == "eigenvalues":
            last_eigen = elem
        elif elem.tag == "calculation" and last_eigen is not None:
            # keep only the last step's block; free the rest of the tree
            pass
    if last_eigen is None or not kpoint_rows:
        raise ValueError(f"no eigenvalues or k-points found in {path}")
    spin_sets = last_eigen.find("array").find("set").findall("set")
    n_kp = len(kpoint_rows)
    energies = np.zeros((n_kp, n_spin, n_bands))
    occupations = np.zeros((n_kp, n_spin, n_bands))
    for isp in range(min(n_spin, len(spin_sets))):
        for ik, kset in enumerate(spin_sets[isp].findall("set")):
            rows = kset.findall("r")[:n_bands]
            for ib, r in enumerate(rows):
                e, occ = (float(v) for v in r.text.split()[:2])
                energies[ik, isp, ib] = e
                occupations[ik, isp, ib] = 2.0 * occ if n_spin == 1 else occ
    if len(weights) != n_kp:
        weights = [1.0 / n_kp] * n_kp
    kpoints = np.column_stack([np.array(kpoint_rows)[:, :3], np.array(weights)])
    return {"kpoints": kpoints, "energies": energies, "occupations": occupations}


@dataclass
class MolecularOrbitals:
    """Molecular orbitals as LCAO coefficients on LOBSTER's Slater basis.

    Attributes
    ----------
    basis : list of BasisFunction
    kpoints : numpy.ndarray
        Shape ``(n_kp, 4)``: kx, ky, kz and weight.
    energies, occupations : numpy.ndarray
        Shape ``(n_kp, n_spin, n_mo)``; energies in eV (VASP's reference).
    coefficients : numpy.ndarray
        Shape ``(n_kp, n_spin, n_basis, n_mo)``. LOBSTER stores complex
        coefficients; as in the original tool they are turned into real
        ones, keeping the modulus and giving it the sign of the dominant
        of the real/imaginary parts (exact for a Gamma-only run).
    norm_re, norm_im, norm_mo : numpy.ndarray
        Shape ``(n_kp, n_spin, n_mo)``: inverse norms of the real part,
        imaginary part and the final real coefficient vector (1 means a
        unit-norm vector for the last one). Only the last one is a norm
        in an orthonormal basis; the LOBSTER Slater basis is not
        orthogonal, see `norm_s`.
    norm_s : numpy.ndarray or None
        Shape ``(n_kp, n_spin, n_mo)``: the true norm ``c^T S c`` of each
        orbital, computed with ``overlapMatrices.lobster``. It is 1 for
        the default ``coefficientMatricesLSO1.lobster`` and is what Jmol
        integrates. None if the overlap file is missing or if there is
        more than one k-point.
    """

    basis: list[BasisFunction]
    kpoints: np.ndarray
    energies: np.ndarray
    occupations: np.ndarray
    coefficients: np.ndarray
    norm_re: np.ndarray
    norm_im: np.ndarray
    norm_mo: np.ndarray
    norm_s: np.ndarray | None = None
    eigen_source: str = "EIGENVAL"

    @property
    def n_spin(self) -> int:
        return self.coefficients.shape[1]

    @property
    def n_mo(self) -> int:
        return self.coefficients.shape[3]

    def fermi_index(self, kpoint: int = 0, spin: int = 0) -> int | None:
        """0-indexed first MO whose occupation is below 0.01, or None."""
        below = np.nonzero(self.occupations[kpoint, spin] < 0.01)[0]
        return int(below[0]) if below.size else None

    def largest_components(self, kpoint: int = 0, spin: int = 0, threshold: float = 0.20) -> pd.DataFrame:
        """Table of the large coefficients, one row per (MO, basis function).

        Only coefficients whose absolute value exceeds `threshold` are kept.

        Columns: ``mo`` (1-indexed), ``energy``, ``basis`` (1-indexed),
        ``atom``, ``symbol``, ``orbital`` and ``coefficient``.
        """
        coef = self.coefficients[kpoint, spin]
        rows = []
        for i in range(self.n_mo):
            for p in np.nonzero(np.abs(coef[:, i]) > threshold)[0]:
                b = self.basis[p]
                rows.append({
                    "mo": i + 1, "energy": self.energies[kpoint, spin, i], "basis": int(p) + 1,
                    "atom": b.atom_index, "symbol": b.symbol, "orbital": b.label,
                    "coefficient": coef[p, i],
                })
        return pd.DataFrame(rows)


_MO_FILE_HINTS = {
    "EIGENVAL": "Neither EIGENVAL nor vasprun.xml was found: copy one of them from the VASP run into the LOBSTER directory.",
    "basisFunctions.lobster": "basisFunctions.lobster needs 'writeBasisFunctions' in lobsterin.",
    "coefficientMatricesLSO1.lobster": "The coefficient matrices need 'writeMatricesToFile' in lobsterin.",
    "coefficientMatricesLSO2.lobster": "The coefficient matrices need 'writeMatricesToFile' in lobsterin.",
    "coefficientMatrices.lobster": "The coefficient matrices need 'writeMatricesToFile' in lobsterin.",
}


def mo_inputs_available(lobster_dir: str | Path, coefficient_file: str = "coefficientMatricesLSO1.lobster") -> bool:
    """Tell whether the files of the MO analysis are all in `lobster_dir`.

    These are ``basisFunctions.lobster``, the coefficient matrices (by default
    ``coefficientMatricesLSO1.lobster``) and VASP's ``EIGENVAL`` or ``vasprun.xml``.
    Without ``--no-mo``, their presence switches ``--mo`` on.
    """
    lobster_dir = Path(lobster_dir)
    names = ["basisFunctions.lobster", coefficient_file]
    for name in names:
        try:
            _find_lobster_file(lobster_dir, name)
        except FileNotFoundError:
            return False
    for name in ("EIGENVAL", "vasprun.xml"):
        try:
            _find_lobster_file(lobster_dir, name)
            return True
        except FileNotFoundError:
            continue
    return False


def jmol_mo_script_items(run: "SelectLobster", output_dir: str | Path) -> list[dict]:
    """Write one Jmol script per k-point of the Molden files ``MOs_K-xxx.mlf``.

    Each ``jmol_mo_k<nnn>.spt`` loads the Molden file and shows the HOMO. The
    orbital numbers of Jmol are the ones of the MO column of the MO tab.

    Returns
    -------
    list of dict
        Items with the keys ``key``, ``title``, ``file`` and ``text``, like
        `write_jmol_script_files`; empty without orbitals or Molden files.
    """
    output_dir = Path(output_dir)
    mos = getattr(run, "mos", None)
    items: list[dict] = []
    if mos is None:
        return items
    for ik in range(mos.kpoints.shape[0]):
        mlf = f"MOs_K-{ik + 1:03d}.mlf"
        if not (output_dir / mlf).exists():
            continue
        text = "\n".join([
            f'load "{mlf}" filter "nosort";',
            "# Orbital numbers are the ones of the MO column of the MO tab, whose Jmol buttons show one orbital.",
            "# Commands to show an orbital (type them in the console): mo 25  /  mo fill nomesh translucent 0.4  /  mo HOMO  /  mo LUMO  /  mo cutoff 0.02  /  mo color red blue",
        ]) + "\n"
        item = {"key": f"mo_k{ik + 1:03d}", "title": f"Molecular orbitals, k-point {ik + 1} ({mlf})",
                "file": f"jmol_mo_k{ik + 1:03d}.spt", "text": text}
        (output_dir / item["file"]).write_text(text)
        items.append(item)
    return items


def read_molecular_orbitals(
    lobster_dir: str | Path,
    n_spin: int,
    coefficient_file: str = "coefficientMatricesLSO1.lobster",
    normalize_sto: bool = False,
) -> MolecularOrbitals:
    """Read the basis set, coefficient matrices and EIGENVAL of a run.

    The files must exist in `lobster_dir`; ``basisFunctions.lobster`` and
    the coefficient matrices need ``writeBasisFunctions``,
    ``printLCAORealSpaceWavefunction`` and ``writeMatricesToFile`` in the
    ``lobsterin`` (``EIGENVAL`` comes from VASP).

    Parameters
    ----------
    lobster_dir : str or Path
    n_spin : int
    coefficient_file : str, default "coefficientMatricesLSO1.lobster"
        Coefficient file to use (the original tool hard-codes this one).
    normalize_sto : bool, default False
        Rescale the contraction coefficients to unit sum of squares (see
        `read_basis_functions`); not wanted for Jmol.
    """
    lobster_dir = Path(lobster_dir)
    needed = ["basisFunctions.lobster", coefficient_file]
    try:
        _find_lobster_file(lobster_dir, "EIGENVAL")
    except FileNotFoundError:
        needed.append("vasprun.xml")
    missing = []
    for name in needed:
        try:
            _find_lobster_file(lobster_dir, name)
        except FileNotFoundError:
            missing.append("EIGENVAL" if name == "vasprun.xml" else name)
    if missing:
        raise FileNotFoundError(
            "missing for the MO analysis: " + ", ".join(missing) + ". "
            + " ".join(_MO_FILE_HINTS[name] for name in missing if name in _MO_FILE_HINTS)
        )
    basis = read_basis_functions(
        _find_lobster_file(lobster_dir, "basisFunctions.lobster"), normalize=normalize_sto
    )
    matrices = read_coefficient_matrices(_find_lobster_file(lobster_dir, coefficient_file))
    n_kp_file = max(k for _, k in matrices)
    n_basis = len(basis)
    n_mo = matrices[(1, 1)][0].shape[1]
    eigen_source = "EIGENVAL"
    try:
        eig = read_eigenval(_find_lobster_file(lobster_dir, "EIGENVAL"), n_spin, n_mo)
    except FileNotFoundError:
        eigen_source = "vasprun.xml"
        eig = read_vasprun_eigenval(_find_lobster_file(lobster_dir, "vasprun.xml"), n_spin, n_mo)
    n_kp = min(n_kp_file, eig["kpoints"].shape[0])

    coefficients = np.zeros((n_kp, n_spin, n_basis, n_mo))
    norm_re = np.zeros((n_kp, n_spin, n_mo))
    norm_im = np.zeros_like(norm_re)
    norm_mo = np.zeros_like(norm_re)
    with np.errstate(divide="ignore"):
        for ik in range(n_kp):
            for isp in range(n_spin):
                re, im = matrices[(isp + 1, ik + 1)]
                mag = np.hypot(re, im)
                # sign from the dominant component, exactly as the original
                negative = np.where(np.abs(re) > np.abs(im), re < 0.0, im < 0.0)
                mo = np.where(negative, -mag, mag)
                coefficients[ik, isp] = mo
                norm_re[ik, isp] = 1.0 / np.sqrt(np.sum(re ** 2, axis=0))
                norm_im[ik, isp] = 1.0 / np.sqrt(np.sum(im ** 2, axis=0))
                norm_mo[ik, isp] = 1.0 / np.sqrt(np.sum(mo ** 2, axis=0))
    norm_s = None
    if n_kp == 1:
        try:
            overlap = read_overlap_matrix(_find_lobster_file(lobster_dir, "overlapMatrices.lobster"))
        except FileNotFoundError:
            overlap = None
        if overlap is not None and overlap.shape == (n_basis, n_basis):
            norm_s = np.zeros_like(norm_mo)
            for isp in range(n_spin):
                c = coefficients[0, isp]
                norm_s[0, isp] = np.einsum("mi,mn,ni->i", c, overlap, c)
    return MolecularOrbitals(
        basis=basis, kpoints=eig["kpoints"][:n_kp], energies=eig["energies"][:n_kp],
        occupations=eig["occupations"][:n_kp], coefficients=coefficients,
        norm_re=norm_re, norm_im=norm_im, norm_mo=norm_mo, norm_s=norm_s,
        eigen_source=eigen_source,
    )


def write_molden(
    mos: MolecularOrbitals,
    structure: "AtomStructure",
    path: str | Path,
    kpoint: int = 0,
) -> None:
    """Write one k-point's MOs as a Molden file with Slater-type orbitals.

    The file (``[Atoms]``, ``[STO]``, ``[5D]``, ``[MO]`` sections) is meant
    for Jmol: ``load "file.mlf" filter "nosort"``. Coordinates are in
    angstrom and the STO exponents in bohr^-1 (no ``Angs`` on ``[STO]``).
    Radial powers and coefficients are written so that Jmol evaluates the
    normalized orbitals (see `BasisFunction.jmol_terms`).
    """
    spin_names = ("Alpha", "Beta ")
    out = ["[Molden Format]", "[Atoms] Angs"]
    for i, (sym, (x, y, z)) in enumerate(zip(structure.symbols, structure.xyz), start=1):
        out.append(f"{sym:<4}{i:5d}  {_atomic_number(sym):3d}  {x:13.6f}  {y:13.6f}  {z:13.6f}")
    out.append("[STO]")
    for b in mos.basis:
        for ip, (power, alpha, coef) in enumerate(b.jmol_terms()):
            zeta = alpha if ip == 0 else -alpha  # negative zeta: same MO coefficient as above
            out.append(f"{b.atom_index:4d} {b.nx:3d} {b.ny:3d} {b.nz:3d} {power:3d} "
                       f"{zeta:15.8f} {coef:15.8f}")
    out += ["[5D]", "[MO]"]
    for isp in range(mos.n_spin):
        for i in range(mos.n_mo):
            out.append(" Sym= A")
            out.append(f" Ene= {mos.energies[kpoint, isp, i]:13.6f}")
            out.append(f" Spin= {spin_names[isp]}")
            out.append(f" Occup= {mos.occupations[kpoint, isp, i]:13.6f}")
            col = mos.coefficients[kpoint, isp, :, i]
            out.extend(f" {j:4d}   {c:13.6f}" for j, c in enumerate(col, start=1))
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")


def _fortran_e72(x: float) -> str:
    """Fortran ``e7.2`` formatting, e.g. ``.12E-01``."""
    if x == 0.0:
        return ".00E+00"
    exp = int(np.floor(np.log10(abs(x)))) + 1
    mant = x / 10.0 ** exp
    if round(abs(mant), 2) >= 1.0:
        exp += 1
        mant /= 10.0
    return f"{mant:.2f}"[1:] + f"E{exp:+03d}"


def mo_report_lines(
    mos: MolecularOrbitals,
    threshold: float = 0.20,
    print_coefficients: bool = False,
) -> list[str]:
    """The original tool's MO report: AO inventory, MO list, largest components.

    Parameters
    ----------
    mos : MolecularOrbitals
    threshold : float, default 0.20
        A coefficient is "large" if its modulus exceeds this.
    print_coefficients : bool, default False
        Also print the AO names and coefficient values under each line of
        large components.
    """
    lines = [""]
    lines += _banner("Generating MOs file at the molden format", width=80)
    # AO inventory per atom
    names: list[str] = []
    for ib, b in enumerate(mos.basis):
        names.append(b.label)
        last = ib == len(mos.basis) - 1 or mos.basis[ib + 1].atom_index != b.atom_index
        if last:
            lines.append(f"At #{b.atom_index:3d}. {b.symbol:<4}:  {' '.join(names)}")
            names = []
    lines += ["Normalizing contracted STOs for jMol", ""]
    n_kp = mos.kpoints.shape[0]
    lines.append(f"ISPIN: {mos.n_spin:1d}{'':5} nAOs: {len(mos.basis):4d}{'':5} n KPOINTS: {n_kp:3d}")
    spin_names = ("Alpha", "Beta")
    for ik in range(n_kp):
        kx, ky, kz, w = mos.kpoints[ik]
        lines += ["", f"kp #{ik + 1:3d} at:{kx:8.5f} {ky:8.5f} {kz:8.5f}  w: {w:5.1f}",
                  f"Read eigenvalues and occupations from {mos.eigen_source}", "Read Real and Imaginary parts of the MOs"]
        for isp in range(mos.n_spin):
            lines += ["=" * 80, f"ISPIN: {isp + 1:1d}"]
            head = f"{'E / eV (occ)':>27}{'Re':>10}{'Im':>7}{'Norm':>9}"
            if mos.norm_s is not None:
                head += f"{'c.S.c':>9}"
            lines += [head, "-" * 80]
            ef = mos.fermi_index(ik, isp)
            for i in range(mos.n_mo):
                if i == ef:
                    lines.append("##    Fermi level ---------------")
                row = (
                    f"MO {isp * mos.n_mo + i + 1:4d}({isp + 1:1d})  {mos.energies[ik, isp, i]:8.2f} "
                    f"({mos.occupations[ik, isp, i]:4.2f})    {mos.norm_re[ik, isp, i]:6.2f} "
                    f"{mos.norm_im[ik, isp, i]:6.2f} > {mos.norm_mo[ik, isp, i]:6.2f}"
                )
                if mos.norm_s is not None:
                    row += f"{mos.norm_s[ik, isp, i]:9.3f}"
                lines.append(row)
        if mos.norm_s is None:
            lines += ["", f"{color.YELLOW}Note: overlapMatrices.lobster was not found (or there is more than one "
                          f"k-point), so the true norm c.S.c was not checked. Add 'writeMatricesToFile' "
                          f"to your lobsterin to get it.{color.OFF}"]
        else:
            bad = np.abs(mos.norm_s[ik] - 1.0) > _NORM_S_TOLERANCE
            if bad.any():
                lines.append("")
                lines += [
                    f"{color.RED}{text}{color.OFF}" for text in (
                        f"Warning: the true norm c.S.c differs from 1 for {int(bad.sum())} of "
                        f"{bad.size} orbitals (from {mos.norm_s[ik].min():.3f} to {mos.norm_s[ik].max():.3f}).",
                        "These coefficients do not refer to the overlapping Slater functions that Jmol draws.",
                        "The 'Integrated density' printed by Jmol is the true norm c.S.c, so these orbitals",
                        "will not integrate to 1 and their lobes will be misleading in Jmol.",
                        "Use --mo-file coefficientMatricesLSO1.lobster, for which c.S.c = 1.",
                    )
                ]
        lines.append("")
        lines += _banner("Largest components for each MO", width=80)
        lines.append(f"Threshold: c_pi >{threshold:5.2f}  (change it with --tmo)")
        lines.append("add --pmo to print the coefficients")
        lines.append("-" * 80)
        for isp in range(mos.n_spin):
            lines += ["", f"ISPIN: {isp + 1:1d}"]
            ef = mos.fermi_index(ik, isp)
            coef = mos.coefficients[ik, isp]
            for i in range(mos.n_mo):
                big = np.nonzero(np.abs(coef[:, i]) > threshold)[0]
                if i == ef:
                    lines.append("##    Fermi level ---------------")
                head = f"MO {isp * mos.n_mo + i + 1:4d}({mos.energies[ik, isp, i]:7.1f}):"
                if big.size == 0:
                    p = int(np.argmax(np.abs(coef[:, i])))
                    b = mos.basis[p]
                    lines.append(
                        f"{head} |max coeff| is {_fortran_e72(abs(coef[p, i]))} on "
                        f"{p + 1:4d}({b.symbol:>2}{b.atom_index:4d})  "
                    )
                    continue
                for g in range(0, big.size, 8):
                    chunk = big[g:g + 8]
                    prefix = head if g == 0 else " " * 17
                    lines.append(prefix + "".join(
                        f"{p + 1:4d}({mos.basis[p].symbol:>2}{mos.basis[p].atom_index:4d})  "
                        for p in chunk
                    ))
                    if print_coefficients:
                        lines.append(" " * 15 + "".join(f"{mos.basis[p].label:>14}" for p in chunk))
                        lines.append(" " * 17 + "".join(f"   {coef[p, i]:9.3f}  " for p in chunk))
    lines += ["-" * 80, "Relevant keywords in jmol:",
              '   load "file.mlf" filter "nosort"',
              '   load "file.log" filter "alpha|beta"']
    return lines


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# --diff: comparison of one or several systems with a common reference
# ---------------------------------------------------------------------------

_ATOMMAP_NAME = "atommap.dat"
_OUTCAR_ENERGY_RE = re.compile(r"energy\(sigma->0\)\s*=\s*([-0-9.]+)")
_OUTCAR_ENCUT_RE = re.compile(r"ENCUT\s*=\s*([0-9.]+)")
_OUTCAR_GGA_RE = re.compile(r"^\s*GGA\s*=\s*(\S+)")


def _strip_comment(line: str) -> str:
    """Remove a trailing ``!`` or ``#`` comment and surrounding blanks."""
    for mark in ("!", "#"):
        line = line.split(mark, 1)[0]
    return line.strip()


def _parse_atom_range(token: str) -> list[int]:
    """Expand ``"5"``, ``"1-13"`` or ``"1-12,14,16-18"`` into a list of 1-indexed atom numbers.

    No blank is allowed in the token: the pieces are separated by commas only."""
    atoms: list[int] = []
    for piece in token.split(","):
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", piece)
        if m is None:
            raise ValueError(f"cannot read the atom range {token!r}")
        first = int(m.group(1))
        last = int(m.group(2)) if m.group(2) else first
        if last < first:
            raise ValueError(f"descending atom range {token!r}")
        atoms += range(first, last + 1)
    return atoms


def _split_map_columns(text: str) -> list[str]:
    """The two columns of an atom map line.

    With a ``;`` or a ``|`` between the columns, blanks inside a column are ignored,
    so ``1-12, 14 ; 1-13`` is read as ``1-12,14`` and ``1-13``; without it, the
    columns are separated by blanks, as in ``1-12,14  1-13``."""
    for sep in (";", "|"):
        if sep in text:
            return ["".join(part.split()) for part in text.split(sep)]
    return text.split()


def read_atom_map(
    path: str | Path | None,
    ref_symbols: list[str],
    sys_symbols: list[str],
    unlisted_by_number: bool = True,
) -> np.ndarray:
    """Match the atoms of a system with those of the reference.

    The file has two columns, the atoms of the system and the atoms of the
    reference, each a number or a range such as ``1-13``; two ranges must
    have the same length and are matched in order. A ``-`` in the second
    column marks atoms without counterpart. Comments start with ``!`` or
    ``#``. An atom of the system that is not listed is matched with the
    reference atom of the same number, unless that number is already used,
    which is an error; atoms beyond the size of the reference are left
    unmatched. With ``unlisted_by_number=False`` an atom that is not listed
    has no counterpart (maps of a reaction, which are complete one-to-one lists).

    Parameters
    ----------
    path : str or Path or None
        Mapping file; None means the identity mapping.
    ref_symbols : list of str
        Element symbols of the reference.
    sys_symbols : list of str
        Element symbols of the system.
    unlisted_by_number : bool, default True
        Match an unlisted atom with the reference atom of the same number.

    Returns
    -------
    numpy.ndarray
        Integer array of length ``len(sys_symbols)``; entry ``i`` is the
        reference atom number matched with system atom ``i + 1``, or 0
        if there is none.

    Raises
    ------
    ValueError
        If the file is malformed, uses an atom twice, or matches atoms of
        different elements.
    """
    n_ref, n_sys = len(ref_symbols), len(sys_symbols)
    mapping = np.zeros(n_sys, dtype=int)
    listed = np.zeros(n_sys, dtype=bool)
    claimed: dict[int, int] = {}
    if path is not None:
        for number, raw in enumerate(_read_lines(path), start=1):
            line = _strip_comment(raw)
            if not line:
                continue
            tokens = _split_map_columns(line)
            where = f"{Path(path).name}, line {number}"
            if len(tokens) != 2:
                raise ValueError(f"{where}: expected two columns, got {line!r}")
            sys_atoms = _parse_atom_range(tokens[0])
            ref_atoms = [0] * len(sys_atoms) if tokens[1] == "-" else _parse_atom_range(tokens[1])
            if len(sys_atoms) != len(ref_atoms):
                raise ValueError(f"{where}: the two ranges have different lengths")
            for s, r in zip(sys_atoms, ref_atoms):
                if s > n_sys:
                    raise ValueError(f"{where}: the system has only {n_sys} atoms")
                if r > n_ref:
                    raise ValueError(f"{where}: the reference has only {n_ref} atoms")
                if listed[s - 1]:
                    raise ValueError(f"{where}: system atom {s} is listed twice")
                if r and r in claimed:
                    raise ValueError(f"{where}: reference atom {r} is used twice")
                listed[s - 1] = True
                mapping[s - 1] = r
                if r:
                    claimed[r] = s
    for s in range(1, n_sys + 1):
        if listed[s - 1] or s > n_ref or (path is not None and not unlisted_by_number):
            continue
        if s in claimed:
            raise ValueError(
                f"system atom {s} is not listed but reference atom {s} is already "
                f"used by system atom {claimed[s]}; list atom {s} explicitly "
                f"(with '-' if it has no counterpart)"
            )
        mapping[s - 1] = s
        claimed[s] = s
    wrong = [
        f"{s + 1} ({sys_symbols[s]}) -> {r} ({ref_symbols[r - 1]})"
        for s, r in enumerate(mapping)
        if r and sys_symbols[s].upper() != ref_symbols[r - 1].upper()
    ]
    if wrong:
        raise ValueError(
            "matched atoms of different elements: " + ", ".join(wrong[:5])
            + (" ..." if len(wrong) > 5 else "")
            + ". Add or correct the atom map."
        )
    return mapping


def read_outcar_energy(path: str | Path) -> tuple[float, float | None, str | None]:
    """Read the final energy and the main settings of a VASP OUTCAR.

    Parameters
    ----------
    path : str or Path
        OUTCAR, plain or gzip-compressed.

    Returns
    -------
    tuple
        ``(energy, encut, gga)``: the last ``energy(sigma->0)`` in eV, the
        plane-wave cutoff in eV and the ``GGA`` tag, the last two None if
        not found.

    Raises
    ------
    ValueError
        If the file contains no energy.
    """
    energy = encut = gga = None
    for line in _read_lines(path):
        m = _OUTCAR_ENERGY_RE.search(line)
        if m:
            energy = float(m.group(1))
            continue
        if encut is None:
            m = _OUTCAR_ENCUT_RE.search(line)
            if m:
                encut = float(m.group(1))
        if gga is None:
            m = _OUTCAR_GGA_RE.match(line)
            if m:
                gga = m.group(1)
    if energy is None:
        raise ValueError(f"no 'energy(sigma->0)' found in {path}")
    return energy, encut, gga


@dataclass
class Reactions:
    """Content of a ``reactions.in`` file.

    Attributes
    ----------
    species : dict
        Isolated species (``Ref`` is the clean reference) mapped to an
        OUTCAR path or an energy in eV, as written in the file.
    reactions : list of tuple
        ``(label, terms, line)`` for each system; `label` is the name of the
        system folder and `terms` the list of ``(coefficient, species)`` of
        the reaction.
    base : pathlib.Path
        Directory of the file, used to resolve relative OUTCAR paths.
    """

    species: dict[str, str]
    reactions: list[tuple[str, list[tuple[float, str]], int]]
    base: Path


def parse_reaction(text: str, species: dict[str, str]) -> list[tuple[float, str]]:
    """Parse ``Ref + 4 A + 2 B`` into ``[(1, 'Ref'), (4, 'A'), (2, 'B')]``.

    The first term is the substrate, with coefficient 1: the bare cluster
    for an adsorption, or an adsorbed system for an exchange. Terms are
    separated by ``+``, or by `` - `` with blanks on both sides, which
    gives a negative coefficient (``Astar + B - A``). A coefficient may be
    glued to the name (``4A``), separated (``4 A``), written with ``*``
    (``4*A``), decimal (``0.5 H2``) or absent (1). A word that is exactly a
    declared species name is read as that name, which keeps names such as
    ``H2`` unambiguous.

    Raises
    ------
    ValueError
        If a species is unknown, a term is empty, or the first term does
        not have coefficient 1.
    """
    terms: list[tuple[float, str]] = []
    sign = 1.0
    for i, piece in enumerate(re.split(r"(\+|\s-\s)", text)):
        if i % 2 == 1:
            sign = 1.0 if piece == "+" else -1.0
            continue
        term = piece.strip()
        if not term:
            raise ValueError(f"empty term in reaction {text!r}")
        if term in species:
            terms.append((sign, term))
            continue
        m = re.fullmatch(r"(\d+(?:\.\d+)?|\.\d+)\s*\*?\s*(\S.*)", term)
        if m is None or m.group(2).strip() not in species:
            raise ValueError(f"unknown species in {term!r} (reaction {text!r})")
        terms.append((sign * float(m.group(1)), m.group(2).strip()))
    if terms[0][0] != 1.0:
        raise ValueError(f"the first term must be the substrate, with coefficient 1: {text!r}")
    return terms


def read_reactions(path: str | Path) -> Reactions:
    """Read ``reactions.in``.

    Lines with two words declare a species (``name  OUTCAR-or-energy``);
    the others are reactions (``label  Ref + 4 A + 2 B``), the label being
    the name of the system folder.
    Comments start with ``!`` or ``#``.
    """
    path = Path(path)
    species: dict[str, str] = {}
    pending: list[tuple[str, str, int]] = []
    for number, raw in enumerate(_read_lines(path), start=1):
        line = _strip_comment(raw)
        if not line:
            continue
        tokens = line.split()
        if "+" in line or len(tokens) > 2:
            pending.append((tokens[0], " ".join(tokens[1:]), number))
        else:
            if len(tokens) != 2:
                raise ValueError(f"{path.name}, line {number}: expected 'name  OUTCAR-or-energy'")
            species[tokens[0]] = tokens[1]
    reactions = []
    for label, text, number in pending:
        try:
            reactions.append((label, parse_reaction(text, species), number))
        except ValueError as exc:
            raise ValueError(f"{path.name}, line {number}: {exc}") from exc
    return Reactions(species=species, reactions=reactions, base=path.parent)


def _cohp_line(kind: str, total_ev: float, per_pair_ev: float) -> str:
    """Report line of an integrated COHP, in eV and in kcal.mol-1 (total and per pair)."""
    return (f"Integrated COHP ({kind}): {total_ev:8.2f} eV = {ev_to_kcal_per_mol(total_ev):9.1f} kcal.mol-1"
            f"   per pair: {per_pair_ev:6.2f} eV = {ev_to_kcal_per_mol(per_pair_ev):7.1f} kcal.mol-1")


def _band_energy_line(doe: pd.DataFrame) -> str:
    """Report line of the band energy, the integral of the DOE up to the Fermi level."""
    per_spin = doe.attrs["band_energy_spin"]
    detail = ""
    if len(per_spin) == 2:
        detail = f"  (alpha {per_spin[0]:.2f}, beta {per_spin[1]:.2f})"
    return (f"Band energy E_band (integral of the DOE up to E_F, whole cell): "
            f"{doe.attrs['band_energy']:.2f} eV{detail}")


def _cobi_line(total: float, per_pair: float, icohp_ev: float, n_pairs: int) -> str:
    """Report line of the integrated COBI of an analysis, the bond order of its pairs.

    The ratio of -ICOHP to ICOBI is the energy per unit of bond order; it
    is left out when there is no pair or no bond order.
    """
    line = f"Integrated COBI (read): {total:8.2f} bond order   per pair: {per_pair:6.2f}"
    if n_pairs and abs(total) > 1e-9:
        line += f"   -ICOHP/ICOBI: {icohp_ev / total:5.2f} eV"
    return line


def ev_to_kcal_per_mol(energy_ev: float) -> float:
    """Convert an energy from eV to kcal.mol-1 (thermochemical calorie).

    Uses ``scipy.constants``: ``e * N_A / (calorie * 1000)``, about 23.06
    kcal.mol-1 per eV.
    """
    from scipy import constants

    return energy_ev * constants.e * constants.N_A / (constants.calorie * 1000.0)


def adsorption_energy(
    system_outcar: str | Path,
    reaction: list[tuple[float, str]],
    energies: Reactions,
) -> dict:
    """Adsorption energy of one system from its reaction.

    E_ads = E(system) - sum_i nu_i E(species i), the sum including the
    substrate (first term) and the species with negative coefficients, such
    as the molecule released in an exchange. The per-ligand value divides by
    the sum of the positive coefficients after the first term.

    Parameters
    ----------
    system_outcar : str or Path
        OUTCAR of the adsorbed system.
    reaction : list of tuple
        ``(coefficient, species)`` terms from `parse_reaction`.
    energies : EnergyInput
        Species declarations.

    Returns
    -------
    dict
        ``e_total`` and ``e_per_ligand`` in eV and ``e_total_kcal`` and
        ``e_per_ligand_kcal`` in kcal.mol-1 (negative when adsorption is
        favourable), ``n_ligands``, and ``warnings`` (list of str) on
        mismatching ENCUT or GGA settings among the OUTCARs involved.
    """
    e_sys, encut_sys, gga_sys = read_outcar_energy(system_outcar)
    settings = {"system": (encut_sys, gga_sys)}
    e_sum = 0.0
    n_ligands = 0.0
    for index, (coef, name) in enumerate(reaction):
        value = energies.species[name]
        try:
            e_species = float(value)
        except ValueError:
            e_species, encut, gga = read_outcar_energy(energies.base / value)
            settings[name] = (encut, gga)
        e_sum += coef * e_species
        if index > 0 and coef > 0:
            n_ligands += coef
    warnings_out = []
    encuts = {v[0] for v in settings.values() if v[0] is not None}
    ggas = {v[1] for v in settings.values() if v[1] is not None}
    if len(encuts) > 1:
        warnings_out.append(f"ENCUT differs among the OUTCARs involved: {sorted(encuts)}")
    if len(ggas) > 1:
        warnings_out.append(f"GGA differs among the OUTCARs involved: {sorted(ggas)}")
    e_total = e_sys - e_sum
    e_per_ligand = e_total / n_ligands if n_ligands else float("nan")
    return {
        "e_total": e_total,
        "e_per_ligand": e_per_ligand,
        "e_total_kcal": ev_to_kcal_per_mol(e_total),
        "e_per_ligand_kcal": ev_to_kcal_per_mol(e_per_ligand),
        "n_ligands": n_ligands,
        "warnings": warnings_out,
    }


def _safe_name(text: str) -> str:
    """Make `text` usable in a file name or a column name."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("_") or "x"


def check_lobster_complete(directory: str | Path, structure: str | Path = "CONTCAR") -> list[str]:
    """Reasons why a LOBSTER calculation cannot be used, empty if it looks complete.

    The calculation must have ended (``lobsterout`` has its "finished in" line, when
    the file is there) and the files that selectLOBSTER reads must exist:
    the structure, ``COHPCAR.lobster``, ``ICOHPLIST.lobster`` and ``DOSCAR.lobster``.

    Parameters
    ----------
    directory : str or Path
        LOBSTER folder (a ``.zip`` is accepted, like everywhere else).
    structure : str or Path, default "CONTCAR"
        Structure file name.

    Returns
    -------
    list of str
        One message per problem.
    """
    directory = Path(directory)
    if not directory.exists():
        return [f"{directory} does not exist"]
    problems = []
    try:
        folder = _extract_zip_if_needed(directory)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        return [f"{directory} cannot be read ({exc})"]
    for name in ("COHPCAR.lobster", "ICOHPLIST.lobster", "DOSCAR.lobster"):
        try:
            _find_lobster_file(folder, name)
        except FileNotFoundError:
            problems.append(f"{name} is missing")
    if not Path(structure).is_absolute() and not (folder / structure).exists():
        try:
            _find_lobster_file(folder, str(structure))
        except FileNotFoundError:
            problems.append(f"{structure} is missing")
    try:
        text = _find_lobster_file(folder, "lobsterout").read_text(errors="replace")
    except (FileNotFoundError, OSError):
        text = None
    if text is not None and not re.search(r"finished in\s+\d+ h", text):
        problems.append("lobsterout has no 'finished in' line: LOBSTER did not finish")
    return problems


def _diff_atom_table(run: "SelectLobster", plotc: list[int]) -> pd.DataFrame:
    """Per-atom values compared by --diff, indexed by atom number from 1.

    Columns: ``symbol``, Mulliken and Loewdin charges of CHARGE.lobster,
    the pDOS charge, the magnetic moment (NaN without spin polarisation or
    without the file) and, for each pDOS set in `plotc`, the atom's own
    band center relative to the Fermi level (mean of both spins).
    """
    ch = run.charges
    table = pd.DataFrame(index=ch["atom"].to_numpy())
    table["symbol"] = ch["symbol"].to_numpy()
    nan = np.full(len(ch), np.nan)
    table["q_mull"] = ch["charge_lobster"].to_numpy() if "charge_lobster" in ch else nan
    table["q_loew"] = (
        ch["charge_loewdin_lobster"].to_numpy() if "charge_loewdin_lobster" in ch else nan
    )
    table["q_pdos"] = ch["charge"].to_numpy()
    table["magmom"] = ch["magmom"].to_numpy() if "magmom" in ch else nan
    spins = ["alpha"] if run.cohp_header.n_spin == 1 else ["alpha", "beta"]
    for k in plotc:
        centers = np.mean([run.per_atom_band_center_f(k, s) for s in spins], axis=0)
        table[f"bc{k}"] = centers - run.cohp_header.e_fermi
        centers_c = np.mean([run.per_atom_band_center_f(k, s, "conduction") for s in spins], axis=0)
        table[f"cc{k}"] = centers_c - run.cohp_header.e_fermi
        table[f"ne{k}"] = run.per_atom_electrons(k)
    return table


def _diff_pairs(run: "SelectLobster", spec_index: int, to_ref: dict[int, int] | None) -> dict:
    """Selected pairs of one cohpGenerator line, keyed by reference atoms.

    The value is a tuple ``(distance, -ICOHP, ICOBI)``, both summed over
    the spins (ICOBI is NaN without ``ICOBILIST.lobster``), so bonding is
    positive. A key
    is ``(i, j, n)``: the two atom numbers, sorted, and the rank ``n`` by
    distance among the contacts between the same two atoms (periodic
    images). `to_ref` translates atom numbers of a system into reference
    numbers (None for the reference itself); a pair with an unmatched atom
    gets the key ``("new", i, j, n)`` built from the system numbers.
    """
    spec = run.control.analysis_specs[spec_index]
    labels = run.cohp_header.pair_labels
    groups: dict[tuple, list[tuple[float, float]]] = {}
    for p in run._select_pairs(spec):
        _, i1, _, i2, dist = labels[p]
        value = float(-run.icohp[:, p].sum())
        cobi = float(run.icobi[:, p].sum()) if run.icobi is not None else float("nan")
        if to_ref is None:
            key = tuple(sorted((i1, i2)))
        else:
            r1, r2 = to_ref.get(i1, 0), to_ref.get(i2, 0)
            key = tuple(sorted((r1, r2))) if r1 and r2 else ("new",) + tuple(sorted((i1, i2)))
        groups.setdefault(key, []).append((dist, value, cobi))
    pairs = {}
    for key, items in groups.items():
        for rank, (dist, value, cobi) in enumerate(sorted(items)):
            pairs[key + (rank,)] = (dist, value, cobi)
    return pairs


def _load_diff_run(directory: Path, control: Path, structure: Path,
                   core_surface: Path | None, label: str,
                   is_reference: bool = False, translation=None,
                   core_surface_of_product=None) -> "SelectLobster":
    """Run the standard pipeline on one directory, keeping only the notes.

    For a reference, the atoms of the control file that it does not have
    (adsorbate atoms in a bare cluster) are ignored. `translation`, for a reactant
    of ``--reaction``, gives the atoms of the control file (numbered as the product)
    in the numbering of this run, from its symbols."""
    import contextlib
    import io

    global _STRUCTURE_COPIES_DIR
    buffer = io.StringIO()
    previous = _STRUCTURE_COPIES_DIR
    with tempfile.TemporaryDirectory(prefix="selectlobster_") as scratch:
        # CONTCAR.xyz and .cif go to a scratch folder: --diff writes nothing in the folders it reads
        _STRUCTURE_COPIES_DIR = Path(scratch)
        try:
            with contextlib.redirect_stdout(buffer):
                run = SelectLobster(
                    structure_file=structure, control_file=control, lobster_dir=directory,
                    core_surface_file=core_surface, auto_run=False,
                )
                run.clip_to_structure = is_reference
                run.atom_translation_factory = translation
                run.core_surface_of_product = core_surface_of_product
                run.run()
        finally:
            _STRUCTURE_COPIES_DIR = previous
    for line in buffer.getvalue().splitlines():
        if "Note:" in line and "were missing, so they were written" not in line:
            print(f"[{label}] {line[line.index('Note:'):]}")
    return run


def _write_dat(df: pd.DataFrame, path: Path) -> None:
    """Whitespace-separated table, like the other .dat outputs."""
    df.to_csv(path, index=False, sep=" ", na_rep="nan", float_format="%.6f")


def _symmetric_range(values: np.ndarray) -> float:
    """Upper bound of a symmetric Jmol RANGE, rounded up to 0.1 (at least 0.1)."""
    finite = values[np.isfinite(values)]
    top = float(np.abs(finite).max()) if finite.size else 0.0
    return max(0.1, math.ceil(top * 10 - 1e-9) / 10)


# ---------------------------------------------------------------------------
# --diff: tables of differences by property, times, file sizes, lobsterin
# ---------------------------------------------------------------------------

#: Per-atom properties compared by --diff, by family: ``(key, label, unit)``.
#: The band centers of the pDOS sets with PLOTC are added to the family
#: "Band centers" for each comparison.
DIFF_FAMILIES: dict[str, list[tuple[str, str, str]]] = {
    "Charges": [
        ("q_mull", "Mulliken, LOBSTER", "e"),
        ("q_loew", "Loewdin, LOBSTER", "e"),
        ("q_pdos_smear", "pDOS, with smearing", "e"),
    ],
    "Magnetic moments": [
        ("magmom_smear", "Total, with smearing", "muB"),
        ("magmom_s", "s, with smearing", "muB"),
        ("magmom_p", "p, with smearing", "muB"),
        ("magmom_d", "d, with smearing", "muB"),
    ],
    "Band centers": [
        ("d_center", "d band center, valence", "eV vs E_F"),
        ("d_center_cond", "d band center, conduction", "eV vs E_F"),
        ("d_center_full", "d band center, whole d band", "eV vs E_F"),
        ("d_electrons", "d electrons, valence", "e"),
    ],
    "Bonding": [
        ("valence", "Valence", "bond order"),
        ("ox", "Oxidation score", ""),
        ("n_contacts", "Contacts", ""),
        ("icohp_sum", "-ICOHP sum", "eV"),
        ("icohp_mean", "-ICOHP mean", "eV"),
        ("icobi_sum", "ICOBI sum", "bond order"),
        ("icobi_mean", "ICOBI mean", "bond order"),
        ("valence_far", "Far valence", "bond order"),
    ],
}


def read_lobster_times(lobster_dir: str | Path) -> dict[str, float]:
    """Wall, user and system time of the LOBSTER run, in seconds, from ``lobsterout``.

    Returns
    -------
    dict
        Keys ``wall``, ``user`` and ``sys``; empty if ``lobsterout`` is missing
        or has no timing lines.
    """
    try:
        text = _find_lobster_file(Path(lobster_dir), "lobsterout").read_text(errors="replace")
    except (FileNotFoundError, OSError):
        return {}
    out: dict[str, float] = {}
    for h, m, s, ms, kind in re.findall(
            r"(\d+)\s*h\s+(\d+)\s*min\s+(\d+)\s*s\s+(\d+)\s*ms of (wall|user|sys)\s+time", text):
        out[kind] = 3600 * int(h) + 60 * int(m) + int(s) + int(ms) / 1000.0
    return out


def read_lobsterin_keywords(lobster_dir: str | Path) -> dict[str, list[str]]:
    """Keywords of ``lobsterin``: lower-case keyword -> list of its argument strings.

    A keyword that appears on several lines (``basisfunctions``,
    ``cohpGenerator``) has one string per line. Comments are removed.
    """
    try:
        text = _find_lobster_file(Path(lobster_dir), "lobsterin").read_text(errors="replace")
    except (FileNotFoundError, OSError):
        return {}
    out: dict[str, list[str]] = {}
    for raw in text.splitlines():
        line = re.split(r"[!#]", raw, maxsplit=1)[0].strip()
        if line:
            tokens = line.split()
            out.setdefault(tokens[0].lower(), []).append(" ".join(tokens[1:]))
    return out


def _normalise_argument(text: str) -> str:
    """Arguments of a lobsterin line with numbers written canonically (-60. = -60)."""
    parts = []
    for token in text.split():
        try:
            parts.append(f"{float(token):g}")
        except ValueError:
            parts.append(token.lower())
    return " ".join(parts)


def diff_lobsterin(ref_dir: str | Path, sys_dir: str | Path) -> pd.DataFrame:
    """Keywords of ``lobsterin`` that differ between two folders.

    Returns
    -------
    pandas.DataFrame
        Columns ``keyword``, ``reference`` and ``system`` (``-`` where the
        keyword is absent); empty if the two files hold the same keywords.
    """
    a, b = read_lobsterin_keywords(ref_dir), read_lobsterin_keywords(sys_dir)
    rows = []
    for key in sorted(set(a) | set(b)):
        va = [_normalise_argument(t) for t in a.get(key, [])]
        vb = [_normalise_argument(t) for t in b.get(key, [])]
        if sorted(va) != sorted(vb):
            def shown(values: dict) -> str:
                if key not in values:
                    return "-"
                return " | ".join(values[key]).strip() or "(present)"

            rows.append({"keyword": key, "reference": shown(a), "system": shown(b)})
    return pd.DataFrame(rows, columns=["keyword", "reference", "system"])


def _file_sizes(lobster_dir: Path) -> dict[str, float]:
    """Size in MB of every ``*.lobster`` file of the folder (and of ``lobsterout``, ``lobsterin``)."""
    sizes = {}
    for path in sorted(Path(lobster_dir).iterdir()):
        if path.is_file() and (path.suffix == ".lobster" or path.name in ("lobsterin", "lobsterout")):
            sizes[path.name] = path.stat().st_size / 1e6
    return sizes


def _delta_frame(rows: list[tuple[str, float, float]], first: str) -> pd.DataFrame:
    """Table ``first``, reference, system, delta, ratio from ``(name, ref, sys)`` rows."""
    df = pd.DataFrame(rows, columns=[first, "reference", "system"])
    df["delta"] = df["system"] - df["reference"]
    with np.errstate(divide="ignore", invalid="ignore"):
        df["ratio"] = np.where(df["reference"] > 0, df["system"] / df["reference"], np.nan)
    return df


def _run_electrons(run: "SelectLobster") -> float:
    """Electrons of the integrated total pDOS (with the smearing offset), both spins."""
    total = run.pdos_profiles["total"].attrs["band_metrics"]
    value = total["alpha"]["integrated_dos_smearing"]
    if run.cohp_header.n_spin == 2:
        value += total["beta"]["integrated_dos_smearing"]
    return float(value)


def _settings_frame(ref: "SelectLobster", run: "SelectLobster") -> pd.DataFrame:
    """Numerical settings and global results of two runs, side by side."""
    def spill(r: "SelectLobster", i: int) -> float:
        s = read_lobster_spilling(r.lobster_dir)
        return float(s[0][i]) if s else float("nan")

    def sigma(r: "SelectLobster") -> float:
        v = getattr(r, "lobster_sigma", None)
        return float("nan") if v is None else float(v)

    def shift(r: "SelectLobster") -> float:
        return float(r.mid_gap["shift"]) if r.mid_gap is not None else 0.0

    def magnetization(r: "SelectLobster") -> float:
        return float(r.outcar_electron_count[1]) if r.outcar_electron_count is not None else float("nan")

    items = [
        ("Fermi level of VASP", "eV", lambda r: r.cohp_header.e_fermi),
        ("Energy step", "eV", lambda r: r.cohp_header.delta_e),
        ("Energy points", "", lambda r: r.cohp_header.n_bands),
        ("Decimal places", "", lambda r: r.cohp_header.decimal_places),
        ("Gaussian smearing of LOBSTER", "eV", sigma),
        ("GAUSSIAN offset of selectLOBSTER", "eV", lambda r: r.control.gaussian_width),
        ("Mid-gap shift of the integration limit", "eV", shift),
        ("Electrons of the integrated pDOS", "e", _run_electrons),
        ("Magnetization of VASP", "muB", magnetization),
        ("Total spilling", "%", lambda r: spill(r, 0)),
        ("Charge spilling", "%", lambda r: spill(r, 1)),
    ]
    rows = []
    for name, unit, getter in items:
        try:
            a, b = float(getter(ref)), float(getter(run))
        except (KeyError, TypeError, ValueError, AttributeError, IndexError):
            a = b = float("nan")
        rows.append({"quantity": name, "unit": unit, "reference": a, "system": b, "delta": b - a})
    return pd.DataFrame(rows)


def _times_frame(ref: "SelectLobster", run: "SelectLobster") -> pd.DataFrame:
    """Run times in seconds: LOBSTER (``lobsterout``) and the steps of selectLOBSTER."""
    rows = []
    ta, tb = read_lobster_times(ref.lobster_dir), read_lobster_times(run.lobster_dir)
    for kind, name in (("wall", "LOBSTER, wall time"), ("user", "LOBSTER, user time"),
                       ("sys", "LOBSTER, system time")):
        if kind in ta or kind in tb:
            rows.append((name, ta.get(kind, np.nan), tb.get(kind, np.nan)))
    steps = [k for k in ref.timings if k in run.timings] + [k for k in run.timings if k not in ref.timings]
    for key in steps:
        rows.append(("selectLOBSTER, " + key.replace("_", " "),
                     ref.timings.get(key, np.nan), run.timings.get(key, np.nan)))
    return _delta_frame(rows, "step")


def _files_frame(ref: "SelectLobster", run: "SelectLobster") -> pd.DataFrame:
    """Size in MB of the LOBSTER files of the two folders, with a total row."""
    sa, sb = _file_sizes(ref.lobster_dir), _file_sizes(run.lobster_dir)
    names = sorted(set(sa) | set(sb), key=lambda n: (-max(sa.get(n, 0), sb.get(n, 0)), n))
    rows = [(n, sa.get(n, np.nan), sb.get(n, np.nan)) for n in names]
    lob = [n for n in names if n.endswith(".lobster")]
    rows.append(("All .lobster files", sum(sa.get(n, 0.0) for n in lob), sum(sb.get(n, 0.0) for n in lob)))
    df = _delta_frame(rows, "file")
    return pd.concat([df.iloc[[-1]], df.iloc[:-1]], ignore_index=True)


def _diff_properties(run: "SelectLobster", desc: pd.DataFrame, plotc: list[int]) -> pd.DataFrame:
    """Per-atom values compared by --diff (see `DIFF_FAMILIES`), indexed by atom from 1."""
    ch = run.charges.set_index("atom")
    nan = pd.Series(np.nan, index=desc.index)

    def col(frame: pd.DataFrame, name: str) -> pd.Series:
        return frame[name].reindex(desc.index) if name in frame.columns else nan

    props = pd.DataFrame(index=desc.index)
    props["q_mull"] = col(desc, "q_mulliken / e")
    props["q_loew"] = col(desc, "q_loewdin / e")
    props["q_pdos_smear"] = col(ch, "charge_smearing")
    props["q_pdos"] = col(ch, "charge")
    props["magmom_smear"] = col(ch, "magmom_smearing")
    props["magmom"] = col(ch, "magmom")
    for shell in ("s", "p", "d"):
        props[f"magmom_{shell}"] = col(ch, f"magmom_{shell}_smearing")
    props["d_center"] = col(desc, "d_center / eV")
    props["d_electrons"] = col(desc, "d_electrons")
    props["d_center_cond"] = col(desc, "d_center_cond / eV")
    props["d_center_full"] = col(desc, "d_center_full / eV")
    props["valence"] = col(desc, "valence")
    props["ox"] = col(desc, "oxidation_score")
    props["n_contacts"] = col(desc, "n_contacts")
    props["icohp_sum"] = col(desc, "-icohp_sum / eV")
    props["icohp_mean"] = col(desc, "-icohp_mean / eV")
    props["icobi_sum"] = col(desc, "icobi_sum")
    props["icobi_mean"] = col(desc, "icobi_mean")
    props["valence_far"] = col(desc, "valence_far")
    spins = ["alpha"] if run.cohp_header.n_spin == 1 else ["alpha", "beta"]
    for k in plotc:
        centers = np.mean([run.per_atom_band_center_f(k, s) for s in spins], axis=0)
        props[f"bc{k}"] = pd.Series(centers - run.cohp_header.e_fermi, index=desc.index)
        centers_c = np.mean([run.per_atom_band_center_f(k, s, "conduction") for s in spins], axis=0)
        props[f"cc{k}"] = pd.Series(centers_c - run.cohp_header.e_fermi, index=desc.index)
        props[f"ne{k}"] = pd.Series(run.per_atom_electrons(k), index=desc.index)
    return props


def _write_xyz(path: Path, symbols, xyz, comment: str = "") -> None:
    """Write a plain XYZ file."""
    lines = [str(len(symbols)), comment]
    lines += [f"{s} {x:.6f} {y:.6f} {z:.6f}" for s, (x, y, z) in zip(symbols, xyz)]
    path.write_text("\n".join(lines) + "\n")


def _titled_xyz(folder: Path, source: str, key: str, comment: str) -> str:
    """Copy the XYZ file `source` of `folder` as ``jmol_<key>.xyz`` with `comment` as its title line.

    The Jmol window shows the file name and the title line of the structure it holds, so a copy
    per script lets the title bar say what the script shows (charges, ICOBI, oxidation score...).
    Returns the name of the copy, or `source` when it cannot be made.
    """
    try:
        lines = (folder / source).read_text().splitlines()
        if len(lines) < 3 or not lines[0].strip().isdigit():
            return source
        lines[1] = " ".join(str(comment).split())
        name = f"jmol_{key}.xyz"
        (folder / name).write_text("\n".join(lines) + "\n")
        return name
    except OSError:
        return source


@dataclass
class _RefContext:
    """What --diff computes once per reference: its run and the fragments."""

    label: str
    run: "SelectLobster"
    fragments: list
    frag_atoms: dict
    plotc: list
    plotc_atoms: dict
    table: pd.DataFrame
    n_specs: int
    pairs: dict
    set_name: object
    spec_name: object
    desc: "pd.DataFrame | None" = None
    props: "pd.DataFrame | None" = None


def _make_ref_context(ref_dir: Path, control: Path, structure: Path,
                      core_surface: Path | None, label: str | None = None,
                      translation=None, core_surface_of_product=None) -> _RefContext:
    """Run the pipeline on a reference folder and prepare what --diff compares."""
    label = label or ref_dir.name or "Ref"
    ref = _load_diff_run(ref_dir, control, structure, core_surface, label, is_reference=True,
                         translation=translation, core_surface_of_product=core_surface_of_product)
    fragments = [
        (k, s) for k, s in enumerate(ref.control.pdos_specs, start=1) if s.add_refs is not None
    ]
    frag_atoms: dict = {}  # resolved in the numbering of each system, see _diff_one
    plotc = _plotc_keys(ref)
    plotc_atoms: dict = {}
    n_specs = len(ref.control.analysis_specs)

    def set_name(k: int) -> str:
        return _safe_name(ref.control.pdos_specs[k - 1].legend or f"set{k}")

    def spec_name(k: int) -> str:
        return _safe_name(ref.control.analysis_specs[k].legend or f"cohp{k + 1}")

    desc = atom_descriptor_table(ref)
    return _RefContext(
        label=label, run=ref, fragments=fragments, frag_atoms=frag_atoms, plotc=plotc,
        plotc_atoms=plotc_atoms, table=_diff_atom_table(ref, plotc), n_specs=n_specs,
        pairs={k: _diff_pairs(ref, k, None) for k in range(n_specs)},
        set_name=set_name, spec_name=spec_name,
        desc=desc, props=_diff_properties(ref, desc, plotc),
    )


def _fmt_seconds(value: float) -> str:
    """``1 h 21 min 11 s`` style text of a duration in seconds, ``-`` for NaN."""
    if value is None or not np.isfinite(value):
        return "-"
    sign = "-" if value < 0 else ""
    value = abs(value)
    h, rest = divmod(value, 3600)
    m, sec = divmod(rest, 60)
    if h:
        return f"{sign}{int(h)} h {int(m):02d} min {sec:04.1f} s"
    if m:
        return f"{sign}{int(m)} min {sec:04.1f} s"
    return f"{sign}{sec:.2f} s"


def _print_diff_tables(tables: dict, label: str, ref_label: str) -> None:
    """Terminal summary of the tables of differences of one system.

    Full tables are in the window and in the ``diff_<system>_*.csv`` files; the
    terminal shows the settings, the times, the sizes, the changed lobsterin
    keywords and, for each property, the largest difference."""
    print()
    for line in _banner("Settings, times and files (system - reference)"):
        print(line)
    lob = tables["lobsterin"]
    if len(lob):
        print(" lobsterin keywords that differ")
        for _, r in lob.iterrows():
            print(f"   {r['keyword']:<22}{r['reference']}  ->  {r['system']}")
    else:
        print(" lobsterin: same keywords in both folders.")
    st = tables["settings"]
    print(f" {'quantity':<42}{'reference':>12}{'system':>12}{'delta':>12}")
    for _, r in st.iterrows():
        if np.isnan(r["reference"]) and np.isnan(r["system"]):
            continue
        mark = "" if abs(r["delta"]) < 1e-9 or np.isnan(r["delta"]) else "  *"
        print(f" {r['quantity'] + ' / ' + r['unit'] if r['unit'] else r['quantity']:<42}"
              f"{r['reference']:>12.4g}{r['system']:>12.4g}{r['delta']:>12.4g}{mark}")
    print()
    print(f" {'time':<34}{'reference':>19}{'system':>19}{'delta':>19}{'ratio':>8}")
    for _, r in tables["times"].iterrows():
        ratio = f"{r['ratio']:.2f}" if np.isfinite(r["ratio"]) else "-"
        print(f" {r['step']:<34}{_fmt_seconds(r['reference']):>19}{_fmt_seconds(r['system']):>19}"
              f"{_fmt_seconds(r['delta']):>19}{ratio:>8}")
    print()
    files = tables["files"]
    print(f" {'LOBSTER files (MB)':<34}{'reference':>12}{'system':>12}{'delta':>12}{'ratio':>8}")
    for _, r in files.head(8).iterrows():
        ratio = f"{r['ratio']:.2f}" if np.isfinite(r["ratio"]) else "-"
        print(f" {r['file']:<34}{r['reference']:>12.3f}{r['system']:>12.3f}{r['delta']:>+12.3f}{ratio:>8}")
    if len(files) > 8:
        print(f" ... {len(files) - 8} more files in diff_{_safe_name(label)}_files.csv")
    print()
    for line in _banner("Largest difference by property (system - reference)"):
        print(line)
    frame = tables["properties"]
    print(f" {'property':<46}{'unit':<11}{'atoms':>6}{'max |delta|':>13}{'atom':>8}{'rms':>10}{'> 1 %':>7}")
    for family, items in tables["families"].items():
        for key, name, unit in items:
            if f"{key}_d" not in frame.columns:
                continue
            d = frame[f"{key}_d"].to_numpy(dtype=float)
            ok = np.isfinite(d)
            if not ok.any():
                continue
            i = int(np.nanargmax(np.abs(d)))
            ref_values = frame[f"{key}_ref"].to_numpy(dtype=float)
            flagged = int(np.sum(ok & (np.abs(d) >= 1e-3) & (np.abs(d) > 0.01 * np.abs(ref_values))))
            mark = f"{color.RED}{flagged:>7}{color.OFF}" if flagged else f"{flagged:>7}"
            print(f" {family + ': ' + name:<46}{unit:<11}{int(ok.sum()):>6}{d[i]:>+13.4f}"
                  f"{frame['symbol'].iloc[i] + str(int(frame['atom'].iloc[i])):>8}"
                  f"{float(np.sqrt(np.mean(d[ok] ** 2))):>10.4f}{mark}")
    print(" '> 1 %': atoms whose difference exceeds 1 % of the reference value (and 0.001).")


def _diff_one(ctx: _RefContext, sys_dir: Path, label: str, tag: str, reaction,
              energies, control: Path, structure: Path, out: Path,
              collect: dict | None = None, map_file: Path | None = None, strict_map: bool = False,
              product_run: "SelectLobster | None" = None, light: bool = False) -> dict:
    """Compare one system with its reference and write its files; return its summary row.

    With `collect`, it also receives the tables of differences (``settings``,
    ``times``, ``files``, ``lobsterin``, ``atoms``, ``fragments``,
    ``bandcenters``, ``selections``, ``pairs``), the Jmol script items and
    the run itself, for the window.

    ``--reaction`` calls it once for each reactant, with the product as the system:
    `product_run` is the product, already loaded, `map_file` the atom map of this
    reactant, and `light` leaves out what has no meaning there (lobsterin keywords,
    times, file sizes, Jmol scripts of this pair).
    """
    ref, ref_label, fragments = ctx.run, ctx.label, ctx.fragments
    frag_atoms, plotc, plotc_atoms = ctx.frag_atoms, ctx.plotc, ctx.plotc_atoms
    ref_table, n_specs, ref_pairs = ctx.table, ctx.n_specs, ctx.pairs
    set_name, spec_name = ctx.set_name, ctx.spec_name
    # Same atoms as the reference: without a CoreSurfaceAtoms.dat of its own, the system uses the reference's.
    ref_cs = ref._core_surface_file or (ref.lobster_dir / "CoreSurfaceAtoms.dat")
    own_cs = (sys_dir / "CoreSurfaceAtoms.dat").exists() or sys_dir.suffix == ".zip"
    run = product_run or _load_diff_run(
        sys_dir, control, Path(structure),
        Path(ref_cs) if not own_cs and Path(ref_cs).exists() else None, label)
    if map_file is None:
        map_file = next(
            (f for f in (sys_dir / f"atommap_{ref_label}.dat", sys_dir / _ATOMMAP_NAME) if f.exists()),
            None,
        )
    mapping = read_atom_map(map_file, ref.structure.symbols, run.structure.symbols,
                            unlisted_by_number=not strict_map)
    to_ref = {s + 1: int(r) for s, r in enumerate(mapping) if r}
    to_sys = {r: s for s, r in to_ref.items()}
    sys_table = _diff_atom_table(run, plotc)
    n_sys = run.structure.n_atoms
    # The sets of the control file use the numbering of the system.
    all_specs = run.control.pdos_specs
    frag_atoms = {
        k: all_specs[k - 1].atom_indices(run.core_surface, all_specs, run.structure.symbols)
        for k, _ in fragments
    }
    plotc_atoms = {
        k: all_specs[k - 1].atom_indices(run.core_surface, all_specs, run.structure.symbols)
        for k in plotc
    }
    unmapped = [s for s in range(1, n_sys + 1) if s not in to_ref]
    missing_ref = [r for r in range(1, ref.structure.n_atoms + 1) if r not in to_sys]

    print()
    for line in _banner(f"Difference: {label} - {ref_label}", char="="):
        print(line)
    print(f" Matched atoms: {len(to_ref)} of {n_sys} in the system, "
          f"{len(to_ref)} of {ref.structure.n_atoms} in the reference.")
    if unmapped:
        shown = ", ".join(f"{s}({run.structure.symbols[s - 1]})" for s in unmapped[:12])
        print(f" Without counterpart in the reference: {shown}"
              f"{' ...' if len(unmapped) > 12 else ''}")
    if missing_ref:
        shown = ", ".join(f"{r}({ref.structure.symbols[r - 1]})" for r in missing_ref[:12])
        print(f" Reference atoms absent from the system: {shown}"
              f"{' ...' if len(missing_ref) > 12 else ''}")
    hr, hs = ref.cohp_header, run.cohp_header
    for what, a, b in (
        ("number of spins", hr.n_spin, hs.n_spin),
        ("number of energy points", hr.n_bands, hs.n_bands),
        ("energy step", round(hr.delta_e, 6), round(hs.delta_e, 6)),
        ("decimal places", hr.decimal_places, hs.decimal_places),
    ):
        if a != b:
            print(f"{color.RED} Warning: {what} differs ({a} in the reference, {b} in "
                  f"the system); the differences may not be comparable.{color.OFF}")

    # per-atom table (system numbering), differences on matched atoms
    cols = [c for c in sys_table.columns if c != "symbol"]
    atoms = pd.DataFrame({"atom_sys": sys_table.index, "atom_ref": 0,
                          "symbol": sys_table["symbol"].to_numpy()})
    atoms["atom_ref"] = [to_ref.get(int(s), 0) for s in atoms["atom_sys"]]
    for c in cols:
        values = []
        for s, r in zip(atoms["atom_sys"], atoms["atom_ref"]):
            values.append(sys_table.at[int(s), c] - ref_table.at[int(r), c] if r else np.nan)
        atoms[f"d_{c}"] = values
    _write_dat(atoms, out / f"diff_{tag}_atoms.dat")

    row: dict = {"system": label, "n_atoms": n_sys, "n_unmatched": len(unmapped)}
    bc_rows: list[dict] = []
    sel_rows: list[dict] = []

    def frag_delta(atoms_sys: np.ndarray, col: str, mean: bool) -> tuple[int, float, float]:
        pairs = [(to_ref[int(a)], int(a)) for a in atoms_sys if int(a) in to_ref]
        if not pairs:
            return 0, float("nan"), float("nan")
        a = np.array([ref_table.at[r, col] for r, _ in pairs])
        b = np.array([sys_table.at[s, col] for _, s in pairs])
        f = np.nanmean if mean else np.nansum
        return len(pairs), float(f(a)), float(f(b))

    if fragments:
        print()
        print(" Fragments (sum over matched atoms, system - reference)")
        print(f" {'fragment':<22}{'atoms':>6}{'dQ Mull':>10}{'dQ Loew':>10}"
              f"{'dQ pDOS':>10}{'dMagmom':>10}")
        for k, spec in fragments:
            name = set_name(k)
            n, *_ = frag_delta(frag_atoms[k], "q_pdos", False)
            vals = {}
            for col, key in (("q_mull", "dQ_mull"), ("q_loew", "dQ_loew"),
                             ("q_pdos", "dQ_pdos"), ("magmom", "dMagmom")):
                _, a, b = frag_delta(frag_atoms[k], col, False)
                vals[key] = b - a
                row[f"{key}_{name}"] = b - a
            print(f" {name:<22}{n:>6}{vals['dQ_mull']:>10.2f}{vals['dQ_loew']:>10.2f}"
                  f"{vals['dQ_pdos']:>10.2f}{vals['dMagmom']:>10.2f}")
    if plotc:
        print()
        print(" Band centers relative to E_F (mean over matched atoms, eV)")
        print(f" {'set':<22}{'atoms':>6}{'reference':>11}{'system':>10}{'delta':>9}")
        for k in plotc:
            n, a, b = frag_delta(plotc_atoms[k], f"bc{k}", True)
            row[f"dBC_{set_name(k)}"] = b - a
            _, ac, bcn = frag_delta(plotc_atoms[k], f"cc{k}", True)
            _, an, bn = frag_delta(plotc_atoms[k], f"ne{k}", True)
            bc_rows.append({"k": k, "set": set_name(k), "atoms": n, "reference": a, "system": b, "delta": b - a,
                            "reference_c": ac, "system_c": bcn, "delta_c": bcn - ac,
                            "reference_n": an, "system_n": bn, "delta_n": bn - an})
            print(f" {set_name(k):<22}{n:>6}{a:>11.2f}{b:>10.2f}{b - a:>+9.2f}"
                  f"   conduction {ac:>8.2f}{bcn:>8.2f}{bcn - ac:>+8.2f}")

    # pairs
    pair_rows = []
    contact_rows: list[dict] = []   # in the numbering of the system, for --reaction
    ref_sym, sys_sym = ref.structure.symbols, run.structure.symbols
    if n_specs:
        print()
        print(" Contacts (-ICOHP / eV, bonding positive; system - reference)")
        print(f" {'selection':<24}{'common':>7}{'delta sum':>11}{'delta/pair':>11}"
              f"{'new':>5}{'sum new':>9}{'lost':>6}{'sum lost':>10}")
    for k in range(n_specs):
        sys_pairs = _diff_pairs(run, k, to_ref)
        ref_k = ref_pairs[k]
        common = [key for key in ref_k if key in sys_pairs]
        new = [key for key in sys_pairs if key not in ref_k]
        lost = [key for key in ref_k if key not in sys_pairs]
        d_sum = sum(sys_pairs[c][1] - ref_k[c][1] for c in common)
        s_new = sum(sys_pairs[c][1] for c in new)
        s_lost = sum(ref_k[c][1] for c in lost)
        name = spec_name(k)
        sel_rows.append({
            "k": k, "selection": name, "common": len(common), "d_icohp": d_sum,
            "d_icohp_pair": d_sum / len(common) if common else np.nan,
            "d_icobi": float(np.nansum([sys_pairs[c][2] - ref_k[c][2] for c in common])),
            "new": len(new), "icohp_new": s_new,
            "lost": len(lost), "icohp_lost": s_lost})
        row[f"dICOHP_common_{name}"] = d_sum
        row[f"ICOHP_new_{name}"] = s_new
        row[f"ICOHP_lost_{name}"] = s_lost
        per_pair = d_sum / len(common) if common else float("nan")
        print(f" {name:<24}{len(common):>7}{d_sum:>11.3f}{per_pair:>11.3f}"
              f"{len(new):>5}{s_new:>9.3f}{len(lost):>6}{s_lost:>10.3f}")
        for c in common:
            contact_rows.append({
                "k": k, "selection": name, "status": "common", "rank": c[2], "reactant": ref_label,
                "atom1": f"{sys_sym[to_sys[c[0]] - 1]}{to_sys[c[0]]}", "atom2": f"{sys_sym[to_sys[c[1]] - 1]}{to_sys[c[1]]}",
                "key": (min(to_sys[c[0]], to_sys[c[1]]), max(to_sys[c[0]], to_sys[c[1]]), c[2]),
                "dist_ref": ref_k[c][0], "dist_sys": sys_pairs[c][0],
                "icohp_ref": ref_k[c][1], "icohp_sys": sys_pairs[c][1],
                "icobi_ref": ref_k[c][2], "icobi_sys": sys_pairs[c][2]})
            pair_rows.append((name, c[0], c[1], ref_k[c][0], sys_pairs[c][0],
                              ref_k[c][1], sys_pairs[c][1], sys_pairs[c][1] - ref_k[c][1],
                              ref_k[c][2], sys_pairs[c][2], sys_pairs[c][2] - ref_k[c][2]))
        for c in new:
            contact_rows.append({
                "k": k, "selection": name, "status": "new", "rank": c[3], "reactant": ref_label,
                "atom1": f"{sys_sym[c[1] - 1]}{c[1]}", "atom2": f"{sys_sym[c[2] - 1]}{c[2]}",
                "key": (c[1], c[2], c[3]),
                "dist_ref": np.nan, "dist_sys": sys_pairs[c][0], "icohp_ref": np.nan, "icohp_sys": sys_pairs[c][1],
                "icobi_ref": np.nan, "icobi_sys": sys_pairs[c][2]})
            pair_rows.append((name, c[1], c[2], np.nan, sys_pairs[c][0],
                              np.nan, sys_pairs[c][1], np.nan, np.nan, sys_pairs[c][2], np.nan))
        for c in lost:
            contact_rows.append({
                "k": k, "selection": name, "status": "lost", "rank": c[2], "reactant": ref_label,
                "atom1": f"{ref_sym[c[0] - 1]}{c[0]}", "atom2": f"{ref_sym[c[1] - 1]}{c[1]}",
                "key": (c[0], c[1], c[2]),
                "dist_ref": ref_k[c][0], "dist_sys": np.nan, "icohp_ref": ref_k[c][1], "icohp_sys": np.nan,
                "icobi_ref": ref_k[c][2], "icobi_sys": np.nan})
            pair_rows.append((name, c[0], c[1], ref_k[c][0], np.nan,
                              ref_k[c][1], np.nan, np.nan, ref_k[c][2], np.nan, np.nan))
    pair_frame = pd.DataFrame(pair_rows, columns=[
        "selection", "atom1", "atom2", "dist_ref", "dist_sys",
        "-ICOHP_ref", "-ICOHP_sys", "delta", "ICOBI_ref", "ICOBI_sys", "delta_ICOBI"])
    if pair_rows:
        _write_dat(pair_frame, out / f"diff_{tag}_pairs.dat")

    # files and commands for Jmol, in the order of the system's atoms
    if not light:
        print()
        for line in _banner("jMol coupling (differences, system - reference)"):
            print(line)
    jmol_items = [("Mulliken charge difference", f"dCHARGESM_{tag}.dat", "d_q_mull"),
                  ("Loewdin charge difference", f"dCHARGESL_{tag}.dat", "d_q_loew"),
                  ("Magnetic moment difference", f"dMAGMOM_{tag}.dat", "d_magmom")]
    for k in plotc:
        jmol_items.append((f"Band center difference ({set_name(k)})",
                           f"dBC{k:03d}_{tag}.dat", f"d_bc{k}"))
    structure_copy = f"{tag}.xyz"
    if light:
        jmol_items = []
    else:
        _write_xyz(out / structure_copy, run.structure.symbols, run.structure.xyz, f"{label} ({sys_dir})")
    spt_items: list[dict] = []
    for title, fname, col in jmol_items:
        values = atoms[col].to_numpy(dtype=float)
        if col.startswith("d_bc"):
            keep = set(int(a) for a in plotc_atoms[int(col[4:])] if int(a) in to_ref)
            values = np.where(atoms["atom_sys"].isin(keep), values, np.nan)
        if np.isnan(values).all():
            continue
        (out / fname).write_text(
            "\n".join(f"{0.0 if np.isnan(v) else v:.6f}" for v in values) + "\n"
        )
        bound = _symmetric_range(values)
        section = _jmol_section(title, fname, bound, -bound)
        for text in section:
            print(text)
        print()
        shown = _titled_xyz(out, structure_copy, Path(fname).stem, f"{title}, {label} ({sys_dir})")
        lines = [f'load "{shown}";']
        lines += [t.strip() for t in section if t.strip() and not t.strip().startswith("-")]
        lines[1] = "# " + lines[1]
        spt_name = "jmol_" + Path(fname).stem + ".spt"
        (out / spt_name).write_text("\n".join(lines) + "\n")
        spt_items.append({"key": Path(fname).stem, "title": f"{title}, {label}", "file": spt_name,
                          "text": "\n".join(lines) + "\n"})
    if spt_items:
        print(f" Scripts for Jmol: cd {out}; jmol -s {spt_items[0]['file']}")

    # tables of differences by property, times, sizes and lobsterin
    sys_desc = atom_descriptor_table(run)
    sys_props = _diff_properties(run, sys_desc, plotc)
    mapped = np.array([to_ref.get(int(s), 0) for s in sys_props.index])
    frame = pd.DataFrame({"atom": sys_props.index.to_numpy(),
                          "symbol": list(run.structure.symbols), "atom_ref": mapped})
    ref_props = ctx.props
    families = {name: list(items) for name, items in DIFF_FAMILIES.items()}
    for k in plotc:
        families["Band centers"].append((f"bc{k}", f"Band center, {set_name(k)}", "eV vs E_F"))
        families["Band centers"].append((f"cc{k}", f"Conduction band center, {set_name(k)}", "eV vs E_F"))
        families["Band centers"].append((f"ne{k}", f"Electrons per atom, {set_name(k)}", "e"))
    for items in families.values():
        for key, _, _ in items:
            if key not in sys_props.columns:
                continue
            ref_values = np.array([ref_props.at[r, key] if r else np.nan for r in mapped], dtype=float)
            sys_values = sys_props[key].to_numpy(dtype=float)
            if key[:2] in ("bc", "cc", "ne") and key[2:].isdigit():
                keep = np.isin(frame["atom"].to_numpy(), plotc_atoms[int(key[2:])])
                ref_values = np.where(keep, ref_values, np.nan)
                sys_values = np.where(keep, sys_values, np.nan)
            frame[f"{key}_ref"] = ref_values
            frame[f"{key}_sys"] = sys_values
            frame[f"{key}_d"] = sys_values - ref_values
    frame.to_csv(out / f"diff_{tag}_properties.csv", index=False)

    frag_rows = []
    for k, _ in fragments:
        atoms_k = [int(a) for a in frag_atoms[k] if int(a) in to_ref]
        entry = {"fragment": set_name(k), "atoms": len(atoms_k)}
        for key in ("q_mull", "q_loew", "q_pdos_smear", "q_pdos", "magmom_smear", "magmom"):
            a = float(np.nansum([ref_props.at[to_ref[i], key] for i in atoms_k])) if atoms_k else np.nan
            b = float(np.nansum([sys_props.at[i, key] for i in atoms_k])) if atoms_k else np.nan
            entry[f"{key}_ref"], entry[f"{key}_sys"], entry[f"{key}_d"] = a, b, b - a
        frag_rows.append(entry)

    empty = pd.DataFrame()
    tables = {
        "settings": _settings_frame(ref, run),
        "times": empty if light else _times_frame(ref, run),
        "files": empty if light else _files_frame(ref, run),
        "lobsterin": empty if light else diff_lobsterin(ref.lobster_dir, run.lobster_dir),
        "properties": frame, "families": families, "fragments": pd.DataFrame(frag_rows),
        "bandcenters": pd.DataFrame(bc_rows), "selections": pd.DataFrame(sel_rows),
        "pairs": pair_frame,
    }
    for name in ("settings", "times", "files", "lobsterin", "fragments", "bandcenters",
                 "selections", "pairs"):
        if len(tables[name]):
            tables[name].to_csv(out / f"diff_{tag}_{name}.csv", index=False)
    if not light:
        _print_diff_tables(tables, label, ref_label)
    if collect is not None:
        collect.update({"label": label, "tag": tag, "reference": ref_label, "run": run,
                        "tables": tables, "jmol_items": spt_items, "dir": sys_dir,
                        "n_matched": len(to_ref), "n_unmatched": len(unmapped),
                        "atoms": atoms, "contacts": pd.DataFrame(contact_rows),
                        "to_ref": to_ref, "ctx": ctx})

    # adsorption energy
    if energies is not None:
        if reaction is None:
            print(f" No reaction for {label} in the reactions file.")
        else:
            ads = adsorption_energy(run.lobster_dir / "OUTCAR", reaction, energies)
            row["E_ads_total_kcal.mol-1"] = ads["e_total_kcal"]
            row["E_ads_per_ligand_kcal.mol-1"] = ads["e_per_ligand_kcal"]
            row["n_ligands"] = ads["n_ligands"]
            print(f" Adsorption energy: {ads['e_total_kcal']:9.2f} kcal.mol-1 in total, "
                  f"{ads['e_per_ligand_kcal']:9.2f} kcal.mol-1 per ligand "
                  f"({ads['n_ligands']:g} ligand{'s' if ads['n_ligands'] != 1 else ''}).")
            for text in ads["warnings"]:
                print(f"{color.RED} Warning: {text}.{color.OFF}")
    row["reference"] = ref_label
    return row


def _energy_only_row(sys_dir: Path, label: str, reaction, energies) -> dict:
    """Summary row of a system whose substrate has no LOBSTER folder: energy only."""
    print()
    for line in _banner(f"Adsorption energy: {label}", char="="):
        print(line)
    run_dir = sys_dir
    ads = adsorption_energy(run_dir / "OUTCAR", reaction, energies)
    print(f" Adsorption energy: {ads['e_total_kcal']:9.2f} kcal.mol-1 in total, "
          f"{ads['e_per_ligand_kcal']:9.2f} kcal.mol-1 per ligand.")
    for text in ads["warnings"]:
        print(f"{color.RED} Warning: {text}.{color.OFF}")
    return {"system": label, "E_ads_total_kcal.mol-1": ads["e_total_kcal"],
            "E_ads_per_ligand_kcal.mol-1": ads["e_per_ligand_kcal"],
            "n_ligands": ads["n_ligands"]}


def run_diff(
    targets: list[str | Path],
    control: str | Path = "selectLOBSTER.in",
    structure: str | Path = "CONTCAR",
    core_surface: str | Path | None = None,
    reactions_file: str | Path | None = None,
    output_dir: str | Path | None = None,
    results: dict | None = None,
) -> int:
    """Compare systems with their reference.

    Two ways to call it. With a single target that is a file, it is a
    ``reactions.in`` file: the first word of each reaction line is the
    folder of a system and the first term of the reaction is its substrate,
    the reference for that system, found through the folder of its OUTCAR.
    With several targets, the first folder is the reference of all the
    others, and `reactions_file` optionally gives the reactions.

    The control file is written once, with the atom numbers of the
    reference. `atommap.dat` in a system folder, or `atommap_<reference>.dat`
    when a system has several references, matches its atoms with the
    reference. Differences are system minus reference, on matched atoms.
    Files go to the subfolder ``diff`` of `output_dir` (the current directory
    by default).

    Written files, with ``<label>`` the name of the system folder (followed
    by ``_vs_<reference>`` if the same folder is compared with several
    references): ``diff_<label>_atoms.dat`` and ``diff_<label>_pairs.dat``,
    ``dCHARGESM_<label>.dat``, ``dCHARGESL_<label>.dat``,
    ``dMAGMOM_<label>.dat`` and ``dBC<k>_<label>.dat`` (one value per atom
    of the system, in its own order, 0 for atoms without counterpart, for
    Jmol), and ``diff_summary.csv`` (one row per comparison).

    Parameters
    ----------
    targets : list of str or Path
        A ``reactions.in`` file, or a reference folder followed by system
        folders.
    control : str or Path, default "selectLOBSTER.in"
        Control file, looked for in the current directory, then in the
        first reference folder.
    structure : str or Path, default "CONTCAR"
        Structure file name inside each folder.
    core_surface : str or Path, optional
        Core/surface file of the references.
    reactions_file : str or Path, optional
        ``reactions.in`` for the adsorption energies when `targets` are
        folders; by default the one of the current directory, if any.
    output_dir : str or Path, optional
        Folder that receives the subfolder ``diff``; the current directory by default.
    results : dict, optional
        Filled with what the window shows: ``out`` (the diff folder),
        ``reference`` (the `_RefContext` of the first reference) and
        ``systems`` (one dict per compared system: its tables of differences,
        its Jmol script items and its run).

    Returns
    -------
    int
        0 on success, 1 on a reported error.
    """
    out = (Path(output_dir) if output_dir is not None else Path.cwd()) / "diff"
    try:
        targets = [Path(t) for t in targets]
        energies = None
        jobs = []   # (system folder, reference folder or None, reaction or None)
        if len(targets) == 1 and targets[0].is_file():
            energies = read_reactions(targets[0])
            for label, reaction, _ in energies.reactions:
                substrate = energies.species[reaction[0][1]]
                try:
                    float(substrate)
                    ref_dir = None
                except ValueError:
                    ref_dir = (energies.base / substrate).parent
                jobs.append((energies.base / label, ref_dir, reaction))
        else:
            if len(targets) < 2:
                raise ValueError("--diff needs a reactions file, or a reference folder "
                                 "and at least one system folder")
            if reactions_file is None and Path("reactions.in").exists():
                reactions_file = Path("reactions.in")
            if reactions_file is not None:
                energies = read_reactions(reactions_file)
            for sys_dir in targets[1:]:
                reaction = None
                if energies is not None:
                    reaction = next(
                        (r for lab, r, _ in energies.reactions if lab == sys_dir.name), None
                    )
                jobs.append((sys_dir, targets[0], reaction))
        if not jobs:
            raise ValueError("no system to compare")

        # The calculations must be complete, before anything is written.
        unusable = []
        seen: set[Path] = set()
        for sys_dir, ref_dir, _ in jobs:
            if ref_dir is None:
                continue
            for folder in (ref_dir, sys_dir):
                if folder.resolve() not in seen:
                    seen.add(folder.resolve())
                    unusable += [f"{folder}: {text}" for text in check_lobster_complete(folder, structure)]
        if unusable:
            print(f"{color.RED}Incomplete calculations, nothing was written:{color.OFF}")
            for text in unusable:
                print(f"  {text}")
            return 1

        # Only the control file of the reference is used, for all the systems: the
        # selectLOBSTER.in of the other folders are neither read nor changed.
        first_ref = next((j[1] for j in jobs if j[1] is not None), None)
        control = Path(control)
        if first_ref is not None and (first_ref / control).exists():
            control = first_ref / control
        elif not control.exists():
            raise ValueError(f"control file {control} not found in the reference folder or here")
        control = control.resolve()
        others = [j[0] for j in jobs if j[1] is not None and (j[0] / control.name).exists()
                  and (j[0] / control.name).resolve() != control]
        if others:
            print(f"Note: the {control.name} of the reference is used for every system; "
                  f"the one of {', '.join(d.name for d in others)} is ignored.")
        out.mkdir(parents=True, exist_ok=True)

        counts: dict[str, int] = {}
        for sys_dir, _, _ in jobs:
            counts[sys_dir.name] = counts.get(sys_dir.name, 0) + 1
        contexts: dict[Path, _RefContext] = {}
        summary_rows = []
        for sys_dir, ref_dir, reaction in jobs:
            label = sys_dir.name or str(sys_dir)
            if ref_dir is None:
                summary_rows.append(_energy_only_row(sys_dir, label, reaction, energies))
                continue
            key = ref_dir.resolve()
            if key not in contexts:
                contexts[key] = _make_ref_context(ref_dir, control, Path(structure), core_surface)
            ctx = contexts[key]
            tag = _safe_name(label)
            if counts[sys_dir.name] > 1:
                tag += "_vs_" + _safe_name(ctx.label)
            collected: dict = {}
            summary_rows.append(
                _diff_one(ctx, sys_dir, label, tag, reaction, energies, control,
                          Path(structure), out, collected)
            )
            if results is not None:
                results.setdefault("systems", []).append(collected)
                results.setdefault("reference", ctx)

        pd.DataFrame(summary_rows).to_csv(out / "diff_summary.csv", index=False)
        if results is not None:
            results["out"] = out
            results["summary"] = pd.DataFrame(summary_rows)
        print()
        print(f"Files written to {out}: diff_summary.csv and, for each system, the "
              f"diff_<system>_*.csv tables, diff_<system>_atoms.dat, diff_<system>_pairs.dat, "
              f"the d*_<system>.dat files, the structure <system>.xyz and the jmol_*.spt scripts.")
    except (OSError, ValueError, ImportError, zipfile.BadZipFile) as exc:
        print(f"error: {exc}")
        return 1
    return 0


# ---------------------------------------------------------------------------
# --reaction: reactants -> product, energy balance and differences product - reactants
# ---------------------------------------------------------------------------

REACTION_FILE_NAME = "lobster-reaction.in"
REACTION_DIR_NAME = "reaction"


@dataclass
class ReactionFile:
    """Content of a ``lobster-reaction.in`` file.

    Attributes
    ----------
    species : dict
        Name of a species mapped to its LOBSTER folder, as written in the file
        (relative to the file).
    reactions : list of tuple
        ``(reactants, products, text, line)`` for each reaction; `reactants` and
        `products` are lists of ``(coefficient, species)``.
    base : pathlib.Path
        Directory of the file: relative folders, the atom maps and the control file
        are looked for there.
    maps : dict
        Lines ``map <species> <product atoms> <atoms of the species>`` of the file,
        grouped by species: the atom maps written in the reaction file itself.
    labels : dict
        Display names given between double quotes after the folder of a species
        (``Ads  folder  "Ethanoate* + H*"``); the equation is shown with them.
    broken_limits : dict
        Distances (A) beyond which a broken contact is not drawn in the Jmol scripts of the
        bonds, from the lines ``broken_distance_<kind>`` (kinds in `BROKEN_DISTANCES`:
        ``covalent``, ``metalloid``, ``metal_ligand``, ``metal``); a missing kind keeps its default.
    """

    species: dict[str, str]
    reactions: list[tuple[list[tuple[float, str]], list[tuple[float, str]], str, int]]
    base: Path
    maps: dict[str, list[str]] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=dict)
    broken_limits: dict[str, float] = field(default_factory=dict)


def _parse_reaction_side(text: str, species: dict[str, str]) -> list[tuple[float, str]]:
    """Terms of one side of a reaction: ``Ru13 + 2 Acid`` gives ``[(1, 'Ru13'), (2, 'Acid')]``."""
    terms: list[tuple[float, str]] = []
    for piece in text.split("+"):
        term = piece.strip()
        if not term:
            raise ValueError(f"empty term in {text!r}")
        if term in species:
            terms.append((1.0, term))
            continue
        m = re.fullmatch(r"(\d+(?:\.\d+)?|\.\d+)\s*\*?\s*(\S.*)", term)
        if m is None or m.group(2).strip() not in species:
            raise ValueError(f"unknown species {term!r}; declare it as 'name  folder'")
        terms.append((float(m.group(1)), m.group(2).strip()))
    return terms


def read_reaction_file(path: str | Path) -> ReactionFile:
    """Read ``lobster-reaction.in``.

    A line with two words declares a species, ``name  folder``: a LOBSTER
    calculation whose OUTCAR gives the energy. A third item between double quotes
    is a name for the display, ``Ads  folder  "Ethanoate* + H*"``; the short name
    is still the one of the reactions, the maps and the files. A line with ``->`` is a
    reaction, ``Ru13 + Acid -> Ads``; coefficients are written before the name
    (``2 Acid``). The first product is the one that is analysed, and each reactant
    is compared with it. Comments start with ``!`` or ``#``. A line
    ``map Acid 14-21 ; 1-8`` gives the atom map of a reactant (atoms of the product,
    then atoms of the reactant, ``-`` for none), in place of ``atommap_Acid.dat``.
    The lines ``broken_distance_covalent 2.0``, ``broken_distance_metalloid 2.8``,
    ``broken_distance_metal_ligand 3.0`` and ``broken_distance_metal 3.5`` (A) set how far
    apart the atoms of a broken contact may be in the product for it to be drawn in the
    Jmol scripts of the bonds, by kind of contact.

    Raises
    ------
    ValueError
        If a line is malformed or a species is not declared.
    """
    path = Path(path)
    species: dict[str, str] = {}
    labels: dict[str, str] = {}
    maps: dict[str, list[str]] = {}
    map_lines: list[tuple[str, int]] = []
    pending: list[tuple[str, int]] = []
    limits: dict[str, float] = {}
    for number, raw in enumerate(_read_lines(path), start=1):
        line = _strip_comment(raw)
        if not line:
            continue
        head = line.split()
        if head[0].lower().startswith("broken_distance_"):
            kind = head[0].lower()[len("broken_distance_"):]
            if kind not in BROKEN_DISTANCES:
                raise ValueError(f"{path.name}, line {number}: unknown keyword {head[0]!r}; expected "
                                 + ", ".join("broken_distance_" + k for k in BROKEN_DISTANCES))
            try:
                value = float(head[1])
                if len(head) != 2 or value <= 0:
                    raise ValueError
            except (ValueError, IndexError):
                raise ValueError(f"{path.name}, line {number}: expected '{head[0].lower()}  distance in A' "
                                 f"(a positive number), got {line!r}") from None
            limits[kind] = value
            continue
        if line.split()[0].lower() == "map":
            if len(line.split(None, 2)) < 3 or len(_split_map_columns(line.split(None, 2)[2])) != 2:
                raise ValueError(f"{path.name}, line {number}: expected 'map  species  "
                                 f"product-atoms ; species-atoms', got {line!r}")
            map_lines.append((line, number))
            continue
        if "->" in line or "=>" in line or "\u2192" in line:
            pending.append((line, number))
            continue
        quoted = re.fullmatch(r'(\S+)\s+(\S+)\s+"([^"]*)"', line)
        tokens = [quoted.group(1), quoted.group(2)] if quoted else line.split()
        if len(tokens) != 2:
            raise ValueError(f"{path.name}, line {number}: expected 'name  folder' "
                             f"or a reaction with '->', got {line!r}")
        if quoted and quoted.group(3).strip():
            labels[tokens[0]] = quoted.group(3).strip()
        try:
            float(tokens[1])
        except ValueError:
            pass
        else:
            raise ValueError(f"{path.name}, line {number}: {tokens[0]} must be a LOBSTER folder, "
                             "not an energy: the analysis needs the calculation")
        species[tokens[0]] = tokens[1]
    for line, number in map_lines:
        _, name, columns = line.split(None, 2)
        if name not in species:
            raise ValueError(f"{path.name}, line {number}: unknown species {name!r} in a map line")
        maps.setdefault(name, []).append("  ".join(_split_map_columns(columns)))
    reactions = []
    for line, number in pending:
        left, right = re.split(r"->|=>|\u2192", line, maxsplit=1)
        try:
            reactions.append((_parse_reaction_side(left, species), _parse_reaction_side(right, species),
                              line, number))
        except ValueError as exc:
            raise ValueError(f"{path.name}, line {number}: {exc}") from exc
    return ReactionFile(species=species, reactions=reactions, base=path.parent.absolute(), maps=maps, labels=labels,
                        broken_limits=limits)


def _species_folder(spec: ReactionFile, name: str) -> Path:
    """LOBSTER folder of a species."""
    return spec.base / spec.species[name]


def integration_diagnostic(run: "SelectLobster", name: str) -> dict:
    """One-line check of the pDOS integration of a calculation, for the reaction tab.

    Returns
    -------
    dict
        ``species``, ``mode`` (``auto``, ``lobster`` or ``value``), ``offset`` (eV),
        ``n_electrons`` (integrated pDOS with the offset), ``n_vasp`` (electrons of
        the OUTCAR, NaN without it), ``deviation`` (percent), ``mae`` (mean absolute
        difference between the pDOS populations and the Mulliken populations of
        LOBSTER, NaN when the offset was not optimised), ``spilling`` (absolute
        charge spilling of LOBSTER in percent, NaN if unknown) and ``status``
        (``ok`` or the list of what to check).
    """
    total = run.pdos_profiles["total"].attrs["band_metrics"]
    polarized = run.cohp_header.n_spin == 2
    n_int = total["alpha"]["integrated_dos_smearing"] + (total["beta"]["integrated_dos_smearing"] if polarized else 0.0)
    n_vasp = float(run.outcar_electron_count[0]) if run.outcar_electron_count is not None else float("nan")
    deviation = 100.0 * (n_int - n_vasp) / n_vasp if n_vasp == n_vasp and n_vasp else float("nan")
    g = run.gaussian_opt if isinstance(run.gaussian_opt, dict) and "x" in run.gaussian_opt else None
    spilling = read_lobster_spilling(run.lobster_dir)
    spill = float(spilling[0][1]) if spilling else float("nan")
    notes = []
    if run.gaussian_mode == "auto" and g is None:
        notes.append("offset not optimised")
    if g is not None and not g.get("converged", True):
        notes.append("offset without plateau")
    if deviation == deviation and abs(deviation) > 1.0:
        notes.append("electrons %+.1f %% from VASP" % deviation)
    if spill == spill and spill > 1.5:
        notes.append("LOBSTER charge spilling %.1f %% (above 1.5 %%, projection quality)" % spill)
    return {"species": name, "mode": run.gaussian_mode, "offset": float(run.control.gaussian_width),
            "n_electrons": float(n_int), "n_vasp": n_vasp, "deviation": deviation,
            "mae": float(g["mae"]) if g is not None and g.get("mae") is not None else float("nan"),
            "spilling": spill, "status": "ok" if not notes else "; ".join(notes)}


def _relative_folder(folder: Path, base: Path) -> str:
    """Folder written relative to the reaction file, ``./LOBSTER-Ads``; absolute if it is far away."""
    try:
        rel = os.path.relpath(folder, base)
    except ValueError:
        return str(folder)
    if rel.startswith(".."):
        return rel if rel.count("..") <= 2 else str(folder)
    return "./" + rel


def reaction_energy(spec: ReactionFile, reactants: list[tuple[float, str]],
                    products: list[tuple[float, str]]) -> dict:
    """Energy balance of a reaction: products minus reactants.

    Returns
    -------
    dict
        ``table`` (DataFrame: species, role, coefficient, folder, energy / eV),
        ``e_ev`` and ``e_kcal`` (kcal.mol-1), ``warnings`` (ENCUT or GGA that differ
        among the OUTCARs) and ``equation``.
    """
    rows = []
    encuts: set = set()
    ggas: set = set()
    total = 0.0
    for role, terms, sign in (("reactant", reactants, -1.0), ("product", products, +1.0)):
        for coef, name in terms:
            folder = _species_folder(spec, name)
            energy, encut, gga = read_outcar_energy(_find_lobster_file(folder, "OUTCAR"))
            source = _relative_folder(folder, spec.base)
            if encut is not None:
                encuts.add(encut)
            if gga is not None:
                ggas.add(gga)
            total += sign * coef * energy
            rows.append({"species": spec.labels.get(name, name), "role": role, "coefficient": coef,
                         "energy": energy, "source": source})
    warnings_out = []
    if len(encuts) > 1:
        warnings_out.append(f"ENCUT differs among the OUTCARs involved: {sorted(encuts)}")
    if len(ggas) > 1:
        warnings_out.append(f"GGA differs among the OUTCARs involved: {sorted(ggas)}")

    def side(terms: list[tuple[float, str]]) -> str:
        return " + ".join((f"{c:g} " if c != 1 else "") + spec.labels.get(n, n) for c, n in terms)

    return {"table": pd.DataFrame(rows), "e_ev": total, "e_kcal": ev_to_kcal_per_mol(total),
            "warnings": warnings_out, "equation": f"{side(reactants)} -> {side(products)}"}


_REACTION_KEYS = [("q_mull", "Mulliken, LOBSTER", "e"), ("q_loew", "Loewdin, LOBSTER", "e"),
                  ("q_pdos_smear", "pDOS, with smearing", "e"),
                  ("magmom_smear", "Magnetic moment, with smearing", "muB")]


def _set_title(run: "SelectLobster", k: int) -> str:
    """Legend of the pDOS set `k` of the control file, or ``set k``."""
    return run.control.pdos_specs[k - 1].legend or f"set {k}"


def _fragment_owner(prun: "SelectLobster", to_product: dict | None = None) -> tuple[list[str], dict[int, int], str]:
    """Fragments of the product used by the bonding tables.

    The fragments are the ``PDOSADD`` lines of the control file of the product. When the
    product has none, they are the reactants: each atom of the product goes to the
    reactant whose atom map points to it, and the atoms that no map reaches stay in
    ``other``.

    Parameters
    ----------
    prun : SelectLobster
        The calculation of the product.
    to_product : dict, optional
        ``{reactant name: {reactant atom: product atom}}``.

    Returns
    -------
    names : list of str
        Names of the fragments (without ``other`` and ``no counterpart``).
    owner : dict
        ``{atom of the product: index in names}``.
    source : str
        ``"pdosadd"``, ``"reactants"`` or ``"none"``.
    """
    specs = prun.control.pdos_specs
    add_specs = [(k, sp) for k, sp in enumerate(specs, start=1) if sp.add_refs is not None]
    names: list[str] = []
    owner: dict[int, int] = {}
    if add_specs:
        for order, (k, sp) in enumerate(add_specs):
            names.append(sp.legend or f"set {k}")
            for atom in sp.atom_indices(prun.core_surface, specs, prun.structure.symbols):
                owner.setdefault(int(atom), order)
        return names, owner, "pdosadd"
    if to_product:
        for order, (name, mapping) in enumerate(to_product.items()):
            names.append(str(name))
            for atom in mapping.values():
                owner.setdefault(int(atom), order)
        return names, owner, "reactants"
    return names, owner, "none"


def _fragment_bond_changes(prun: "SelectLobster", pairs: pd.DataFrame, to_product: dict,
                           tol: float = 0.01) -> pd.DataFrame:
    """Change of the bonding inside (intra) and between (inter) the fragments of the product.

    The fragments are the ``PDOSADD`` lines of the product, or the reactants when the
    product has none (see `_fragment_owner`).

    Each contact of `pairs` is assigned to the fragments that hold its two atoms
    (numbers of the product; a broken contact is translated from its reactant, and
    falls in ``no counterpart`` when one atom has none). A bond that exists in a
    reactant and in the product is strengthened when -ICOHP grows by more than `tol`
    (eV), weakened when it drops by more, unchanged otherwise. A contact that two
    cohpGenerator lines select is counted once.

    Returns
    -------
    pandas.DataFrame
        One row per couple of fragments (``a`` = ``b`` is the internal bonding) with
        the numbers of common, strengthened, weakened and unchanged bonds, the sums of
        the differences of -ICOHP (eV) and ICOBI of the common bonds, the formed and
        broken contacts, the net balance ``net_icohp`` and a ``trend`` label.
    """
    names, owner, _source = _fragment_owner(prun, to_product)
    if pairs is None or not len(pairs) or not names:
        return pd.DataFrame()
    names = names + ["other", "no counterpart"]
    other, nocp = len(names) - 2, len(names) - 1

    def number(label: str) -> int:
        return int(re.search(r"(\d+)", label).group(1))

    sums: dict[tuple[int, int], dict] = {}
    seen: set[tuple] = set()
    for _, r in pairs.iterrows():
        a, b = number(r["atom1"]), number(r["atom2"])
        if r["status"] == "broken":
            mapping = to_product.get(r["reactant"], {})
            a, b = mapping.get(number(str(r["atom1"]).split(" (")[0])), mapping.get(number(str(r["atom2"]).split(" (")[0]))
        ident = (r["status"], r["reactant"], r["atom1"], r["atom2"], round(float(r["dist_ref"]), 4),
                 round(float(r["dist_sys"]), 4))
        if ident in seen:
            continue
        seen.add(ident)
        fa = nocp if not a else owner.get(int(a), other)
        fb = nocp if not b else owner.get(int(b), other)
        cell = sums.setdefault((min(fa, fb), max(fa, fb)), dict(
            common=0, strengthened=0, weakened=0, unchanged=0, d_icohp=0.0, d_icobi=0.0,
            formed=0, icohp_formed=0.0, icobi_formed=0.0, broken=0, icohp_broken=0.0, icobi_broken=0.0))
        if r["status"] == "common":
            d = float(r["d_icohp"])
            cell["common"] += 1
            cell["strengthened" if d > tol else "weakened" if d < -tol else "unchanged"] += 1
            cell["d_icohp"] += d
            cell["d_icobi"] += float(np.nan_to_num(r["d_icobi"]))
        elif r["status"] == "formed":
            cell["formed"] += 1
            cell["icohp_formed"] += float(r["icohp_sys"])
            cell["icobi_formed"] += float(np.nan_to_num(r["icobi_sys"]))
        elif r["status"] == "broken":
            cell["broken"] += 1
            cell["icohp_broken"] += float(r["icohp_ref"])
            cell["icobi_broken"] += float(np.nan_to_num(r["icobi_ref"]))
    rows = []
    for (a, b), c in sorted(sums.items()):
        net = c["d_icohp"] + c["icohp_formed"] - c["icohp_broken"]
        trend = "strengthened" if net > tol else "weakened" if net < -tol else "unchanged"
        rows.append({"a": names[a], "b": names[b], **c, "net_icohp": net,
                     "net_icobi": c["d_icobi"] + c["icobi_formed"] - c["icobi_broken"], "trend": trend})
    return pd.DataFrame(rows)


def fragment_diagnostic(prun: "SelectLobster", to_product: dict | None = None) -> dict:
    """Check that the ``PDOSADD`` fragments of the product are a clean partition of its atoms.

    The fragments of the bonding tables are the legends of the ``pdosadd`` lines of the
    control file of the product. A fragment can be empty (its selection matches no atom),
    two fragments can share an atom (the first one in the file keeps it), and atoms that
    are in no fragment form the fragment ``other``.

    Returns
    -------
    dict
        ``warnings`` (list of str: empty or overlapping fragments), ``info`` (list of
        str: atoms left in ``other``) and ``n_fragments``.
    """
    specs = prun.control.pdos_specs
    add_specs = [(k, sp) for k, sp in enumerate(specs, start=1) if sp.add_refs is not None]
    out = {"warnings": [], "info": [], "n_fragments": len(add_specs)}
    if not add_specs:
        if to_product:
            names, owner, _ = _fragment_owner(prun, to_product)
            out["n_fragments"] = len(names)
            out["info"].append("No pdosadd line in the product: the fragments are the reactants ("
                               + ", ".join(names) + ").")
            rest = sorted(set(range(1, prun.structure.n_atoms + 1)) - set(owner))
            if rest:
                shown = ", ".join(str(n) for n in rest[:8]) + (f", ... ({len(rest)} in all)" if len(rest) > 8 else "")
                out["info"].append(f"{len(rest)} atoms of the product have no counterpart in any reactant "
                                   f"({shown}): they form the fragment other.")
        return out
    members: list[tuple[str, set]] = []
    for k, sp in add_specs:
        atoms = {int(a) for a in sp.atom_indices(prun.core_surface, specs, prun.structure.symbols)}
        members.append((sp.legend or f"set {k}", atoms))
    for name, atoms in members:
        if not atoms:
            out["warnings"].append(f"The fragment {name} holds no atom: check its pdos lines.")

    def listing(numbers: list[int]) -> str:
        shown = ", ".join(str(n) for n in numbers[:8])
        return shown + (f", ... ({len(numbers)} in all)" if len(numbers) > 8 else "")

    # A fragment that holds exactly the atoms of all the others is a check of the total (for example
    # "Check Total"): it is not a fragment of the partition, so its overlaps are no problem.
    checks = set()
    for j, (name, atoms) in enumerate(members):
        others = set().union(*(a for i, (_, a) in enumerate(members) if i != j)) if len(members) > 1 else set()
        if atoms and others and atoms == others:
            checks.add(j)
            out["info"].append(f"The fragment {name} holds the atoms of all the other fragments: it is taken as a check "
                               f"of the total, and the atoms are given to the other fragments.")
    for i in range(len(members)):
        for j in range(i + 1, len(members)):
            if i in checks or j in checks:
                continue
            common = sorted(members[i][1] & members[j][1])
            if common:
                out["warnings"].append(
                    f"The fragments {members[i][0]} and {members[j][0]} share the atoms {listing(common)}: "
                    f"{members[i][0]} keeps them, because it comes first in the control file.")
    covered = set().union(*(a for _, a in members))
    rest = sorted(set(range(1, prun.structure.n_atoms + 1)) - covered)
    if rest:
        out["info"].append(f"{len(rest)} of the {prun.structure.n_atoms} atoms of the product are in no pdosadd "
                           f"fragment ({listing(rest)}): they form the fragment other.")
    return out


def _combine_reaction(prun: "SelectLobster", collected: list[dict]) -> dict:
    """Merge the comparisons of the product with each reactant.

    Each atom of the product belongs to at most one reactant (through its atom
    map), so a property has one reference value and one difference per atom. The
    contacts that are absent from all the reactants are the formed bonds.
    """
    first = collected[0]
    ctx = first["ctx"]
    frames = [d["tables"]["properties"] for d in collected]
    props = frames[0][["atom", "symbol"]].copy()
    props["atom_ref"] = 0
    props["reactant"] = ""
    todo = props["reactant"] == ""
    for d, frame in zip(collected, frames):
        mine = (frame["atom_ref"].to_numpy() > 0) & (props["reactant"] == "").to_numpy()
        for col in frame.columns:
            if col in ("atom", "symbol", "atom_ref"):
                continue
            if col not in props.columns:
                props[col] = np.nan
            props.loc[mine, col] = frame.loc[mine, col].to_numpy()
        props.loc[mine, "atom_ref"] = frame.loc[mine, "atom_ref"].to_numpy()
        props.loc[mine, "reactant"] = d["reference"]
    del todo
    families = first["tables"]["families"]

    # fragments: sums of the differences over the atoms that have a counterpart
    specs = prun.control.pdos_specs
    frag_rows = []
    for k, _ in ctx.fragments:
        atoms = [int(a) for a in specs[k - 1].atom_indices(prun.core_surface, specs, prun.structure.symbols)]
        sel = props[props["atom"].isin(atoms)]
        matched = sel[sel["atom_ref"] > 0]
        entry = {"fragment": _set_title(prun, k), "atoms": len(atoms), "matched": len(matched),
                 "reactants": ", ".join(sorted(set(matched["reactant"])))}
        for key, _, _ in _REACTION_KEYS:
            if f"{key}_d" not in matched.columns or not len(matched):
                for suffix in ("ref", "sys", "d"):
                    entry[f"{key}_{suffix}"] = np.nan
                continue
            entry[f"{key}_ref"] = float(np.nansum(matched[f"{key}_ref"]))
            entry[f"{key}_sys"] = float(np.nansum(matched[f"{key}_sys"]))
            entry[f"{key}_d"] = entry[f"{key}_sys"] - entry[f"{key}_ref"]
        frag_rows.append(entry)
    everything = props[props["atom_ref"] > 0]
    total = {"fragment": "All matched atoms", "atoms": len(props), "matched": len(everything),
             "reactants": ", ".join(sorted(set(everything["reactant"])))}
    for key, _, _ in _REACTION_KEYS:
        total[f"{key}_ref"] = float(np.nansum(everything[f"{key}_ref"])) if len(everything) else np.nan
        total[f"{key}_sys"] = float(np.nansum(everything[f"{key}_sys"])) if len(everything) else np.nan
        total[f"{key}_d"] = total[f"{key}_sys"] - total[f"{key}_ref"]
    fragments = pd.DataFrame(frag_rows + [total])

    # band centers of the sets: the reactant that holds the atoms of the set
    bc_rows = []
    for k in ctx.plotc:
        for d in collected:
            bc = d["tables"]["bandcenters"]
            hit = bc[(bc["k"] == k) & (bc["atoms"] > 0)]
            if len(hit):
                r = hit.iloc[0]
                bc_rows.append({"k": k, "set": _set_title(prun, k), "atoms": int(r["atoms"]), "reactant": d["reference"],
                                "reference": r["reference"], "system": r["system"], "delta": r["delta"],
                                "reference_c": r.get("reference_c", np.nan), "system_c": r.get("system_c", np.nan),
                                "delta_c": r.get("delta_c", np.nan), "reference_n": r.get("reference_n", np.nan),
                                "system_n": r.get("system_n", np.nan), "delta_n": r.get("delta_n", np.nan)})
                break
    bandcenters = pd.DataFrame(bc_rows)

    # contacts: common ones, broken ones (lost) and formed ones (new for every reactant)
    contacts = pd.concat([d["contacts"] for d in collected if len(d["contacts"])], ignore_index=True) \
        if any(len(d["contacts"]) for d in collected) else pd.DataFrame()
    selections = pd.DataFrame()
    pair_list = pd.DataFrame()
    if len(contacts):
        contacts["kid"] = [f"{k}|{key[0]}|{key[1]}|{key[2]}" for k, key in zip(contacts["k"], contacts["key"])]
        new = contacts[contacts["status"] == "new"]
        counts = new.groupby("kid").size()
        formed_ids = set(counts[counts == len(collected)].index)
        formed = new[new["kid"].isin(formed_ids)].drop_duplicates("kid").copy()
        formed["status"] = "formed"
        formed["reactant"] = "-"
        common = contacts[contacts["status"] == "common"].copy()
        broken = contacts[contacts["status"] == "lost"].copy()
        broken["status"] = "broken"
        broken["atom1"] = broken["atom1"] + " (" + broken["reactant"] + ")"
        broken["atom2"] = broken["atom2"] + " (" + broken["reactant"] + ")"
        pair_list = pd.concat([common, formed, broken], ignore_index=True)
        pair_list["d_icohp"] = pair_list["icohp_sys"] - pair_list["icohp_ref"]
        pair_list["d_icobi"] = pair_list["icobi_sys"] - pair_list["icobi_ref"]
        pair_list["pair"] = pair_list["atom1"] + " - " + pair_list["atom2"]
        rows = []
        for k, grp in pair_list.groupby("k", sort=True):
            com, frm, brk = (grp[grp["status"] == s] for s in ("common", "formed", "broken"))
            rows.append({
                "k": k, "selection": grp["selection"].iloc[0], "common": len(com),
                "d_icohp": float(com["d_icohp"].sum()), "d_icobi": float(np.nansum(com["d_icobi"])),
                "formed": len(frm), "icohp_formed": float(frm["icohp_sys"].sum()),
                "icobi_formed": float(np.nansum(frm["icobi_sys"])),
                "broken": len(brk), "icohp_broken": float(brk["icohp_ref"].sum()),
                "icobi_broken": float(np.nansum(brk["icobi_ref"]))})
            rows[-1]["net_icohp"] = rows[-1]["d_icohp"] + rows[-1]["icohp_formed"] - rows[-1]["icohp_broken"]
            rows[-1]["net_icobi"] = rows[-1]["d_icobi"] + rows[-1]["icobi_formed"] - rows[-1]["icobi_broken"]
        selections = pd.DataFrame(rows)
    to_prod = {d["reference"]: {r: s for s, r in d["to_ref"].items()} for d in collected}
    return {"properties": props, "families": families, "fragments": fragments, "bandcenters": bandcenters,
            "selections": selections, "pairs": pair_list,
            "fragment_notes": fragment_diagnostic(prun, to_prod),
            "fragment_bonds": _fragment_bond_changes(prun, pair_list, to_prod),
            "to_product": to_prod,
            "n_unmatched": int((props["atom_ref"] == 0).sum())}


def _write_reaction_jmol(out: Path, tag: str, label: str, prun: "SelectLobster", combined: dict,
                         plotc: list[int], set_name, plotc_atoms: dict,
                         broken_limits: dict[str, float] | None = None) -> list[dict]:
    """Files of the differences, one value per atom of the product, and their Jmol scripts."""
    props = combined["properties"]
    items = [("Mulliken charge difference", f"dCHARGESM_{tag}.dat", "q_mull_d"),
             ("Loewdin charge difference", f"dCHARGESL_{tag}.dat", "q_loew_d"),
             ("Magnetic moment difference", f"dMAGMOM_{tag}.dat", "magmom_smear_d"),
             ("Oxidation score difference", f"dOX_{tag}.dat", "ox_d")]
    for k in plotc:
        items.append((f"Band center difference ({set_name(k)})", f"dBC{k:03d}_{tag}.dat", f"bc{k}_d"))
    structure_copy = f"{tag}.xyz"
    _write_xyz(out / structure_copy, prun.structure.symbols, prun.structure.xyz, f"{label} (product)")
    spt_items: list[dict] = []
    for title, fname, col in items:
        if col not in props.columns:
            continue
        values = props[col].to_numpy(dtype=float)
        if np.isnan(values).all():
            continue
        (out / fname).write_text("\n".join(f"{0.0 if np.isnan(v) else v:.6f}" for v in values) + "\n")
        bound = _symmetric_range(values)
        ox = col == "ox_d"
        section = _jmol_section(title, fname, bound, -bound, decimals=1 if ox else 2, bold=ox,
                                label_color="black" if ox else None)
        shown = _titled_xyz(out, structure_copy, Path(fname).stem, f"{label} (product): {title}")
        lines = [f'load "{shown}";']
        lines += [t.strip() for t in section if t.strip() and not t.strip().startswith("-")]
        lines[1] = "# " + lines[1]
        spt_name = "jmol_" + Path(fname).stem + ".spt"
        text = "\n".join(lines) + "\n"
        (out / spt_name).write_text(text)
        spt_items.append({"key": Path(fname).stem, "title": f"{title}, {label} - reactants", "file": spt_name,
                          "text": text, "diff": True})
    xyz = np.asarray(prun.structure.xyz, dtype=float)
    for quantity, tol, key, name in (("icobi", 0.005, "bondorder", "ICOBI"), ("icohp", 0.01, "bondstrength", "-ICOHP")):
        shown = _titled_xyz(out, structure_copy, f"{key}_{tag}",
                            f"{label} (product): change of {name}, bonds strengthened, weakened, formed and broken")
        script = _reaction_strength_script(combined, shown, tol=tol, xyz=xyz, symbols=list(prun.structure.symbols),
                                           quantity=quantity, broken_limits=broken_limits)
        if script is None:
            continue
        spt_name = f"jmol_{key}_{tag}.spt"
        (out / spt_name).write_text(script)
        spt_items.insert(0, {"key": f"{key}_{tag}",
                             "title": f"Bonds strengthened, weakened, formed and broken ({name}), {label} - reactants",
                             "file": spt_name, "text": script, "diff": True})
    return spt_items


def _reaction_strength_script(combined: dict, structure_copy: str, tol: float = 0.01,
                              xyz: np.ndarray | None = None, symbols: list[str] | None = None,
                              quantity: str = "icohp",
                              broken_limits: dict[str, float] | None = None) -> str | None:
    """Jmol script that colours the bonds of the product by the change of -ICOHP (or of ICOBI).

    `quantity` is ``"icohp"`` (change of -ICOHP, eV) or ``"icobi"`` (change of the bond
    order ICOBI); `broken_limits` maps keys of `BROKEN_DISTANCES` to distances in A (those
    that are missing keep the defaults).

    Only the bonds that exist in a reactant and in the product are drawn: blue
    when the bond is strengthened, orange when it is weakened (the shade follows
    the size of the change, on a scale symmetric around zero), thin grey when it
    is unchanged. The contacts that are formed in the product are drawn on top in green,
    and those that were broken (translated into the numbers of the product by the atom
    map) in black, unless their atoms are too far apart in the product, since a long line
    across the structure would mean nothing (an O-H bond whose hydrogen went elsewhere).
    The limit depends on the kind of bond: `BROKEN_MAX_DISTANCE_COVALENT` between two
    atoms among the nonmetals, the metalloids and H, `BROKEN_MAX_DISTANCE_METAL` when a
    metal atom is involved. Returns None without any bond."""
    pairs = combined.get("pairs")
    if pairs is None or not len(pairs):
        return None
    common = pairs[pairs["status"] == "common"]
    to_product = combined.get("to_product", {})

    def number(label: str) -> int:
        return int(re.search(r"(\d+)", label).group(1))

    name, unit = ("ICOBI", "in bond order") if quantity == "icobi" else ("-ICOHP", "eV")
    limits = {**BROKEN_DISTANCES, **(broken_limits or {})}
    bonds: dict[tuple[int, int], float] = {}
    for _, r in common.iterrows():
        a, b = sorted((number(r["atom1"]), number(r["atom2"])))
        value = float(r["d_icobi" if quantity == "icobi" else "d_icohp"])
        if np.isfinite(value):
            bonds.setdefault((a, b), value)
    if quantity == "icobi" and not bonds:
        return None
    bound = max((abs(v) for v in bonds.values()), default=0.0)
    if bound <= tol:
        bound = tol
    low, blue, orange = (240, 240, 240), (31, 120, 180), (217, 95, 2)

    def shade(v: float) -> str:
        t = min(abs(v) / bound, 1.0)
        end = blue if v > 0 else orange
        return "".join(f"{int(round(l + (e - l) * t)):02x}" for l, e in zip(low, end))

    lines = [f'load "{structure_copy}";',
             f"# common bonds coloured by the change of {name}: blue strengthened, orange weakened, grey unchanged;",
             "# formed contacts in green and broken contacts in black",
             "background white; connect delete; set bondmode AND; spacefill 23%; wireframe 0.15;",
             'set echo top left; font echo 16; color echo black; '
             'echo "blue: strengthened, orange: weakened, grey: unchanged|green: formed, black: broken";',
             'set echo bottom left; font echo 14; color echo black; '
             f'echo "blue and orange: the larger the change of {name}, the darker the bond|(darkest at {bound:.2f} {unit} or more)";',
             'set echo top left;']
    for (a, b), v in sorted(bonds.items()):
        color_hex = "bbbbbb" if abs(v) <= tol else shade(v)
        lines.append(f"connect {{atomno={a}}} {{atomno={b}}} single; select atomno={a},atomno={b}; "
                     f"color bonds [x{color_hex}];")
    formed, broken = [], []
    for _, r in pairs.iterrows():
        if r["status"] == "formed":
            formed.append(tuple(sorted((_atom_number(r["atom1"]), _atom_number(r["atom2"])))))
        elif r["status"] == "broken":
            mapping = to_product.get(r["reactant"], {})
            a = mapping.get(_atom_number(str(r["atom1"]).split(" (")[0]))
            b = mapping.get(_atom_number(str(r["atom2"]).split(" (")[0]))
            if a and b:
                far = False
                if xyz is not None and symbols is not None and a <= len(xyz) and b <= len(xyz) \
                        and a <= len(symbols) and b <= len(symbols):
                    limit = limits[_broken_kind(symbols[a - 1], symbols[b - 1])]
                    far = float(np.linalg.norm(xyz[a - 1] - xyz[b - 1])) > limit
                if not far:
                    broken.append(tuple(sorted((a, b))))
    for color_hex, items in (("2ca02c", formed), ("000000", broken)):
        for a, b in sorted(set(items)):
            lines.append(f"connect {{atomno={a}}} {{atomno={b}}} single; select atomno={a},atomno={b}; "
                         f"color bonds [x{color_hex}];")
    if not bonds and not formed and not broken:
        return None
    lines.append("select all;")
    return "\n".join(lines) + "\n"


def _atom_number(label: str) -> int:
    """First integer of an atom label such as ``Ru13`` or ``13``."""
    return int(re.search(r"(\d+)", str(label)).group(1))


# H, the nonmetals and the metalloids: a bond between two of them is covalent, short, and a broken one is only
# drawn when the atoms are still near each other; any bond with a metal atom (M-M or M-X) has a longer reach.
NONMETALS_AND_METALLOIDS = frozenset(
    "H He B C N O F Ne Si P S Cl Ar Ge As Se Br Kr Sb Te I Xe At Rn".split())
# Distance (A) beyond which a broken contact is not drawn, by kind of contact (keys of the reaction file
# ``broken_distance_<key>``): H, B, C, N, O, F with each other; pairs with a heavier nonmetal or a
# metalloid (Si, P, S, Cl, Ge, As, Se, Br, Sb, Te, I...); a metal with a nonmetal, a metalloid or H; two metals.
BROKEN_DISTANCES = {"covalent": 2.0, "metalloid": 2.8, "metal_ligand": 3.0, "metal": 3.5}
LIGHT_NONMETALS = frozenset("H B C N O F".split())
BROKEN_MAX_DISTANCE_COVALENT = BROKEN_DISTANCES["covalent"]   # kept for compatibility
BROKEN_MAX_DISTANCE_METAL = BROKEN_DISTANCES["metal"]


def _broken_kind(sym1: str, sym2: str) -> str:
    """Kind of contact of two elements, a key of `BROKEN_DISTANCES`."""
    a, b = str(sym1).capitalize(), str(sym2).capitalize()
    na, nb = a in NONMETALS_AND_METALLOIDS, b in NONMETALS_AND_METALLOIDS
    if na and nb:
        return "covalent" if a in LIGHT_NONMETALS and b in LIGHT_NONMETALS else "metalloid"
    return "metal_ligand" if na or nb else "metal"


def _print_reaction(label: str, energy: dict, combined: dict) -> None:
    """Terminal report of one reaction: energy balance, charge transfer and contacts."""
    print()
    for line in _banner(f"Reaction: {energy['equation']}", char="="):
        print(line)
    t = energy["table"]
    print(f" {'species':<18}{'role':<10}{'coef.':>7}{'E / eV':>16}  source")
    for _, r in t.iterrows():
        print(f" {r['species']:<18}{r['role']:<10}{r['coefficient']:>7g}{r['energy']:>16.6f}  {r['source']}")
    print(f"\n Reaction energy: {color.BOLD if hasattr(color, 'BOLD') else ''}{energy['e_ev']:+.2f} eV = "
          f"{energy['e_kcal']:+.1f} kcal.mol-1{color.OFF}  (products - reactants)")
    for text in energy["warnings"]:
        print(f"{color.RED} Warning: {text}.{color.OFF}")
    frag = combined["fragments"]
    if len(frag):
        print()
        print(" Charge transfer: sum over the atoms that have a counterpart (product - reactant)")
        print(f" {'fragment':<22}{'atoms':>6}{'matched':>8}{'dQ Mull':>10}{'dQ Loew':>10}{'dQ pDOS':>10}"
              f"{'dMagmom':>10}  from")
        for _, r in frag.iterrows():
            print(f" {r['fragment']:<22}{int(r['atoms']):>6}{int(r['matched']):>8}{r['q_mull_d']:>+10.3f}"
                  f"{r['q_loew_d']:>+10.3f}{r['q_pdos_smear_d']:>+10.3f}{r['magmom_smear_d']:>+10.3f}  {r['reactants']}")
    bc = combined["bandcenters"]
    if len(bc):
        print()
        print(" Band centers relative to E_F (mean over the atoms of each set, eV)")
        print(f" {'set':<22}{'atoms':>6}{'from':>12}{'reactant':>10}{'product':>10}{'delta':>9}"
              f"{'react. (C)':>12}{'prod. (C)':>10}{'delta (C)':>10}{'e react.':>10}{'e prod.':>9}{'delta e':>9}"
              f"   (C = conduction band, e = electrons per atom)")
        for _, r in bc.iterrows():
            print(f" {r['set']:<22}{int(r['atoms']):>6}{r['reactant']:>12}{r['reference']:>10.2f}"
                  f"{r['system']:>10.2f}{r['delta']:>+9.2f}{r.get('reference_c', np.nan):>12.2f}"
                  f"{r.get('system_c', np.nan):>10.2f}{r.get('delta_c', np.nan):>+10.2f}"
                  f"{r.get('reference_n', np.nan):>10.2f}{r.get('system_n', np.nan):>9.2f}{r.get('delta_n', np.nan):>+9.2f}")
    fn = combined.get("fragment_notes")
    if fn:
        for line in fn["warnings"] + fn["info"]:
            print(" Fragments: " + line)
    fb = combined.get("fragment_bonds")
    if fb is not None and len(fb):
        print()
        print(" Bonds strengthened or weakened, by fragment (-ICOHP / eV, bonding positive; product - reactants)")
        print(f" {'fragments':<30}{'common':>7}{'stronger':>9}{'weaker':>8}{'same':>6}{'sum d':>9}{'d ICOBI':>9}"
              f"{'formed':>7}{'broken':>7}{'net':>9}{'net ICOBI':>11}  trend")
        for _, r in fb.iterrows():
            name = f"{r['a']} (intra)" if r["a"] == r["b"] else f"{r['a']} - {r['b']} (inter)"
            print(f" {name:<30}{int(r['common']):>7}{int(r['strengthened']):>9}{int(r['weakened']):>8}"
                  f"{int(r['unchanged']):>6}{r['d_icohp']:>+9.3f}{r['d_icobi']:>+9.3f}{int(r['formed']):>7}"
                  f"{int(r['broken']):>7}{r['net_icohp']:>+9.3f}{r['net_icobi']:>+11.3f}  {r['trend']}")
        print(f" {'Total':<30}{int(fb['common'].sum()):>7}{int(fb['strengthened'].sum()):>9}"
              f"{int(fb['weakened'].sum()):>8}{int(fb['unchanged'].sum()):>6}{fb['d_icohp'].sum():>+9.3f}"
              f"{fb['d_icobi'].sum():>+9.3f}{int(fb['formed'].sum()):>7}{int(fb['broken'].sum()):>7}"
              f"{fb['net_icohp'].sum():>+9.3f}{fb['net_icobi'].sum():>+11.3f}")
    sel = combined["selections"]
    if len(sel):
        print()
        print(" Contacts (-ICOHP / eV, bonding positive; product - reactants)")
        print(f" {'selection':<24}{'common':>7}{'delta sum':>11}{'formed':>8}{'sum':>9}{'broken':>8}{'sum':>9}{'net':>9}{'net ICOBI':>11}")
        for _, r in sel.iterrows():
            print(f" {r['selection']:<24}{int(r['common']):>7}{r['d_icohp']:>+11.3f}{int(r['formed']):>8}"
                  f"{r['icohp_formed']:>9.3f}{int(r['broken']):>8}{r['icohp_broken']:>9.3f}{r['net_icohp']:>+9.3f}{r['net_icobi']:>+11.3f}")
        print(f" {'Total':<24}{int(sel['common'].sum()):>7}{sel['d_icohp'].sum():>+11.3f}"
              f"{int(sel['formed'].sum()):>8}{sel['icohp_formed'].sum():>9.3f}{int(sel['broken'].sum()):>8}"
              f"{sel['icohp_broken'].sum():>9.3f}{sel['net_icohp'].sum():>+9.3f}{sel['net_icobi'].sum():>+11.3f}")
        pl = combined["pairs"]
        for status, title in (("formed", "Formed contacts"), ("broken", "Broken contacts")):
            sub = pl[pl["status"] == status]
            if len(sub):
                print(f"\n {title}")
                for _, r in sub.iterrows():
                    d = r["dist_sys"] if status == "formed" else r["dist_ref"]
                    v = r["icohp_sys"] if status == "formed" else r["icohp_ref"]
                    print(f"   {r['selection']:<20}{r['pair']:<28}{d:>7.3f} A{v:>9.3f} eV")


def run_reaction(
    reaction_file: str | Path = REACTION_FILE_NAME,
    control: str | Path = "selectLOBSTER.in",
    structure: str | Path = "CONTCAR",
    core_surface: str | Path | None = None,
    product: str | None = None,
    results: dict | None = None,
) -> int:
    """Analyse reactions: energy balance and differences product - reactants.

    The file lists the species, each a LOBSTER folder, and the
    reactions (``Ru13 + Acid -> Ads``). For each reaction the product that has a
    folder is analysed with the control file, which uses the numbering of the
    product. Each reactant that has a folder is compared with it; the atoms are
    matched through ``atommap_<species>.dat`` next to the reaction file (the first
    column holds the atoms of the product, the second those of the reactant, as in
    `read_atom_map`), and the atoms of the control file are translated the same
    way. Nothing is written in the folders that are read: everything goes to the
    subfolder ``reaction`` of the folder of the reaction file.

    Parameters
    ----------
    reaction_file : str or Path
        The reaction file.
    control : str or Path, default "selectLOBSTER.in"
        Control file, looked for next to the reaction file, then in the current
        directory, then in the product folder.
    structure : str or Path, default "CONTCAR"
        Structure file name inside each folder.
    core_surface : str or Path, optional
        Core/surface file; by default the ``CoreSurfaceAtoms.dat`` of each folder.
    product : str, optional
        Name of a species: only the reactions that give it are analysed.
    results : dict, optional
        Filled with ``out`` (the folder ``reaction``), ``reactions`` (one dict per
        reaction: label, run, energy, reactants, combined tables, Jmol items) and
        ``summary``.

    Returns
    -------
    int
        0 on success, 1 on a reported error.
    """
    import contextlib

    try:
        spec = read_reaction_file(reaction_file)
        out = spec.base / REACTION_DIR_NAME
        jobs = []
        for reactants, products, text, line in spec.reactions:
            if product is not None and product not in [n for _, n in products]:
                continue
            main = products[0][1]
            refs = [n for _, n in reactants]
            jobs.append((reactants, products, text, main, refs))
        if not jobs:
            raise ValueError("no reaction to analyse" + (f" for the product {product}" if product else ""))

        unusable, seen = [], set()
        for _, _, _, main, refs in jobs:
            for name in [main] + refs:
                folder = _species_folder(spec, name)
                if folder.resolve() in seen:
                    continue
                seen.add(folder.resolve())
                unusable += [f"{name} ({folder}): {t}" for t in check_lobster_complete(folder, structure)]
        if unusable:
            print(f"{color.RED}Incomplete calculations, nothing was written:{color.OFF}")
            for text in unusable:
                print(f"  {text}")
            return 1

        control = Path(control)
        first_main = _species_folder(spec, jobs[0][3])
        for candidate in ((spec.base / control) if not control.is_absolute() else control,
                          control, first_main / control):
            if candidate.exists():
                control = candidate.resolve()
                break
        else:
            raise ValueError(f"control file {control} not found next to {Path(reaction_file).name}, "
                             "here or in the product folder")
        out.mkdir(parents=True, exist_ok=True)

        contexts: dict[tuple, _RefContext] = {}
        summary_rows = []
        done = []
        for reactants, products, text, main, refs in jobs:
            main_dir = _species_folder(spec, main)
            # the core/surface file of the reaction folder, like the control file, uses the numbering of the product
            product_cs = Path(core_surface) if core_surface else (
                spec.base / "CoreSurfaceAtoms.dat" if (spec.base / "CoreSurfaceAtoms.dat").exists() else None)
            prun = _load_diff_run(main_dir, control, Path(structure), product_cs, main)
            collected = []
            for name in refs:
                ref_dir = _species_folder(spec, name)
                map_file = spec.base / f"atommap_{name}.dat"
                if name in spec.maps:      # the map written in the reaction file, kept in the output folder
                    map_file = out / f"atommap_{name}.dat"
                    map_file.write_text(f"! from {Path(reaction_file).name}\n" + "\n".join(spec.maps[name]) + "\n")
                map_file = map_file if map_file.exists() else None

                def translation(ref_symbols, map_file=map_file, prun=prun):
                    mapping = read_atom_map(map_file, ref_symbols, prun.structure.symbols,
                                            unlisted_by_number=False)
                    return {s + 1: int(r) for s, r in enumerate(mapping) if r}

                key = (ref_dir.resolve(), main_dir.resolve(), name)
                if key not in contexts:
                    try:
                        contexts[key] = _make_ref_context(ref_dir, control, Path(structure), None, label=name,
                                                          translation=translation,
                                                          core_surface_of_product=prun.core_surface)
                    except ValueError as exc:
                        raise ValueError(f"{main} and {name}: {exc} The atoms of {main} are matched with those of "
                                         f"{name} by the lines 'map {name} ...' of {Path(reaction_file).name} or by atommap_{name}.dat next to it.") from exc
                d: dict = {}
                quiet = io.StringIO()
                with contextlib.redirect_stdout(quiet):
                    try:
                        _diff_one(contexts[key], main_dir, main, f"{_safe_name(main)}_vs_{_safe_name(name)}", None,
                                  None, control, Path(structure), out, d, map_file=map_file, strict_map=True,
                                  product_run=prun, light=True)
                    except ValueError as exc:
                        raise ValueError(f"{main} and {name}: {exc} The atoms of {main} are matched with those of "
                                         f"{name} by the lines 'map {name} ...' of {Path(reaction_file).name} or by atommap_{name}.dat next to it.") from exc
                print(f"\n Atoms of {main} matched with {name}: {d['n_matched']} of {d['n_unmatched'] + d['n_matched']}"
                      f" ({d['n_unmatched']} without counterpart).")
                for line in quiet.getvalue().splitlines():
                    if "Warning" in line or "absent from" in line:
                        print(line)
                collected.append(d)
            energy = reaction_energy(spec, reactants, products)
            combined = _combine_reaction(prun, collected)
            ctx = collected[0]["ctx"]
            plotc_atoms = {k: prun.control.pdos_specs[k - 1].atom_indices(
                prun.core_surface, prun.control.pdos_specs, prun.structure.symbols) for k in ctx.plotc}
            tag = _safe_name(main)
            jmol_items = _write_reaction_jmol(out, tag, main, prun, combined, ctx.plotc, ctx.set_name, plotc_atoms,
                                              broken_limits=spec.broken_limits)
            _print_reaction(main, energy, combined)

            # files
            props = combined["properties"]
            props.to_csv(out / f"reaction_{tag}_properties.csv", index=False)
            for name in ("fragments", "bandcenters", "selections", "pairs", "fragment_bonds"):
                if len(combined[name]):
                    frame = combined[name].drop(columns=[c for c in ("key", "kid") if c in combined[name].columns])
                    frame.to_csv(out / f"reaction_{tag}_{name}.csv", index=False)
            energy["table"].to_csv(out / f"reaction_{tag}_energy.csv", index=False)
            descriptors = reaction_descriptor_table(prun, combined, energy)
            descriptors.to_csv(out / f"reaction_{tag}_descriptors.csv", float_format="%.6f")
            summary_rows.append({"product": main, "reaction": energy["equation"], "E_rxn_eV": energy["e_ev"],
                                 "E_rxn_kcal.mol-1": energy["e_kcal"],
                                 **{f"dQ_{r['fragment']}": r["q_mull_d"] for _, r in combined["fragments"].iterrows()}})
            diagnostics = [integration_diagnostic(prun, spec.labels.get(main, main))] + [
                integration_diagnostic(d["ctx"].run, spec.labels.get(d["reference"], d["reference"])) for d in collected]
            done.append({"label": main, "tag": tag, "equation": energy["equation"], "run": prun, "energy": energy,
                         "diagnostics": diagnostics,
                         "reactants": collected, "combined": combined, "jmol_items": jmol_items,
                         "dir": main_dir, "ctx": ctx, "core_surface_file": product_cs, "descriptors": descriptors, "spec": spec,
                         "reactant_dirs": {n: _species_folder(spec, n) for n in refs}})
        summary = pd.DataFrame(summary_rows)
        summary.to_csv(out / "reaction_summary.csv", index=False)
        if results is not None:
            results.update({"out": out, "reactions": done, "summary": summary, "control": control})
        print()
        print(f"Files written to {out}: reaction_summary.csv and, for each product, the reaction_<product>_*.csv "
              f"tables, the d*_<product>.dat files, <product>.xyz and the jmol_*.spt scripts.")
    except (OSError, ValueError, ImportError, zipfile.BadZipFile) as exc:
        print(f"error: {exc}")
        return 1
    return 0


def reaction_descriptor_table(prun: "SelectLobster", combined: dict, energy: dict) -> pd.DataFrame:
    """Descriptors of the product with the reaction: its per-atom table plus the energy and the differences.

    The columns added to `atom_descriptor_table` are ``E_rxn / eV`` and ``E_rxn / kcal.mol-1`` (the
    same on every row), ``reactant`` (the species the atom comes from) and the differences
    product - reactant of the charges, the magnetic moment, the d band center, the valence and the
    bond sums.
    """
    table = atom_descriptor_table(prun).copy()
    props = combined["properties"].set_index("atom")
    table["E_rxn / eV"] = energy["e_ev"]
    table["E_rxn / kcal.mol-1"] = energy["e_kcal"]
    table["reactant"] = props["reactant"].reindex(table.index).replace("", np.nan)
    for key, name in (("q_mull", "d_q_mulliken / e"), ("q_loew", "d_q_loewdin / e"),
                      ("q_pdos_smear", "d_q_pdos / e"), ("magmom_smear", "d_magmom / muB"),
                      ("d_center", "d_d_center / eV"), ("valence", "d_valence"),
                      ("icohp_sum", "d_-icohp_sum / eV"), ("icobi_sum", "d_icobi_sum")):
        if f"{key}_d" in props.columns:
            table[name] = props[f"{key}_d"].reindex(table.index)
    return table


def _build_arg_parser():
    import argparse

    parser = argparse.ArgumentParser(
        prog="selectlobster",
        description=(
            "Select, integrate and export COHP/COOP profiles, pDOS and atomic "
            "charges from LOBSTER output, following a selectLOBSTER.in control file."
        ),
    )
    parser.add_argument(
        "-d", "--lobster-dir", default=".", type=Path,
        help="Directory with the LOBSTER output files (default: current directory).",
    )
    parser.add_argument(
        "-c", "--control", default="selectLOBSTER.in", type=Path,
        help="Control file (default: selectLOBSTER.in in --lobster-dir).",
    )
    parser.add_argument(
        "-s", "--structure", default="CONTCAR", type=Path,
        help="Structure file: native VASP POSCAR/CONTCAR (needs pymatgen "
             "or ASE) or plain XYZ, auto-detected. Default: CONTCAR in "
             "--lobster-dir.",
    )
    parser.add_argument(
        "--core-surface", type=Path, default=None,
        help="CoreSurfaceAtoms.dat-style file, needed only for CORE/SURFACE "
             "selectors. If omitted, a file named CoreSurfaceAtoms.dat in "
             "--lobster-dir is used automatically when present.",
    )
    parser.add_argument(
        "-l", "--log", type=Path, default=None, nargs="?", const=True,
        help="Write the summary (same text as printed to stdout) to a log file, "
             "in --lobster-dir. Give a path to choose a different one; with no "
             "path, the file is named after --lobster-dir's own folder name "
             "(e.g. EtAc-LOBSTER.log). With --diff, the default is diff/diff.log.",
    )
    parser.add_argument(
        "--t", "--terminal", dest="terminal", action="store_true",
        help="Print the report in the terminal, as before. By default the "
             "report opens in a window (tables in HTML, with an MO tab when the "
             "orbitals are analysed); the terminal report is also used when no screen is "
             "available (SSH, cluster node) or when the window module is "
             "missing. The page is always saved as selectlobster_report.html.",
    )
    parser.add_argument(
        "--outdir", default="descriptors-gui", metavar="NAME",
        help="Subfolder of the LOBSTER folder that receives everything selectlobster writes (descriptors, "
             "scripts for Jmol, CONTCAR.xyz and .cif, figures, report). Use . for the LOBSTER folder itself. "
             "Default: %(default)s.",
    )
    parser.add_argument(
        "--browser", action="store_true",
        help="Open the report in the web browser instead of a native window.",
    )
    parser.add_argument(
        "--window", action="store_true",
        help="Open the report in a window even from a Jupyter notebook, where "
             "the terminal report is the default.",
    )
    parser.add_argument(
        "-p", "--plots", action="store_true",
        help="Also write an interactive Plotly HTML plot, a combined matplotlib "
             "SVG figure and its editable Python script into --lobster-dir "
             "(requires plotly/matplotlib).",
    )
    parser.add_argument(
        "--coop", action="store_true",
        help="Also read and integrate COOP (COOPCAR.lobster/ICOOPLIST.lobster), "
             "shown as extra numbers in the report and in cohp_coop.csv. COHP is "
             "the only property ever plotted; COOP is never drawn, with or "
             "without this flag.",
    )
    parser.add_argument(
        "--gaussian", metavar="auto|lobster|WIDTH", default=None,
        help="Offset (eV) above the integration limit used for the 'with smearing' "
             "populations. auto (default): optimised so that the integrated pDOS "
             "holds the right number of electrons, and checked against the Mulliken "
             "charges of LOBSTER. lobster: the Gaussian width of LOBSTER. A number: "
             "that value. Overrides the GAUSSIAN directive of the control file.",
    )
    parser.add_argument(
        "--ef-no-mid-gap", action="store_true",
        help="Integrate the pDOS up to the Fermi level of VASP. By default, for "
             "a non-metallic system (molecule, insulator; HOMO-LUMO gap of at "
             "least 0.5 eV read from OUTCAR) the integration limit is moved to "
             "the middle of the gap, because VASP places the Fermi level "
             "anywhere in it and a broadened HOMO peak can be cut.",
    )
    parser.add_argument(
        "--dband-scan", action="store_true",
        help="Scan the band center of every pDOS set versus the upper "
             "integration limit (E_F + 0 to 5 eV), per spin, and report from "
             "which limit it is converged.",
    )
    parser.add_argument(
        "--print-wo-smearing", action="store_true",
        help="Also show the results computed without the Gaussian smearing "
             "window (Atomic Descriptors, Fragment Analysis, Magnetic Moment "
             "and the integrated pDOS).",
    )
    parser.add_argument(
        "--atom-table", action="store_true",
        help="Print the per-atom descriptor table (charges, magnetic moment, "
             "valence, oxidation score, -ICOHP statistics, d-band center of the "
             "transition metals). The table is always written to "
             "atom_descriptors.csv.",
    )
    parser.add_argument(
        "--convergence", action="store_true",
        help="Print numerical-convergence diagnostics of the energy grid: step "
             "vs Gaussian width, decimals, electrons below the window, and the "
             "gap between recomputed (calc) and analytic (read) integrated COHP.",
    )
    parser.add_argument(
        "--mo", action="store_true",
        help="Molecular orbitals: write MOs_K-xxx.mlf (Molden, Slater orbitals, "
             "for Jmol) and list the largest AO components of each MO. On by default "
             "when the files are present (see --no-mo). Needs "
             "'writeBasisFunctions', 'printLCAORealSpaceWavefunction' and "
             "'writeMatricesToFile' in the lobsterin, and VASP's EIGENVAL.",
    )
    parser.add_argument(
        "--no-mo", dest="no_mo", action="store_true",
        help="Do not analyse the molecular orbitals, even if their files are there "
             "(they are analysed by default when basisFunctions.lobster, the coefficient "
             "matrices and EIGENVAL are present).",
    )
    parser.add_argument(
        "--pmo", action="store_true",
        help="With --mo (implied): also print the coefficient values.",
    )
    parser.add_argument(
        "--tmo", type=float, default=0.20, metavar="THRESHOLD",
        help="With --mo: an AO coefficient is listed if its modulus exceeds "
             "this threshold (default: 0.20).",
    )
    parser.add_argument(
        "--mo-file", default="coefficientMatricesLSO1.lobster", metavar="NAME",
        help="With --mo: coefficient matrices file to use "
             "(default: coefficientMatricesLSO1.lobster).",
    )
    parser.add_argument(
        "--diff", nargs="+", metavar="FILE_OR_DIR",
        help="Compare systems with a reference (differences = system - "
             "reference). Either a single reactions.in file, which names the "
             "systems (first word of each reaction line) and their references "
             "(the folder of the OUTCAR of the first term), or a reference "
             "folder followed by the system folders. Only the selectLOBSTER.in "
             "of the reference is used; an optional "
             "atommap.dat in each system folder matches its atoms with the "
             "reference. The calculations must be complete. The report opens "
             "in a window (tab Diff) unless --t is given; files are written "
             "in the subfolder diff of the current directory.",
    )
    parser.add_argument(
        "-r", "--reaction", nargs="?", const=REACTION_FILE_NAME, default=None, type=Path, metavar="FILE",
        help="Analyse a reaction, for instance Ru13 + Acid -> Ads: the energy balance, "
             "and the differences product - reactants (charges, magnetic moments, band "
             "centers, contacts). FILE lists the species (each a LOBSTER folder) "
"and the reactions, default %(const)s. The product is analysed with the "
             "selectLOBSTER.in next to FILE, whose numbering is the one of the product; "
             "atommap_<species>.dat next to FILE matches its atoms with those of each "
             "reactant. Everything is written in the subfolder reaction.",
    )
    parser.add_argument(
        "--product", default=None, metavar="NAME",
        help="With --reaction: analyse only the reactions that give this species.",
    )
    parser.add_argument(
        "--reactions", type=Path, default=None, metavar="FILE",
        help="With --diff and folders: reactions.in file giving the isolated "
             "species and the reaction of each system, to add the adsorption "
             "energy (default: reactions.in in the current directory, if present).",
    )
    return parser


def _import_gui():
    """The window module, or None (with the reason) if it cannot be imported."""
    try:
        from . import select_lobster_gui as gui  # inside the package
    except ImportError:
        try:
            import select_lobster_gui as gui  # next to this file
        except ImportError:
            return None
    return gui


def _looks_like_lobster_dir(path: str | Path, structure: str | Path = "CONTCAR") -> bool:
    """True when `path` holds a LOBSTER calculation: a zip file, or a folder with the structure file and COHPCAR.lobster."""
    path = Path(path)
    if path.is_file():
        return path.suffix.lower() == ".zip"
    if not path.is_dir():
        return False
    structure = Path(structure)
    has_structure = structure.is_file() if structure.is_absolute() else (path / structure).is_file()
    return has_structure and (path / "COHPCAR.lobster").is_file()


def _choose_directory(title: str, start: Path) -> tuple[Path | None, bool]:
    """Ask for a folder with a graphical dialog.

    Tries tkinter, then zenity and kdialog. Returns ``(folder, True)`` when a dialog was shown
    (folder is None when it was cancelled) and ``(None, False)`` when no dialog is available.
    """
    start = start if start.is_dir() else Path.home()
    try:
        import tkinter
        from tkinter import filedialog

        root = tkinter.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except tkinter.TclError:
            pass
        try:
            picked = filedialog.askdirectory(title=title, initialdir=str(start), mustexist=True, parent=root)
        finally:
            root.destroy()
        return (Path(picked) if picked else None), True
    except Exception:  # no tkinter, no display for it: try the tools of the desktop
        pass
    for cmd in ((["zenity", "--file-selection", "--directory", "--title=" + title, "--filename=" + str(start) + "/"]),
                (["kdialog", "--getexistingdirectory", str(start), "--title", title])):
        if shutil.which(cmd[0]) is None:
            continue
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True)
        except OSError:
            continue
        picked = proc.stdout.strip()
        return (Path(picked) if proc.returncode == 0 and picked else None), True
    return None, False


def _ask_lobster_dir(current: Path, structure: str | Path = "CONTCAR") -> Path | None:
    """Ask for the folder of a LOBSTER calculation until it is valid; None if the person cancels.

    Used when ``selectlobster`` is started in a folder without a calculation and without ``-d``.
    """
    here = current.resolve()
    message = f"No LOBSTER calculation in {here}. Choose the folder of a calculation."
    print(f"selectlobster: {message}")
    while True:
        picked, shown = _choose_directory(message, here)
        if not shown:
            print(f"error: no {Path(structure).name} in {here}, and no folder dialog is available "
                  "(tkinter, zenity or kdialog). Start selectlobster in the calculation folder or use -d.")
            return None
        if picked is None:
            print("selectlobster: no folder chosen, nothing to do.")
            return None
        if _looks_like_lobster_dir(picked, structure):
            return picked
        message = (f"{picked} holds no LOBSTER calculation (it needs {Path(structure).name} and COHPCAR.lobster). "
                   "Choose another folder.")
        print(f"selectlobster: {message}")
        here = picked


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (also usable as a console-script, see pyproject.toml).

    The report opens in a window unless ``--t`` is given, no screen is
    available or the window module is missing; then it is printed.
    """
    args = _build_arg_parser().parse_args(argv)
    if args.diff:
        return _main_diff(args)
    if args.reaction is not None:
        return _main_reaction(args)
    in_notebook = "ipykernel" in sys.modules
    if args.terminal or (in_notebook and not args.window):
        return _run_report(args)
    gui = _import_gui()
    if gui is None or not gui.display_available():
        print("selectlobster: no window available "
              + ("(select_lobster_gui.py not found)" if gui is None else "(no screen detected)")
              + ", printing the report.")
        return _run_report(args)
    explicit_dir = any(a in ("-d", "--lobster-dir") or a.startswith(("--lobster-dir=", "-d="))
                       for a in (argv if argv is not None else sys.argv[1:]))
    if not explicit_dir and not _looks_like_lobster_dir(args.lobster_dir, args.structure):
        chosen = _ask_lobster_dir(Path(args.lobster_dir), args.structure)
        if chosen is None:
            return 1
        args.lobster_dir = chosen

    import contextlib
    buffer = io.StringIO()
    state: dict = {}
    with contextlib.redirect_stdout(buffer):
        code = _run_report(args, state)
    text = buffer.getvalue()
    if "run" not in state:  # failed before the tables existed: show the message
        print(text, end="")
        return code
    return _show_gui(gui, args, state, text, code)


class _Tee:
    """File-like object that writes to several streams (terminal and a buffer)."""

    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def _main_diff(args) -> int:
    """``--diff``: compare systems, print the tables and, with a screen, open the window.

    The window shows the usual tabs of the reference and a Diff tab. The report
    is also printed in the terminal with ``--t``, from a notebook, or without a
    screen. ``-l`` saves the text without colours (default ``diff/diff.log``).
    """
    import contextlib
    import copy
    import io

    in_notebook = "ipykernel" in sys.modules
    gui = None
    if not args.terminal and (not in_notebook or args.window):
        gui = _import_gui()
        if gui is not None and not gui.display_available():
            gui = None
    results: dict = {}
    buffer = io.StringIO()
    if gui is not None:
        print("selectlobster: comparing the systems with the reference...")
    stream = buffer if gui is not None else _Tee(sys.stdout, buffer)
    with contextlib.redirect_stdout(stream):
        code = run_diff(args.diff, control=args.control, structure=args.structure,
                        core_surface=args.core_surface, reactions_file=args.reactions,
                        results=results)
    text = buffer.getvalue()
    if args.log is not None:
        log_path = (results.get("out", Path("diff")) / "diff.log") if args.log is True else Path(args.log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(re.sub(r"\x1b\[[0-9;]*m", "", text), encoding="utf-8")
        print(f"\nLog written to {log_path}")
    if gui is None or code != 0 or "reference" not in results:
        if gui is not None:
            print(text, end="")
        return code

    ref_args = copy.copy(args)
    ref_args.lobster_dir = results["reference"].run.lobster_dir
    ref_args.diff, ref_args.log = None, None
    state: dict = {}
    ref_buffer = io.StringIO()
    with contextlib.redirect_stdout(ref_buffer):
        code = _run_report(ref_args, state)
    if "run" not in state:
        print(ref_buffer.getvalue(), end="")
        return code
    return _show_gui(gui, ref_args, state, ref_buffer.getvalue(), code, diff=(results, text))


def _main_reaction(args) -> int:
    """``--reaction``: energy balance and differences product - reactants.

    The window shows a Reaction tab first, then the usual tabs of the product with
    the differences added (Atoms, pDOS, Bonds). The report is printed in the terminal
    with ``--t``, from a notebook or without a screen. ``-l`` saves the text without
    colours (default ``reaction/reaction.log``).
    """
    import contextlib
    import copy
    import io

    in_notebook = "ipykernel" in sys.modules
    gui = None
    if not args.terminal and (not in_notebook or args.window):
        gui = _import_gui()
        if gui is not None and not gui.display_available():
            gui = None
    results: dict = {}
    buffer = io.StringIO()
    if gui is not None:
        print("selectlobster: analysing the reaction...")
    stream = buffer if gui is not None else _Tee(sys.stdout, buffer)
    with contextlib.redirect_stdout(stream):
        code = run_reaction(args.reaction, control=args.control, structure=args.structure,
                            core_surface=args.core_surface, product=args.product, results=results)
    text = buffer.getvalue()
    if args.log is not None:
        log_path = (results.get("out", Path(REACTION_DIR_NAME)) / "reaction.log") if args.log is True else Path(args.log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(re.sub(r"\x1b\[[0-9;]*m", "", text), encoding="utf-8")
        print(f"\nLog written to {log_path}")
    if gui is None or code != 0 or "reactions" not in results:
        if gui is not None:
            print(text, end="")
        return code

    rx = results["reactions"][0]
    ref_args = copy.copy(args)
    ref_args.lobster_dir = rx["dir"]
    ref_args.reaction, ref_args.log = None, None
    ref_args.control = results["control"]
    ref_args.core_surface = rx["core_surface_file"] or args.core_surface
    ref_args.outdir = str((results["out"] / rx["tag"]).absolute())   # nothing is written in the product folder
    state: dict = {}
    ref_buffer = io.StringIO()
    with contextlib.redirect_stdout(ref_buffer):
        code = _run_report(ref_args, state)
    if "run" not in state:
        print(ref_buffer.getvalue(), end="")
        return code
    rx["descriptors"].to_csv(state["out_dir"] / "atom_descriptors.csv", float_format="%.6f")
    return _show_gui(gui, ref_args, state, ref_buffer.getvalue(), code, reaction=(results, text))


def _show_gui(gui, args, state: dict, text: str, code: int,
              diff: "tuple[dict, str] | None" = None,
              reaction: "tuple[dict, str] | None" = None) -> int:
    """Build the pages from a finished run and show them.

    With `diff` (the `results` of `run_diff` and its text), the page of the
    reference also has the Diff tab, and the scripts of the differences can be
    loaded in Jmol from it."""
    run, out_dir = state["run"], state["out_dir"]
    name = run.lobster_dir.resolve().name
    notes = {"errors": [state["mo_error"]] if state.get("mo_error") else []}
    jmol_items = write_jmol_script_files(run, out_dir)
    mo_items = jmol_mo_script_items(run, out_dir) if state.get("do_mo") else []
    title, page_path = "selectLOBSTER.in: " + name, out_dir / "selectlobster_report.html"
    extra: dict = {}
    full_text = gui.strip_ansi(text)
    config: dict = {"workdir": str(out_dir.resolve()), "script_name": gui.PLOT_SCRIPT_NAME,
                    "jmol_files": [item["file"] for item in jmol_items + mo_items]}
    if diff is not None:
        results, diff_text = diff
        systems = results["systems"]
        extra = {"extra_tabs": [("diff", "Diff", gui.render_diff_tab(results))],
                 "extra_chips": [(f"diff: {len(systems)} system{'s' if len(systems) != 1 else ''}", "warn")]}
        title += f" (diff, {len(systems)} system{'s' if len(systems) != 1 else ''})"
        page_path = results["out"] / "selectlobster_diff.html"
        full_text += "\n\n" + "=" * 100 + "\nDIFFERENCES\n" + "=" * 100 + "\n" + gui.strip_ansi(diff_text)
        config["diff_dir"] = str(Path(results["out"]).resolve())
        config["diff_files"] = [it["file"] for sysd in systems for it in sysd["jmol_items"]]
    if reaction is not None:
        results, reaction_text = reaction
        rx = results["reactions"][0]
        extra = {"lead_tabs": [("reaction", "Reaction", gui.render_reaction_tab(results))],
                 "extra_chips": [(rx["equation"], "warn")], "reaction": rx}
        title += " (reaction)"
        page_path = results["out"] / "selectlobster_reaction.html"
        full_text += "\n\n" + "=" * 100 + "\nREACTION\n" + "=" * 100 + "\n" + gui.strip_ansi(reaction_text)
        config["diff_dir"] = str(Path(results["out"]).resolve())
        config["diff_files"] = [it["file"] for r in results["reactions"] for it in r["jmol_items"]]
    pages = [(
        title,
        gui.render_report_html(run, state["atoms_table"], full_text, notes, jmol_items=jmol_items,
                               mo_items=mo_items, mo_threshold=args.tmo, mo_error=state.get("mo_error", ""),
                               **extra),
        page_path,
    )]
    for _, _, path in pages:
        print(f"selectlobster: page written to {path}")
    print("selectlobster: opening the report (use --t for the terminal report).")
    gui.show_windows(pages, use_window=not args.browser, config=config)
    return code


def _run_report(args, state: dict | None = None) -> int:
    """Compute everything and print the terminal report.

    `state`, if given, receives ``run``, ``atoms_table`` and ``out_dir`` at
    the end, for the window report.
    """
    # Resolution against --lobster-dir (including transparent .zip extraction)
    # happens inside SelectLobster.__init__; these are only used below for
    # display (their basename is the same before or after resolution).
    control_file = args.control
    structure_file = args.structure

    lines: list[str] = []

    def emit(text: str = "") -> None:
        # Printed immediately (not buffered until the end) so the report
        # genuinely interleaves with the live "Starting: .../done in ..."
        # timing messages, in real execution order; still collected into
        # `lines` for --log.
        print(text)
        lines.append(text)

    try:
        run = SelectLobster(
            structure_file=args.structure,
            control_file=args.control,
            lobster_dir=args.lobster_dir,
            core_surface_file=args.core_surface,
            compute_coop=args.coop,
            ef_mid_gap=not args.ef_no_mid_gap, auto_run=False,
            gaussian=args.gaussian,
        )

        global _STRUCTURE_COPIES_DIR
        out_dir = run.lobster_dir / args.outdir if args.outdir not in ("", ".") else run.lobster_dir
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            out_dir = run.lobster_dir
        _STRUCTURE_COPIES_DIR = out_dir

        for line in _banner("selectlobster (select_lobster.py)", char="="):
            emit(line)
        _, run.timings["read_inputs"] = run._timed_step(
            "Read CONTCAR/OUTCAR/selectLOBSTER.in", run.read_inputs
        )
        emit("-" * REPORT_WIDTH)
        emit(f"Structure: {run.structure.n_atoms} atoms ({control_file.name}, {structure_file.name})")

        _, run.timings["read_cohp_coop"] = run._timed_step("Read COHP/COOP", run.read_cohp_coop)
        if run.has_cobicar():
            _, run.timings["read_cobi"] = run._timed_step("Read COBI", run.read_cobi)
        if run.has_doe():
            _, run.timings["read_doe"] = run._timed_step("Read DOE", run.read_doe)
        emit()
        for line in run.cohp_header.summary_lines():
            emit(line)
        if run.outcar_electron_count is not None:
            n_elec, magnetization = run.outcar_electron_count
            emit(f"VASP: number of electron {n_elec:14.7f}  magnetization {magnetization:14.7f}")
        if run.mid_gap is not None:
            g = run.mid_gap
            emit(f"{color.RED}Non-metallic system (HOMO {g['homo']:.2f} eV, LUMO {g['lumo']:.2f} eV, "
                 f"gap {g['gap']:.2f} eV): the pDOS is integrated up to the middle of the gap,{color.OFF}")
            emit(f"{color.RED}{g['shift']:+.2f} eV from the Fermi level of VASP ({g['e_fermi']:.2f} eV), "
                 f"and not up to the Fermi level itself. Use --ef-no-mid-gap to keep VASP's value.{color.OFF}")
        sigma_lobster = read_lobster_smearing(run.lobster_dir)
        sigma_in = run.control.gaussian_width
        if run.gaussian_mode == "lobster":
            emit(f"Gaussian smearing width: {sigma_in:g} eV, read from LOBSTER.")
        elif run.gaussian_mode == "value" and sigma_lobster is not None and abs(sigma_lobster - sigma_in) > 1e-9:
            emit(f"{color.RED}Warning: GAUSSIAN ({sigma_in:g} eV) in {control_file.name} differs from "
                 f"the Gaussian smearing used by LOBSTER ({sigma_lobster:g} eV).{color.OFF}")
        settings = lobster_settings_lines(run.lobster_dir)
        if settings:
            emit()
            for line in settings:
                emit(line)

        emit()
        run.cohp_coop_profiles, run.timings["compute_cohp_coop"] = run._timed_step(
            "Calc COHP/COOP", run.compute_cohp_coop_profiles
        )
        title = "COHP/COOP" if run.compute_coop else "COHP"
        if run.cobi_data is not None:
            title += " & COBI"
        for line in _banner(f"{title} analyses"):
            emit(line)
        for k, df in run.cohp_coop_profiles.items():
            integ = df.attrs["integrated"]
            spec = run.control.analysis_specs[k - 1]
            n_pairs = df.attrs["n_selected_pairs"]
            emit(f" {k}: {df.attrs['comment']}")

            def _tag(sym: str, core: bool, surface: bool) -> str:
                return f"{sym.upper():<2} [{'C' if core else 'S' if surface else ' '}]"

            pair_word = "pair" if n_pairs == 1 else "pairs"
            emit(f"  {spec.r_from:4.2f} <= {_tag(spec.type1, spec.core1, spec.surface1)} - "
                 f"{_tag(spec.type2, spec.core2, spec.surface2)} <= {spec.r_to:6.2f}"
                 f"   ({n_pairs} {pair_word})")
            if spec.bridging is not None and spec.boundto is None:
                emit(f"  mu_n of {spec.type2.upper()} = {spec.bridging}")
            elif spec.boundto is not None:
                emit(f"  Selection of {spec.type2.upper()} atoms bound to {spec.boundto} atoms, "
                     f"with mu_n = {spec.boundto_n} (criterion: R <= {spec.boundto_r:6.2f})")
            emit(_cohp_line("calc", integ['cohp_calc'], integ['cohp_calc_per_interaction']))
            emit(_cohp_line("read", integ['cohp_read'], integ['cohp_read_per_interaction']))
            if "cobi_read" in integ:
                emit(_cobi_line(integ['cobi_read'], integ['cobi_read_per_interaction'],
                                integ['cohp_read'], n_pairs))
            if run.compute_coop:
                emit(f"Integrated COOP (calc): {integ['coop_calc']:8.2f} e ({integ['coop_calc_per_interaction']:8.2f} e/pair)")
                emit(f"Integrated COOP (read): {integ['coop_read']:8.2f} e ({integ['coop_read_per_interaction']:8.2f} e/pair)")

        if run.doe_data is not None:
            emit()
            emit(_band_energy_line(run.doe_data))
        emit()
        _, run.timings["read_dos"] = run._timed_step("Read DOS", run.read_dos)
        run.optimise_gaussian()
        emit()
        for line in gaussian_summary_lines(run):
            emit(line)
        run.pdos_profiles, run.timings["compute_pdos"] = run._timed_step(
            "Calc pDOS", run.compute_pdos
        )
        for line in _banner("pDOS analyses"):
            emit(line)
        emit("BandC_F0 and BandW_F0 related to E_Fermi")
        e_fermi = run.cohp_header.e_fermi
        polarized = run.cohp_header.n_spin == 2
        spins = ("alpha", "beta") if polarized else ("alpha",)
        def emit_grey(text: str) -> None:
            emit(f"{GREY}{text}{color.OFF}")

        for k, df in run.pdos_profiles.items():
            all_bm = df.attrs["band_metrics"]
            n_atoms_real = len(df.attrs.get("fragment_atoms") or []) or df.attrs["n_atoms"]
            emit(f"  {k}: {df.attrs['comment']}")
            for spin in spins + (("sum",) if polarized else ()):
                bm = all_bm[spin]
                out = emit_grey if polarized and spin != "sum" else emit
                bcf = bm["band_center_fermi_window"]
                i_dos_ef = bm["integrated_dos_fermi"]
                i_dos_efs = bm["integrated_dos_smearing"]
                tag = f"{'a+b' if spin == 'sum' else spin:<5} " if polarized else ""
                pad = " " * len(tag)
                out(f"     {tag}BandC_F = {bcf:7.2f} eV   BandC_F0 = {bcf - e_fermi:7.2f} eV   "
                     f"BandW_F0 = {bm['bandwidth_fermi_window']:7.2f} eV^2")
                if bm["band_center_conduction"] == bm["band_center_conduction"]:
                    out(f"     {' ' * len(tag)}Conduction (empty states of the window): "
                         f"BandC_C0 = {bm['band_center_conduction'] - e_fermi:7.2f} eV   "
                         f"BandW_C0 = {bm['bandwidth_conduction']:7.2f} eV^2")
                if args.print_wo_smearing:
                    out(f"     {pad}Int.(>EF         ) = {i_dos_ef:6.2f}  "
                         f"({i_dos_ef / n_atoms_real:6.2f} /atom [{n_atoms_real:3d} at])")
                out(f"     {pad}Int.(>EF+smearing) = {i_dos_efs:6.2f}  "
                     f"({i_dos_efs / n_atoms_real:6.2f} /atom [{n_atoms_real:3d} at])")
                if isinstance(k, int) and spin != "sum":
                    custom = run.custom_band_window(k, spin=spin)
                    if custom is not None:
                        out(f"     {pad}Custom window [{custom['e_min']:7.2f} eV, {custom['e_max']:7.2f} eV]: "
                             f"BandC = {custom['band_center']:7.2f} eV   BandW = {custom['bandwidth']:7.2f} eV^2   "
                             f"Int. = {custom['integrated_dos']:6.2f}")
                        if "target" in custom:
                            reached_note = "" if custom["reached"] else "  (not reached -- window may be too narrow)"
                            out(f"     {pad}  SEARCH4 target: {custom['target'] / n_atoms_real:6.2f} /atom{reached_note}")
            if polarized:
                split_f = all_bm["alpha"]["band_center_fermi_window"] - all_bm["beta"]["band_center_fermi_window"]
                line = f"     alpha - beta: BandC_F = BandC_F0 = {split_f:+7.2f} eV"
                if isinstance(k, int):
                    ca = run.custom_band_window(k, spin="alpha")
                    cb = run.custom_band_window(k, spin="beta")
                    if ca is not None and cb is not None:
                        line += f"   Custom BandC = {ca['band_center'] - cb['band_center']:+7.2f} eV"
                emit(line)

        run.charges = run.compute_charges_magnetic_moments()
        run.fragment_charges = run.compute_fragment_charges()
        run.fragment_bonds = run.compute_fragment_bonds()
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        print(f"error: {exc}")
        print("Run 'selectlobster --help' for usage.")
        return 1

    emit()
    atoms_table = atom_descriptor_table(run)
    emit(format_atomic_population_table(
        run.charges, atoms_table, show_wo_smearing=args.print_wo_smearing))
    for line in bond_order_coverage_lines(atoms_table):
        emit(line)
    for line in oxidation_score_sum_lines(run, atoms_table):
        emit(line)
    for line in charge_anomaly_lines(run):
        emit(line)
    emit()
    emit()
    emit(format_electron_summary(run))
    vasp_mag = run.outcar_electron_count[1] if run.outcar_electron_count is not None else None
    magmom_table = format_magnetic_moment_table(
        run.charges, show_wo_smearing=args.print_wo_smearing, vasp_magnetization=vasp_mag)
    if magmom_table is not None:
        emit()
        emit(magmom_table)
    if run.fragment_charges is not None:
        emit()
        emit(format_fragment_table(run.fragment_charges, show_wo_smearing=args.print_wo_smearing))
    if run.fragment_bonds is not None:
        emit()
        emit(format_fragment_bond_table(run.fragment_bonds))

    emit()
    for line in jmol_coupling_lines(run):
        emit(line)

    # Written unconditionally, directly into --lobster-dir (the resolved
    # input directory -- the same one COHPCAR etc. were read from, so this
    # also works when --lobster-dir points at a .zip): one wide CSV per
    # category (not one per set), the charges/jMol .dat files, and the
    # fragment-charges table if there is one. No separate "-o" needed.
    write_jmol_data_files(run, out_dir)
    build_cohp_coop_csv(run).to_csv(out_dir / "cohp_coop.csv", index=False)
    build_pdos_csv(run).to_csv(out_dir / "pdos.csv", index=False)
    # Charges and magnetic moments: plain whitespace-separated .dat files
    # (not comma-separated .csv), matching the convention of LOBSTER's own
    # output files.
    run.charges.to_csv(out_dir / "charges.dat", index=False, sep=" ")
    if run.fragment_charges is not None:
        run.fragment_charges.to_csv(out_dir / "fragment_charges.dat", index=False, sep=" ")
    atoms_table.to_csv(out_dir / "atom_descriptors.csv", float_format="%.6f")
    if args.atom_table:
        emit()
        for line in _banner("Per-atom descriptors"):
            emit(line)
        emit(format_atom_table(atoms_table))
    emit()
    emit(f"Output files written to {out_dir}")

    if args.convergence:
        emit()
        emit(format_convergence_report(run))

    if args.dband_scan:
        emit()
        emit(format_band_center_scan(run))

    exit_code = 0
    mo_error = ""
    asked_mo = bool(args.mo or args.pmo)
    do_mo = asked_mo or (not args.no_mo and mo_inputs_available(run.lobster_dir, args.mo_file))
    if state is not None:
        state["do_mo"] = do_mo
    if do_mo:
        emit()
        for line in _banner("Molecular orbitals"):
            emit(line)
        try:
            run.mos, run.timings["read_mos"] = run._timed_step(
                "Read MOs", lambda: run.compute_mos(coefficient_file=args.mo_file)
            )
            report, run.timings["report_mos"] = run._timed_step(
                "Analyse MOs",
                lambda: mo_report_lines(run.mos, threshold=args.tmo, print_coefficients=args.pmo),
            )
            for line in report:
                emit(line)

            def write_all_molden() -> list[Path]:
                paths = []
                for ik in range(run.mos.kpoints.shape[0]):
                    mlf = out_dir / f"MOs_K-{ik + 1:03d}.mlf"
                    write_molden(run.mos, run.structure, mlf, kpoint=ik)
                    paths.append(mlf)
                return paths

            paths, run.timings["write_molden"] = run._timed_step("Write Molden files", write_all_molden)
            for mlf in paths:
                emit(f"Molden file written to {mlf}")
            for item in jmol_mo_script_items(run, out_dir):
                emit(f"Jmol: jmol -s {item['file']}   (or: jmol -j \"script ./{item['file']}\")")
        except (OSError, ValueError, KeyError, IndexError) as exc:
            emit()
            if asked_mo:
                emit(f"{color.RED}error (MOs): {exc}{color.OFF}")
                exit_code = 1
                mo_error = str(exc)
            else:  # switched on by the presence of the files: a failure is only a note
                emit(f"Molecular orbitals skipped ({exc}). Use --no-mo to silence this.")
                run.mos = None
                if state is not None:
                    state["do_mo"] = False

    if args.plots:
        emit()
        for line in _banner("Plots"):
            emit(line)
        try:
            plot_pdos_cohp_html(run).write_html(out_dir / "pdos_cohp.html")
            emit(f"HTML plot written to {out_dir / 'pdos_cohp.html'}")
        except ImportError:
            emit("warning: --plots requires plotly ('pip install plotly'); "
                 "the HTML plot was not written.")
        try:
            pdos_keys = [k for k in run.pdos_profiles if k != "total"]
            cohp_keys = list(run.cohp_coop_profiles) or None
            fig, _ = plot_pdos_cohp_figure(run, pdos_keys=pdos_keys, cohp_keys=cohp_keys)
            fig.savefig(out_dir / "pdos_cohp.svg")
            # Also write the actual, editable matplotlib code (not just the
            # rendered figure): it reads cohp_coop.csv/pdos.csv (already
            # written above) and reproduces this exact plot, so it can be
            # opened and tweaked by hand.
            write_pdos_cohp_plot_script(
                run, out_dir / "plot_pdos_cohp.py", out_dir,
                pdos_keys=pdos_keys, cohp_keys=cohp_keys,
            )
            emit(f"Combined matplotlib figure written to {out_dir / 'pdos_cohp.svg'}")
            emit(f"Editable matplotlib script written to {out_dir / 'plot_pdos_cohp.py'}")
        except ImportError:
            emit("warning: --plots requires matplotlib ('pip install matplotlib'); "
                 "the combined figure was not written.")

    if args.log is not None:
        log_path = (
            out_dir / (args.lobster_dir.resolve().name + ".log")
            if args.log is True else args.log
        )
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\nLog written to {log_path}")

    if state is not None:
        state.update(run=run, atoms_table=atoms_table, out_dir=out_dir, mo_error=mo_error)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
