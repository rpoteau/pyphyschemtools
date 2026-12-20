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
import re
import shlex
import shutil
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

def _write_xyz_cif_if_missing(contcar_path: Path, structure=None, atoms=None) -> None:
    """Write ``CONTCAR.xyz`` and ``CONTCAR.cif`` next to `contcar_path`,
    from the pymatgen ``Structure`` or ASE ``Atoms`` object already
    parsed by `AtomStructure.from_vasp` (whichever one succeeded) --
    only for whichever of the two files doesn't already exist, never
    overwriting one that's there. Convenience output only (e.g. for
    opening the structure in Jmol alongside the jMol coupling recall
    scripts); best-effort, so a write failure here never breaks the run.
    """
    xyz_path = contcar_path.parent / "CONTCAR.xyz"
    cif_path = contcar_path.parent / "CONTCAR.cif"
    if xyz_path.exists() and cif_path.exists():
        return
    written = []
    try:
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
        )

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


def _warn_control_file(message: str) -> None:
    """Print a non-fatal control-file parsing warning, in red, to stderr.

    Used for a control-file syntax slip (a misspelled keyword, say)
    that doesn't prevent the rest of the line -- or the run -- from
    being processed: the line's recognised tokens are still applied,
    and only the ones that weren't understood are flagged.
    """
    print(f"\033[91mWarning: {message}\033[0m", file=sys.stderr)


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
    set_emin: float | None = None
    set_emax: float | None = None
    int_emin: str | None = None
    int_emax: str | None = None
    search4_target: float | None = None
    legend: str | None = None
    plot_band_center: bool = False
    plot_band_width: bool = False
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
            return np.array(self.explicit_list, dtype=int)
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
        return np.arange(self.at1, self.at2 + 1)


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
        directive. None if absent: `SelectLobster.read_inputs` then takes
        the value used by LOBSTER (``lobsterout``/``lobsterin``).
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
        self.plot_emin: float | None = None
        self.plot_emax: float | None = None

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
        self = cls()
        for raw_line in _read_lines(path):
            line = _strip_inline_comment(raw_line).strip()
            if not line or line.startswith("!"):
                continue
            tokens = _tokenize(line)
            if not tokens:
                continue
            key = tokens[0].upper()
            if key == "GAUSSIAN":
                self.gaussian_width = float(tokens[1])
            elif key == "ZEFF":
                self.zeff[tokens[1].upper()] = float(tokens[2])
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
        return self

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
                spec.alpha = float(tokens[k + 1]) / 100.0; k += 2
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
        return PdosSpec(comment=_display_comment(line), add_refs=refs, color=color, legend=legend, alpha=alpha)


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
    i_dos_ef = _trapezoid(dos, n_f) * d_e / 2.0
    i_dos_efs = _trapezoid(dos, n_fs) * d_e / 2.0
    return {
        "band_center_fermi_window": bc_f, "band_center": bc,
        "bandwidth_fermi_window": bw_f, "bandwidth": bw,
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
    ) -> None:
        lobster_dir = _extract_zip_if_needed(Path(lobster_dir))
        # COOP is never plotted (COHP is the only property actually used --
        # see read_cohp_coop/compute_cohp_coop_profiles); reading/computing
        # it at all is opt-in.
        self.compute_coop = compute_coop
        # --diff reference: ignore the atoms of the control file that the structure lacks
        self.clip_to_structure = False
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
        self.total_dos: np.ndarray | None = None
        self.atom_blocks: list[DoscarAtomBlock] | None = None
        self.cohp_coop_profiles: dict[int, pd.DataFrame] = {}
        self.pdos_profiles: dict[int, pd.DataFrame] = {}
        self.charges: pd.DataFrame | None = None
        self.fragment_charges: pd.DataFrame | None = None
        self.outcar_electron_count: tuple[float, float] | None = None
        self.ef_mid_gap = ef_mid_gap
        self.gaussian_from_input = True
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
        # control file is parsed once GAUSSIAN is known, so headers can use the right smearing width
        self.read_control()
        self.gaussian_from_input = self.control.gaussian_width is not None
        if not self.gaussian_from_input:
            sigma = read_lobster_smearing(self.lobster_dir)
            if sigma is None:
                raise FileNotFoundError(
                    "no GAUSSIAN directive in the control file and no Gaussian smearing "
                    f"width found in lobsterout or lobsterin in {self.lobster_dir}: "
                    "add the missing file or a 'GAUSSIAN width' line to the control file."
                )
            self.control.gaussian_width = sigma
        if self.clip_to_structure:
            for spec in self.control.pdos_specs:
                spec.max_atom = self.structure.n_atoms
        self.read_outcar_summary()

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
        if not same or not np.allclose(header.energies, ref.energies):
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

    def per_atom_band_center_f(self, k: int, spin: str = "alpha") -> np.ndarray:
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
            out[i] = _band_metrics(dos, header)["band_center_fermi_window"]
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
                    no_smear = _trapezoid(dos_band, n_f) * d_e / 2.0
                    smear = _trapezoid(dos_band, n_fs) * d_e / 2.0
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
        self.cohp_coop_profiles, self.timings["compute_cohp_coop"] = self._timed_step(
            "Calc COHP/COOP", self.compute_cohp_coop_profiles
        )
        _, self.timings["read_dos"] = self._timed_step("Read DOS", self.read_dos)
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
    sigma = sigma_lobster if sigma_lobster is not None else sigma_in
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
    if sigma_lobster is not None and abs(sigma_lobster - sigma_in) > 1e-9:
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


def _jmol_section(title: str, data_file: str, lo: float, hi: float) -> list[str]:
    """One Jmol recall block: a title, underline, color gradient, the
    ``load()``/``color atoms`` command (with its ``RANGE``), and the label
    offset -- same four-line shape for both Mulliken charges and band
    centers.
    """
    return [
        f" {title}",
        f" {'-' * len(title)}",
        "",
        f" {_JMOL_COLOR_GRADIENT}",
        f' {{*}}.partialCharge = load("{data_file}") ; color atoms property '
        f'partialcharge "colorcharge" RANGE {lo:.2f} {hi:.2f} ; label %3.2P;',
        " color label yellow ; font label 24 ; set labeloffset 7 0;",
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
    return lines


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
    return items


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
        lines = [f'load "{structure}";']
        lines += [t.strip() for t in _jmol_section(item["title"], item["data_file"], item["lo"], item["hi"])
                  if t.strip() and not t.strip().startswith("-")]
        lines[1] = "# " + lines[1]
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
    ax_cobi = None
    if with_cobi:
        fig, (ax_cohp, ax_cobi, ax_pdos) = plt.subplots(
            1, 3, sharey=True, figsize=figsize or (12.0, 7.0), layout="constrained",
            gridspec_kw={"width_ratios": (width_ratios[0], width_ratios[0], width_ratios[1]),
                         "wspace": 0.04},
        )
    elif cohp_keys:
        fig, (ax_cohp, ax_pdos) = plt.subplots(
            1, 2, sharey=True, figsize=figsize or (9.0, 7.0), layout="constrained",
            gridspec_kw={"width_ratios": width_ratios, "wspace": 0.04},
        )
    else:
        fig, ax_pdos = plt.subplots(1, 1, figsize=figsize or (9.0, 7.0), layout="constrained")
        ax_cohp = None

    if ax_cohp is not None:
        for i, k in enumerate(cohp_keys):
            cdf = run.cohp_coop_profiles[k]
            spec = run.control.analysis_specs[k - 1] if k <= len(run.control.analysis_specs) else None
            color = resolve_pdos_color(spec.color if spec is not None else None, i)
            fill_alpha = spec.alpha if spec is not None else 0.5
            ax_cohp.fill_betweenx(cdf["energy"], 0, cdf["cohp"], color=color, alpha=fill_alpha)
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
            ax_cobi.fill_betweenx(cdf["energy"], 0, cdf["cobi"], color=color, alpha=fill_alpha)
            ax_cobi.plot(cdf["cobi"], cdf["energy"], color=color, lw=0.8)
        ax_cobi.axvline(0, color="0.3", lw=0.6)
        ax_cobi.set_xlabel("COBI / eV$^{-1}$")

    ax_pdos.fill_betweenx(
        energy, envelope, total_curve, where=(total_curve >= envelope),
        interpolate=True, color="0.5", alpha=0.3,
    )
    ax_pdos.plot(total_curve, energy, color="black", lw=1.0, label="Total DOS")
    spin_key = "alpha" if run.cohp_header.n_spin == 1 else "sum"
    for i, k in enumerate(pdos_keys):
        spec = run.control.pdos_specs[k - 1] if isinstance(k, int) else None
        color = resolve_pdos_color(spec.color if spec is not None else None, i)
        fill_alpha = spec.alpha if spec is not None else 0.5
        df = run.pdos_profiles[k]
        curve = curves[k]
        ax_pdos.fill_betweenx(energy, 0, curve, color=color, alpha=fill_alpha)
        ax_pdos.plot(curve, energy, color=color, lw=0.6, label=label_of(df, k))
        if spec is not None and (spec.plot_band_center or spec.plot_band_width):
            # PLOTC/PLOTW on this set's PDOS directive: draw its (Fermi-window)
            # band center as a dashed line and/or its bandwidth as a shaded band
            # (+/- one standard deviation -- the square root of the variance
            # BandW_F0 is reported as), spanning both panels, in the set's color.
            bm = df.attrs["band_metrics"][spin_key]
            band_c = bm["band_center_fermi_window"]
            band_w = bm["bandwidth_fermi_window"] ** 0.5
            name = df.attrs.get("legend") or f"pdos #{k}"  # only the pDOS panel gets the legend entries
            for ax in (a for a in (ax_cohp, ax_cobi, ax_pdos) if a is not None):
                if spec.plot_band_width:
                    ax.axhspan(band_c - band_w, band_c + band_w, color=color, alpha=0.12, lw=0,
                               label=f"{name}, bandwidth (+/- 1 sigma)" if ax is ax_pdos else None)
                if spec.plot_band_center:
                    ax.axhline(band_c, color=color, lw=0.8, linestyle="--",
                               label=f"{name}, band center" if ax is ax_pdos else None)
    ax_pdos.axvline(0, color="0.3", lw=0.6)
    ax_pdos.set_xlabel("DOS / states eV$^{-1}$")
    if ax_cohp is None:
        ax_pdos.set_ylabel("E / eV")

    if show_fermi:
        for ax in (a for a in (ax_cohp, ax_cobi, ax_pdos) if a is not None):
            ax.axhline(e_fermi, color="firebrick", lw=2.0,
                       label="Fermi level" if ax is ax_pdos else None)
    ax_pdos.legend(fontsize=8, frameon=False, loc="lower right")

    lo = e_min if e_min is not None else (run.control.plot_emin if run.control.plot_emin is not None else float(energy.min()))
    hi = e_max if e_max is not None else (run.control.plot_emax if run.control.plot_emax is not None else float(energy.max()))
    ax_pdos.set_ylim(lo, hi)
    if e_min is not None or e_max is not None or run.control.plot_emin is not None or run.control.plot_emax is not None:
        for ax in (a for a in (ax_cohp, ax_cobi, ax_pdos) if a is not None):
            _fit_x_to_window(ax, lo, hi)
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
        band_center = band_width = None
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
        return {
            "key": k, "color": color, "alpha": alpha, "label": label, "band_label": band_label,
            "band_center": band_center, "band_width": band_width,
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
        f'"band_center": {e["band_center"]!r}, "band_width": {e["band_width"]!r}}}'
        for e in pdos_entries
    )
    with_cobi = bool(cohp_entries) and run.cobi_data is not None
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
# PLOTC/PLOTW; None otherwise.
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

# Fermi energy (eV), drawn as a horizontal reference line of width FERMI_LW (pt).
E_FERMI = {e_fermi!r}
FERMI_LW = 2.0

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

ax_cobi = None
if COHP_SETS and COBI_SHOWN:
    # Three panels sharing the energy axis: COHP, COBI (same width and colors)
    # and pDOS.
    fig, (ax_cohp, ax_cobi, ax_pdos) = plt.subplots(
        1, 3, sharey=True, figsize=(12.0, 7.0), layout="constrained",
        gridspec_kw={{"width_ratios": (1.3, 1.3, 1.0), "wspace": 0.04}},
    )
elif COHP_SETS:
    # The COHP panel is drawn wider than the pDOS panel, with a thin gap between
    # them, matching the published figures this layout is modeled on. layout=
    # "constrained" (rather than fig.tight_layout()) is what makes that small,
    # explicit gap actually stick instead of being silently re-adjusted.
    fig, (ax_cohp, ax_pdos) = plt.subplots(
        1, 2, sharey=True, figsize=(9.0, 7.0), layout="constrained",
        gridspec_kw={{"width_ratios": (1.3, 1.0), "wspace": 0.04}},
    )
else:
    fig, ax_pdos = plt.subplots(1, 1, figsize=(9.0, 7.0), layout="constrained")
    ax_cohp = None

# -- COHP panel (left) --
if ax_cohp is not None:
    for cohp_set in COHP_SETS:
        cohp_curve = cohp_df[cohp_set["col"]]
        ax_cohp.fill_betweenx(cohp_df["energy"], 0, cohp_curve, color=cohp_set["color"], alpha=cohp_set["alpha"])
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
        ax_cobi.fill_betweenx(cohp_df["energy"], 0, cobi_curve, color=cohp_set["color"], alpha=cohp_set["alpha"])
        ax_cobi.plot(cobi_curve, cohp_df["energy"], color=cohp_set["color"], lw=0.8)
    ax_cobi.axvline(0, color="0.3", lw=0.6)
    ax_cobi.set_xlabel("COBI / eV$^{{-1}}$")
    ax_cobi.axhline(E_FERMI, color="firebrick", lw=FERMI_LW)

# -- pDOS panel (right) --
# Total DOS: black line, with a gray fill limited to where the total curve sits
# ABOVE the envelope of the colored projections -- not shaded all the way down
# to the baseline, since that part is already shown by the projections below it.
ax_pdos.fill_betweenx(
    energy, envelope, total_curve, where=(total_curve >= envelope),
    interpolate=True, color="0.5", alpha=0.3,
)
ax_pdos.plot(total_curve, energy, color="black", lw=1.0, label="Total DOS")

for pdos_set, curve in zip(PDOS_SETS, pdos_curves):
    ax_pdos.fill_betweenx(energy, 0, curve, color=pdos_set["color"], alpha=pdos_set["alpha"])
    ax_pdos.plot(curve, energy, color=pdos_set["color"], lw=0.6, label=pdos_set["label"])
    # PLOTC/PLOTW on this set's PDOS directive: a dashed band-center line and/or
    # a shaded +/- one standard deviation band, in the set's own color, across
    # all panels; only the pDOS panel gets the legend entries.
    for ax in (a for a in (ax_cohp, ax_cobi, ax_pdos) if a is not None):
        if pdos_set["band_width"] is not None:
            center, half_width = pdos_set["band_width"]
            ax.axhspan(center - half_width, center + half_width, color=pdos_set["color"], alpha=0.12, lw=0,
                       label=pdos_set["band_label"] + ", bandwidth (+/- 1 sigma)" if ax is ax_pdos else None)
        if pdos_set["band_center"] is not None:
            ax.axhline(pdos_set["band_center"], color=pdos_set["color"], lw=0.8, linestyle="--",
                       label=pdos_set["band_label"] + ", band center" if ax is ax_pdos else None)

ax_pdos.axvline(0, color="0.3", lw=0.6)
ax_pdos.axhline(E_FERMI, color="firebrick", lw=FERMI_LW, label="Fermi level")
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
    for ax in (a for a in (ax_cohp, ax_cobi, ax_pdos) if a is not None):
        fit_x_to_window(ax, y_lo, y_hi)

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
            "# Commands to show an orbital: mo 25;  mo fill nomesh translucent 0.4;  mo HOMO;  mo LUMO;  mo cutoff 0.02;  mo color red blue;",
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
    """Expand ``"5"`` or ``"1-13"`` into a list of 1-indexed atom numbers."""
    m = re.fullmatch(r"(\d+)(?:-(\d+))?", token)
    if m is None:
        raise ValueError(f"cannot read the atom range {token!r}")
    first = int(m.group(1))
    last = int(m.group(2)) if m.group(2) else first
    if last < first:
        raise ValueError(f"descending atom range {token!r}")
    return list(range(first, last + 1))


def read_atom_map(
    path: str | Path | None,
    ref_symbols: list[str],
    sys_symbols: list[str],
) -> np.ndarray:
    """Match the atoms of a system with those of the reference.

    The file has two columns, the atoms of the system and the atoms of the
    reference, each a number or a range such as ``1-13``; two ranges must
    have the same length and are matched in order. A ``-`` in the second
    column marks atoms without counterpart. Comments start with ``!`` or
    ``#``. An atom of the system that is not listed is matched with the
    reference atom of the same number, unless that number is already used,
    which is an error; atoms beyond the size of the reference are left
    unmatched.

    Parameters
    ----------
    path : str or Path or None
        Mapping file; None means the identity mapping.
    ref_symbols : list of str
        Element symbols of the reference.
    sys_symbols : list of str
        Element symbols of the system.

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
            tokens = line.split()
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
        if listed[s - 1] or s > n_ref:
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
            + f". Add or correct {_ATOMMAP_NAME}."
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
    return table


def _diff_pairs(run: "SelectLobster", spec_index: int, to_ref: dict[int, int] | None) -> dict:
    """Selected pairs of one cohpGenerator line, keyed by reference atoms.

    The value is -ICOHP summed over spins, so bonding is positive. A key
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
        if to_ref is None:
            key = tuple(sorted((i1, i2)))
        else:
            r1, r2 = to_ref.get(i1, 0), to_ref.get(i2, 0)
            key = tuple(sorted((r1, r2))) if r1 and r2 else ("new",) + tuple(sorted((i1, i2)))
        groups.setdefault(key, []).append((dist, value))
    pairs = {}
    for key, items in groups.items():
        for rank, (dist, value) in enumerate(sorted(items)):
            pairs[key + (rank,)] = (dist, value)
    return pairs


def _load_diff_run(directory: Path, control: Path, structure: Path,
                   core_surface: Path | None, label: str,
                   is_reference: bool = False) -> "SelectLobster":
    """Run the standard pipeline on one directory, keeping only the notes.

    For a reference, the atoms of the control file that it does not have
    (adsorbate atoms in a bare cluster) are ignored."""
    import contextlib
    import io

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        run = SelectLobster(
            structure_file=structure, control_file=control, lobster_dir=directory,
            core_surface_file=core_surface, auto_run=False,
        )
        run.clip_to_structure = is_reference
        run.run()
    for line in buffer.getvalue().splitlines():
        if "Note:" in line:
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


def _make_ref_context(ref_dir: Path, control: Path, structure: Path,
                      core_surface: Path | None) -> _RefContext:
    """Run the pipeline on a reference folder and prepare what --diff compares."""
    label = ref_dir.name or "Ref"
    ref = _load_diff_run(ref_dir, control, structure, core_surface, label, is_reference=True)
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

    return _RefContext(
        label=label, run=ref, fragments=fragments, frag_atoms=frag_atoms, plotc=plotc,
        plotc_atoms=plotc_atoms, table=_diff_atom_table(ref, plotc), n_specs=n_specs,
        pairs={k: _diff_pairs(ref, k, None) for k in range(n_specs)},
        set_name=set_name, spec_name=spec_name,
    )


def _diff_one(ctx: _RefContext, sys_dir: Path, label: str, tag: str, reaction,
              energies, control: Path, structure: Path, out: Path) -> dict:
    """Compare one system with its reference and write its files; return its summary row."""
    ref, ref_label, fragments = ctx.run, ctx.label, ctx.fragments
    frag_atoms, plotc, plotc_atoms = ctx.frag_atoms, ctx.plotc, ctx.plotc_atoms
    ref_table, n_specs, ref_pairs = ctx.table, ctx.n_specs, ctx.pairs
    set_name, spec_name = ctx.set_name, ctx.spec_name
    run = _load_diff_run(sys_dir, control, Path(structure), None, label)
    map_file = next(
        (f for f in (sys_dir / f"atommap_{ref_label}.dat", sys_dir / _ATOMMAP_NAME) if f.exists()),
        None,
    )
    mapping = read_atom_map(map_file, ref.structure.symbols, run.structure.symbols)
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
            print(f" {set_name(k):<22}{n:>6}{a:>11.2f}{b:>10.2f}{b - a:>+9.2f}")

    # pairs
    pair_rows = []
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
        row[f"dICOHP_common_{name}"] = d_sum
        row[f"ICOHP_new_{name}"] = s_new
        row[f"ICOHP_lost_{name}"] = s_lost
        per_pair = d_sum / len(common) if common else float("nan")
        print(f" {name:<24}{len(common):>7}{d_sum:>11.3f}{per_pair:>11.3f}"
              f"{len(new):>5}{s_new:>9.3f}{len(lost):>6}{s_lost:>10.3f}")
        for c in common:
            pair_rows.append((name, c[0], c[1], ref_k[c][0], sys_pairs[c][0],
                              ref_k[c][1], sys_pairs[c][1], sys_pairs[c][1] - ref_k[c][1]))
        for c in new:
            pair_rows.append((name, c[1], c[2], np.nan, sys_pairs[c][0],
                              np.nan, sys_pairs[c][1], np.nan))
        for c in lost:
            pair_rows.append((name, c[0], c[1], ref_k[c][0], np.nan,
                              ref_k[c][1], np.nan, np.nan))
    if pair_rows:
        _write_dat(pd.DataFrame(pair_rows, columns=[
            "selection", "atom1", "atom2", "dist_ref", "dist_sys",
            "mICOHP_ref", "mICOHP_sys", "delta"]).rename(
            columns={"mICOHP_ref": "-ICOHP_ref", "mICOHP_sys": "-ICOHP_sys"}),
            out / f"diff_{tag}_pairs.dat")

    # files and commands for Jmol, in the order of the system's atoms
    print()
    for line in _banner("jMol coupling (differences, system - reference)"):
        print(line)
    jmol_items = [("Mulliken charge difference", f"dCHARGESM_{tag}.dat", "d_q_mull"),
                  ("Loewdin charge difference", f"dCHARGESL_{tag}.dat", "d_q_loew"),
                  ("Magnetic moment difference", f"dMAGMOM_{tag}.dat", "d_magmom")]
    for k in plotc:
        jmol_items.append((f"Band center difference ({set_name(k)})",
                           f"dBC{k:03d}_{tag}.dat", f"d_bc{k}"))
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
        for text in _jmol_section(title, fname, bound, -bound):
            print(text)
        print()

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
    Files go to `output_dir`, the current directory by default.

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
        Where to write; the current directory by default.

    Returns
    -------
    int
        0 on success, 1 on a reported error.
    """
    out = Path(output_dir) if output_dir is not None else Path.cwd()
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

        first_ref = next((j[1] for j in jobs if j[1] is not None), None)
        control = Path(control)
        if not control.exists() and first_ref is not None and (first_ref / control).exists():
            control = first_ref / control
        control = control.resolve()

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
            summary_rows.append(
                _diff_one(ctx, sys_dir, label, tag, reaction, energies, control,
                          Path(structure), out)
            )

        pd.DataFrame(summary_rows).to_csv(out / "diff_summary.csv", index=False)
        print()
        print(f"Files written to {out}: diff_summary.csv and, for each system, "
              f"diff_<system>_atoms.dat, diff_<system>_pairs.dat and the d*_<system>.dat files for Jmol.")
    except (OSError, ValueError, ImportError, zipfile.BadZipFile) as exc:
        print(f"error: {exc}")
        return 1
    return 0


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
             "(e.g. EtAc-LOBSTER.log).",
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
             "folder followed by the system folders. The control file is "
             "written with the atom numbers of the reference; an optional "
             "atommap.dat in each system folder matches its atoms with the "
             "reference. Files are written in the current directory.",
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


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (also usable as a console-script, see pyproject.toml).

    The report opens in a window unless ``--t`` is given, no screen is
    available or the window module is missing; then it is printed.
    """
    args = _build_arg_parser().parse_args(argv)
    if args.diff:
        return run_diff(
            args.diff, control=args.control, structure=args.structure,
            core_surface=args.core_surface, reactions_file=args.reactions,
        )
    in_notebook = "ipykernel" in sys.modules
    if args.terminal or (in_notebook and not args.window):
        return _run_report(args)
    gui = _import_gui()
    if gui is None or not gui.display_available():
        print("selectlobster: no window available "
              + ("(select_lobster_gui.py not found)" if gui is None else "(no screen detected)")
              + ", printing the report.")
        return _run_report(args)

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


def _show_gui(gui, args, state: dict, text: str, code: int) -> int:
    """Build the pages from a finished run and show them."""
    run, out_dir = state["run"], state["out_dir"]
    name = run.lobster_dir.resolve().name
    notes = {"errors": [state["mo_error"]] if state.get("mo_error") else []}
    jmol_items = write_jmol_script_files(run, out_dir)
    mo_items = jmol_mo_script_items(run, out_dir) if state.get("do_mo") else []
    pages = [(
        "selectLOBSTER: " + name,
        gui.render_report_html(run, state["atoms_table"], gui.strip_ansi(text), notes, jmol_items=jmol_items,
                               mo_items=mo_items, mo_threshold=args.tmo, mo_error=state.get("mo_error", "")),
        out_dir / "selectlobster_report.html",
    )]
    for _, _, path in pages:
        print(f"selectlobster: page written to {path}")
    print("selectlobster: opening the report (use --t for the terminal report).")
    gui.show_windows(pages, use_window=not args.browser, config={
        "workdir": str(out_dir.resolve()), "script_name": gui.PLOT_SCRIPT_NAME,
        "jmol_files": [item["file"] for item in jmol_items + mo_items]})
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
        )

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
        if not run.gaussian_from_input:
            emit(f"Gaussian smearing width: {sigma_in:g} eV, read from LOBSTER "
                 f"(no GAUSSIAN directive in {control_file.name}).")
        elif sigma_lobster is not None and abs(sigma_lobster - sigma_in) > 1e-9:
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

        emit()
        _, run.timings["read_dos"] = run._timed_step("Read DOS", run.read_dos)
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

    emit()
    for line in jmol_coupling_lines(run):
        emit(line)

    # Written unconditionally, directly into --lobster-dir (the resolved
    # input directory -- the same one COHPCAR etc. were read from, so this
    # also works when --lobster-dir points at a .zip): one wide CSV per
    # category (not one per set), the charges/jMol .dat files, and the
    # fragment-charges table if there is one. No separate "-o" needed.
    out_dir = run.lobster_dir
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
