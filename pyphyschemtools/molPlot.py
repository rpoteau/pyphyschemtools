"""
############################################################
#         Static molecule-annotated scatter / histogram
############################################################

Publication-quality matplotlib overlays of 2D RDKit depictions on top
of scatter plots and histograms.

This module is a from-scratch replacement for `molplotly`
(https://github.com/wjm41/molplotly), which only offers hover-based
interactivity through a Dash server and is no longer maintained. Here
the goal is different and complementary: produce static, publication
quality figures (SVG/PNG) with molecule thumbnails embedded directly
in the plot, with no live kernel or server required.

An interactive (hover-based) counterpart, built on a Plotly
``FigureWidget`` and sharing the same rendering core
(:func:`mol_to_rgba_array`), is a natural second module; this one
focuses on the static, "ready to drop in a paper" use case:

- 2D scatter plots (e.g. PCA/UMAP/t-SNE of a chemical space), with
  points optionally connected by a line (ordered trajectories, reaction
  coordinates, etc.).
- Annotated histograms, with a handful of representative molecules
  pointing at their bin.

Design
------
The module is split into three layers so that a future interactive
(Plotly/ipywidgets) renderer can reuse the first two without
duplication:

1. Molecule rendering (:func:`mol_to_rgba_array`): SMILES/Mol -> RGBA
   image, cached.
2. Placement (:func:`_spread_offsets`): collision-avoidance for
   thumbnail placement around a set of anchor points.
3. Rendering engines: :func:`scatter_with_molecules` and
   :func:`histogram_with_molecules`, both matplotlib-based.

Example
-------
>>> import numpy as np
>>> from molPlot import scatter_with_molecules
>>> smiles = ["c1ccccc1", "CCO", "CC(=O)O", "c1ccc2ccccc2c1"]
>>> x, y = np.random.rand(4), np.random.rand(4)
>>> fig, ax = scatter_with_molecules(x, y, smiles, annotate_idx=[0, 2])
>>> fig.savefig("chemical_space.svg")
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.offsetbox import AnnotationBbox, OffsetImage, TextArea, VPacker

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

# `easy_rdkit` is pyphyschemtools' own SMILES/Mol wrapper (canonicalization,
# PubChem fetch, Lewis analysis...). molPlot defers to it rather than
# re-parsing SMILES on its own, so a molecule entered anywhere in the
# package (e.g. `easy_rdkit.from_cid(...)`) behaves the same way here. The
# relative import is what resolves once this module lives inside the
# pyphyschemtools package; the fallbacks keep the module usable standalone
# (e.g. during development, before it is wired into the package).
try:
    from .cheminformatics import easy_rdkit
except ImportError:
    try:
        from pyphyschemtools.cheminformatics import easy_rdkit
    except ImportError:
        easy_rdkit = None

__all__ = [
    "mol_to_rgba_array",
    "scatter_with_molecules",
    "histogram_with_molecules",
]

# ------------------------------------------------------------------
# 1. Molecule rendering
# ------------------------------------------------------------------

_RENDER_CACHE: dict[tuple, np.ndarray] = {}
_SVG_CACHE: dict[tuple, str] = {}

MolInput = "str | Chem.Mol | easy_rdkit"


def _to_mol_and_smiles(mol_input) -> tuple[Chem.Mol, str]:
    """Resolve a SMILES / ``Chem.Mol`` / ``easy_rdkit`` into ``(mol, smiles)``.

    A plain SMILES string is parsed through ``easy_rdkit`` when available,
    so it goes through the same canonicalization as the rest of
    pyphyschemtools (``easy_rdkit.canonicalize_smiles``); it falls back to
    plain RDKit parsing only when ``easy_rdkit`` could not be imported. An
    ``easy_rdkit`` instance is used as-is (``.mol``/``.smiles``), which also
    means a molecule already fetched from PubChem (``easy_rdkit.from_cid``,
    ``easy_rdkit.from_name``) can be passed straight through.

    Parameters
    ----------
    mol_input : str, rdkit.Chem.Mol, or easy_rdkit
        A SMILES string, an existing RDKit molecule (with or without 2D
        coordinates already computed), or an ``easy_rdkit`` instance.

    Returns
    -------
    mol : rdkit.Chem.Mol
        A molecule guaranteed to carry a 2D depiction.
    smiles : str
        The (canonical, when resolved through ``easy_rdkit``) SMILES, used
        as the cache key.
    """
    if easy_rdkit is not None and isinstance(mol_input, easy_rdkit):
        mol, smiles = mol_input.mol, mol_input.smiles
    elif isinstance(mol_input, str):
        if easy_rdkit is not None:
            smiles = easy_rdkit.canonicalize_smiles(mol_input)
            mol = Chem.MolFromSmiles(smiles)
        else:
            mol = Chem.MolFromSmiles(mol_input)
            if mol is None:
                raise ValueError(f"Invalid SMILES: {mol_input!r}")
            smiles = mol_input
    else:
        mol = mol_input
        smiles = Chem.MolToSmiles(mol)

    if mol.GetNumConformers() == 0:
        AllChem.Compute2DCoords(mol)
    return mol, smiles


def mol_to_rgba_array(
    mol_or_smiles,
    size: int = 180,
    highlight_atoms: Sequence[int] | None = None,
    highlight_color: tuple[float, float, float] = (1.0, 0.85, 0.3),
    line_width: float = 1.5,
    scaling: str = "fit_box",
    bond_length: float | None = None,
    padding: float = 0.08,
) -> np.ndarray:
    """Render a molecule to an RGBA array suitable for ``OffsetImage``.

    Results are cached on the full set of rendering parameters, so that
    re-plotting the same molecule with the same settings (e.g. across
    several figures) does not re-run the RDKit drawing code.

    Parameters
    ----------
    mol_or_smiles : str, rdkit.Chem.Mol, or easy_rdkit
        Molecule to render.
    size : int, optional
        Image side length in pixels (square canvas), by default 180.
    highlight_atoms : sequence of int, optional
        Atom indices to highlight (e.g. a reactive center), by default
        None.
    highlight_color : tuple of float, optional
        RGB color (0-1 range) used for the highlight, by default a
        soft yellow.
    line_width : float, optional
        Bond line width in the depiction, by default 1.5.
    scaling : {"fit_box", "fixed_bond_length"}, optional
        How a molecule's size relates to its neighbors, by default
        "fit_box":

        - "fit_box": each molecule is scaled independently to fill its
          own canvas as fully as ``padding`` allows (RDKit's own default
          behavior). A small molecule (ethanol) and a large one
          (ibuprofen) end up occupying the same visual space even
          though their actual sizes differ, which is usually what you
          want for a grid of unrelated molecules.
        - "fixed_bond_length": every molecule uses the same bond length
          (``bond_length``), the same consistency knob as
          ``easy_rdkit.draw_consistent_svg``. The largest molecule then
          fills its canvas and the others appear smaller in proportion,
          which is the right choice when relative molecular size is
          itself meaningful to show (e.g. a homologous series).
    bond_length : float, optional
        Fixed bond length (pixels), only used when
        ``scaling="fixed_bond_length"``. If None (default), scaled from
        ``size`` using the same ratio as ``draw_consistent_svg``'s own
        default (35 px bonds / 300 px panel). Ignored otherwise.
    padding : float, optional
        Fraction of the canvas left as empty margin around the molecule,
        by default 0.08 (RDKit's own default). Lower this to make a
        molecule fill more of its thumbnail box; raise it to shrink the
        molecule relative to the box.

    Returns
    -------
    numpy.ndarray
        An (size, size, 4) array of floats in [0, 1], with a
        transparent background, ready for
        ``matplotlib.offsetbox.OffsetImage``.
    """
    if scaling not in ("fit_box", "fixed_bond_length"):
        raise ValueError(f"scaling must be 'fit_box' or 'fixed_bond_length', got {scaling!r}")
    mol, smiles = _to_mol_and_smiles(mol_or_smiles)
    if scaling == "fixed_bond_length" and bond_length is None:
        bond_length = size * (35.0 / 300.0)
    cache_key = (
        smiles, size, tuple(highlight_atoms) if highlight_atoms else None,
        scaling, bond_length, padding,
    )
    if cache_key in _RENDER_CACHE:
        return _RENDER_CACHE[cache_key]

    drawer = rdMolDraw2D.MolDraw2DCairo(size, size)
    opts = drawer.drawOptions()
    opts.bondLineWidth = line_width
    if scaling == "fixed_bond_length":
        opts.fixedBondLength = bond_length
    opts.clearBackground = False  # keep alpha channel transparent
    opts.padding = padding

    if highlight_atoms:
        drawer.DrawMolecule(
            mol,
            highlightAtoms=list(highlight_atoms),
            highlightAtomColors={i: highlight_color for i in highlight_atoms},
        )
    else:
        drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    png_bytes = drawer.GetDrawingText()

    # Decode the PNG bytes to an (H, W, 4) float array in [0, 1] without
    # depending on Pillow being importable as a top-level dependency.
    image = plt.imread(_bytes_to_file_like(png_bytes), format="png")
    _RENDER_CACHE[cache_key] = image
    return image


def _bytes_to_file_like(data: bytes):
    """Wrap raw bytes in a BytesIO for ``plt.imread``."""
    import io

    return io.BytesIO(data)


def _mol_svg_fragment(
    mol_or_smiles,
    size: int = 180,
    highlight_atoms: Sequence[int] | None = None,
    highlight_color: tuple[float, float, float] = (1.0, 0.85, 0.3),
    line_width: float = 1.5,
    scaling: str = "fit_box",
    bond_length: float | None = None,
    padding: float = 0.08,
) -> str:
    """Render a molecule to a *vector* SVG fragment (RDKit's own paths).

    Mirrors :func:`mol_to_rgba_array` exactly (same options, same cache
    key shape) but keeps the drawing as RDKit's native SVG paths/text
    instead of rasterizing it to a PNG. Used by :func:`_maybe_save_fig`
    to splice true vector molecule depictions into a saved ``.svg``
    figure, in place of the embedded bitmap thumbnails used for on-screen
    layout -- so the final SVG stays sharp at any zoom level, including
    when edited in Illustrator/Inkscape, instead of embedding a raster
    image.

    Returns
    -------
    str
        The inner content of RDKit's ``<svg>...</svg>`` output (the
        outer ``<svg>`` wrapper and its opaque background removed), in
        its own native ``0 0 size size`` coordinate system.
    """
    if scaling not in ("fit_box", "fixed_bond_length"):
        raise ValueError(f"scaling must be 'fit_box' or 'fixed_bond_length', got {scaling!r}")
    mol, smiles = _to_mol_and_smiles(mol_or_smiles)
    if scaling == "fixed_bond_length" and bond_length is None:
        bond_length = size * (35.0 / 300.0)
    cache_key = (
        smiles, size, tuple(highlight_atoms) if highlight_atoms else None,
        scaling, bond_length, padding,
    )
    if cache_key in _SVG_CACHE:
        return _SVG_CACHE[cache_key]

    drawer = rdMolDraw2D.MolDraw2DSVG(size, size)
    opts = drawer.drawOptions()
    opts.bondLineWidth = line_width
    if scaling == "fixed_bond_length":
        opts.fixedBondLength = bond_length
    opts.clearBackground = False  # no opaque background rect
    opts.padding = padding

    if highlight_atoms:
        drawer.DrawMolecule(
            mol,
            highlightAtoms=list(highlight_atoms),
            highlightAtomColors={i: highlight_color for i in highlight_atoms},
        )
    else:
        drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    svg_text = drawer.GetDrawingText()

    import re

    match = re.search(r"<svg[^>]*>(.*)</svg>", svg_text, re.S)
    inner = match.group(1) if match else ""
    _SVG_CACHE[cache_key] = inner
    return inner


# ------------------------------------------------------------------
# 2. Collision-avoiding placement
# ------------------------------------------------------------------


def _spread_offsets(
    anchors: np.ndarray,
    base_offset: float,
    box_size: float,
    n_rings: int = 6,
    points_per_ring: int = 10,
    all_anchors: np.ndarray | None = None,
) -> list[tuple[float, float]]:
    """Assign non-overlapping (dx, dy) offsets (axes points) to anchors.

    A simple spiral/ring search: for each anchor, in order, the
    closest free slot on a set of concentric rings (in display
    "points" units) around it is picked, greedily, so thumbnail
    *boxes* (not just anchor points) do not overlap one another, nor
    sit directly on top of any data point.

    Parameters
    ----------
    anchors : numpy.ndarray, shape (n, 2)
        Anchors to annotate, in display ("points") units.
    base_offset : float
        Minimum offset radius (in points) from the anchor to the
        thumbnail's center; should be at least ``box_size / 2`` so the
        box does not sit on top of its own anchor.
    box_size : float
        Approximate thumbnail footprint (in points); used as the
        minimum center-to-center separation between any two placed
        boxes, and between a box and any other data point.
    n_rings : int, optional
        Number of concentric rings tried before giving up and using
        the farthest ring, by default 6.
    points_per_ring : int, optional
        Candidate angular positions per ring, by default 10.
    all_anchors : numpy.ndarray, shape (m, 2), optional
        All data points (not just the annotated ones), in the same
        display units, that boxes should also avoid covering. If None,
        only mutual box-box separation is enforced.

    Returns
    -------
    list of (float, float)
        One (dx, dy) offset per anchor, in points.
    """
    placed: list[tuple[float, float]] = []
    offsets: list[tuple[float, float]] = []
    min_sep = box_size * 1.05
    point_clearance = box_size * 0.6

    for anchor in anchors:
        chosen = None
        for ring in range(n_rings):
            radius = base_offset + box_size * 0.5 * ring
            for k in range(points_per_ring):
                angle = 2 * np.pi * k / points_per_ring + 0.37 * ring
                candidate = (anchor[0] + radius * np.cos(angle), anchor[1] + radius * np.sin(angle))
                ok = all(np.hypot(candidate[0] - p[0], candidate[1] - p[1]) >= min_sep for p in placed)
                if ok and all_anchors is not None:
                    ok = all(
                        np.hypot(candidate[0] - p[0], candidate[1] - p[1]) >= point_clearance
                        for p in all_anchors
                    )
                if ok:
                    chosen = (radius * np.cos(angle), radius * np.sin(angle))
                    placed.append(candidate)
                    break
            if chosen is not None:
                break
        if chosen is None:
            # Fall back to the outermost ring tried, even if crowded.
            radius = base_offset + box_size * 0.5 * n_rings
            chosen = (radius, radius)
            placed.append((anchor[0] + chosen[0], anchor[1] + chosen[1]))
        offsets.append(chosen)
    return offsets


def _fit_axes_to_artists(
    ax: Axes, artists: Sequence, pad_points: float = 18.0, n_iter: int = 5
) -> None:
    """Expand the axes view limits so every artist fits, unclipped.

    Grows (never shrinks) the current x/y limits so that the current
    data range *and* the bounding boxes of ``artists`` (e.g. the
    ``AnnotationBbox`` thumbnails) both fit inside the axes, with a
    small padding. This replaces guessing a headroom/margin in advance:
    it is computed from what was actually drawn.

    A thumbnail placed with ``boxcoords="offset points"`` is glued to
    its anchor by a *fixed pixel offset*, not a fixed data position: as
    the view limits are widened, the anchor's own pixel position moves
    (the same data range now covers more of the fixed-size axes
    rectangle), dragging the thumbnail with it. One shot of "measure
    then set" therefore does not generally converge in a single step;
    this iterates a few times, which converges quickly in practice
    since each adjustment is a contraction (widening the view always
    moves offset-anchored artists *away* from the edge they were
    overflowing).

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes whose view limits are adjusted.
    artists : sequence
        Artists (already added to ``ax``) whose rendered extent must
        fit inside the final view, e.g. a list of ``AnnotationBbox``.
    pad_points : float, optional
        Extra padding (in points) added around the union bounding box,
        by default 18.0 (generous enough to also clear a default-sized
        axes title placed afterward).
    n_iter : int, optional
        Number of measure-and-adjust passes, by default 5.
    """
    if not artists:
        return
    fig = ax.figure
    pad_px = pad_points / 72.0 * fig.dpi

    for _ in range(n_iter):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        corners_data = np.array([[xlim[0], ylim[0]], [xlim[1], ylim[1]]])
        corners_px = ax.transData.transform(corners_data)
        x0, y0 = corners_px.min(axis=0)
        x1, y1 = corners_px.max(axis=0)

        for artist in artists:
            bbox = artist.get_window_extent(renderer)
            x0, x1 = min(x0, bbox.x0), max(x1, bbox.x1)
            y0, y1 = min(y0, bbox.y0), max(y1, bbox.y1)

        x0, x1 = x0 - pad_px, x1 + pad_px
        y0, y1 = y0 - pad_px, y1 + pad_px

        inv = ax.transData.inverted()
        xd0, yd0 = inv.transform((x0, y0))
        xd1, yd1 = inv.transform((x1, y1))
        new_xlim = (min(xd0, xd1), max(xd0, xd1))
        new_ylim = (min(yd0, yd1), max(yd0, yd1))

        converged = np.allclose(new_xlim, xlim, rtol=1e-3, atol=1e-6) and np.allclose(
            new_ylim, ylim, rtol=1e-3, atol=1e-6
        )
        ax.set_xlim(*new_xlim)
        ax.set_ylim(*new_ylim)
        if converged:
            break


def _estimate_box_points(
    image_size_px: int, caption_lines: int = 0, caption_fontsize: float = 8.0,
) -> float:
    """Rough thumbnail footprint (points) for collision avoidance.

    ``image_size_px`` is, by convention, a size at a reference 100 dpi
    (see ``scatter_with_molecules``'s ``image_size_px``/``dpi``), so the
    on-canvas size in points is ``image_size_px * 72 / 100`` -- always,
    regardless of the actual rendering resolution (``dpi``), which only
    changes sharpness, never the displayed footprint.

    Parameters
    ----------
    image_size_px : int
        Displayed side length of the thumbnail, in pixels at the
        reference 100 dpi.
    caption_lines : int, optional
        Number of caption lines packed below the image (each adds a
        margin to the estimated footprint, scaled by ``caption_fontsize``),
        by default 0 (no caption). Use the longest caption's line count
        (``"\\n"``-split) so the single shared box-size estimate stays
        safe for every annotated point, not just single-line ones.
    caption_fontsize : float, optional
        Font size (points) the caption is drawn at, by default 8.0; the
        per-line margin scales with it (calibrated so 8pt gives the
        previous fixed 14pt margin).

    Returns
    -------
    float
        Estimated box side length, in points.
    """
    size_pt = image_size_px * 72.0 / 100.0
    return size_pt + 1.75 * caption_fontsize * caption_lines


def _splice_vector_molecules(svg_path, specs: list[dict]) -> bool:
    """Replace each embedded raster molecule thumbnail in a saved SVG with
    RDKit's own vector paths, in place.

    matplotlib's SVG backend embeds an ``OffsetImage`` as a base64 PNG
    inside an ``<image .../>`` element, positioned with an ``x``, ``y``,
    ``width``, ``height`` and ``transform`` that already encode its exact
    final location and size (after collision avoidance and axes
    autoscaling). Those same attributes are reused, unchanged, on a
    same-sized nested ``<svg viewBox="0 0 size size">`` holding RDKit's
    native paths/text instead -- so the replacement lands in exactly the
    same spot the bitmap occupied, but stays sharp at any zoom level.

    ``specs`` must list one dict per molecule thumbnail, in the exact
    order their ``AnnotationBbox`` artists were added to the axes
    (matplotlib emits ``<image>`` tags in that same order), each with the
    keys ``mol_or_smiles``, ``size`` and the same optional
    highlight/scaling keys as :func:`mol_to_rgba_array`.

    Returns
    -------
    bool
        True if the splice was applied. False if it was skipped (e.g.
        the number of embedded images in the file did not match
        ``len(specs)``, which would make a blind substitution unsafe) --
        the file is then left as saved, with raster thumbnails.
    """
    import re
    from pathlib import Path

    path = Path(svg_path)
    text = path.read_text()
    image_re = re.compile(
        r'<image[^>]*?xlink:href="[^"]*"[^>]*?transform="([^"]*)"[^>]*?'
        r'x="([^"]*)"[^>]*?y="([^"]*)"[^>]*?width="([^"]*)"[^>]*?height="([^"]*)"[^>]*?/>'
    )
    matches = list(image_re.finditer(text))
    if len(matches) != len(specs):
        print(
            f"molPlot: expected {len(specs)} embedded molecule thumbnail(s) in "
            f"the saved SVG but found {len(matches)}; leaving it with raster "
            "thumbnails (vector substitution skipped)."
        )
        return False

    pieces = []
    last_end = 0
    for match, spec in zip(matches, specs):
        transform, x, y, width, height = match.groups()
        inner = _mol_svg_fragment(
            spec["mol_or_smiles"],
            size=spec["size"],
            highlight_atoms=spec.get("highlight_atoms"),
            highlight_color=spec.get("highlight_color", (1.0, 0.85, 0.3)),
            scaling=spec.get("scaling", "fit_box"),
            bond_length=spec.get("bond_length"),
            padding=spec.get("padding", 0.08),
        )
        replacement = (
            f'<g transform="{transform}">'
            f'<svg x="{x}" y="{y}" width="{width}" height="{height}" '
            f'viewBox="0 0 {spec["size"]} {spec["size"]}" preserveAspectRatio="xMidYMid meet">'
            f"{inner}</svg></g>"
        )
        pieces.append(text[last_end:match.start()])
        pieces.append(replacement)
        last_end = match.end()
    pieces.append(text[last_end:])
    path.write_text("".join(pieces))
    return True


def _maybe_save_fig(
    fig: Figure, save_fig: str | None, svg_mol_specs: list[dict] | None = None
) -> None:
    """Save ``fig`` to ``save_fig`` if given, preferring pyphyschemtools' own.

    Tries ``core.save_fig`` first (relative, then absolute import), which
    creates missing directories, defaults to ``bbox_inches="tight"`` and
    prints a confirmation; falls back to a plain ``fig.savefig`` with the
    same two defaults when pyphyschemtools is not importable (e.g. this
    module used standalone, outside the package).

    When ``save_fig`` ends in ``.svg`` and ``svg_mol_specs`` is given, the
    embedded raster molecule thumbnails are swapped for true RDKit vector
    paths after saving (see :func:`_splice_vector_molecules`), so the
    figure stays fully vector -- the molecules included -- rather than
    bitmaps wrapped in an SVG container.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    save_fig : str or None
        Destination path; nothing is saved if None.
    svg_mol_specs : list of dict, optional
        One entry per molecule thumbnail actually drawn, in insertion
        order; see :func:`_splice_vector_molecules`. Ignored unless
        ``save_fig`` ends in ``.svg``.
    """
    if save_fig is None:
        return
    try:
        from .core import save_fig as _t4p_save_fig
    except ImportError:
        try:
            from pyphyschemtools.core import save_fig as _t4p_save_fig
        except ImportError:
            _t4p_save_fig = None
    if _t4p_save_fig is not None:
        _t4p_save_fig(save_fig, fig=fig)
    else:
        from pathlib import Path

        path = Path(save_fig)
        if path.parent:
            path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to: {path}")

    if svg_mol_specs and str(save_fig).lower().endswith(".svg"):
        _splice_vector_molecules(save_fig, svg_mol_specs)


# ------------------------------------------------------------------
# 3. Rendering engines
# ------------------------------------------------------------------


def scatter_with_molecules(
    x: Sequence[float],
    y: Sequence[float],
    smiles: Sequence[str | Chem.Mol],
    annotate_idx: Iterable[int] | None = None,
    captions: Sequence[str] | None = None,
    connect: bool = False,
    image_size_px: int = 60,
    dpi: float = 300.0,
    offset_points: float | None = None,
    box_xy: Sequence[tuple[float, float]] | None = None,
    box_edgecolor: str = "0.4",
    mol_scaling: str = "fit_box",
    mol_bond_length: float | None = None,
    mol_padding: float = 0.08,
    highlight_atoms: Sequence[Sequence[int] | None] | None = None,
    highlight_color: tuple[float, float, float] = (1.0, 0.85, 0.3),
    caption_fontsize: float = 8.0,
    caption_color: str = "black",
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    xlim: tuple[float | None, float | None] | None = None,
    ylim: tuple[float | None, float | None] | None = None,
    save_fig: str | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    scatter_kwargs: dict | None = None,
    line_kwargs: dict | None = None,
    **kwargs,
) -> tuple[Figure, Axes]:
    """2D scatter plot with molecule thumbnails pinned to selected points.

    Parameters
    ----------
    x, y : sequence of float
        Point coordinates (e.g. two PCA/UMAP/t-SNE components).
    smiles : sequence of str or rdkit.Chem.Mol
        One molecule per point (SMILES string or RDKit ``Mol``).
    annotate_idx : iterable of int, optional
        Indices of the points to decorate with a molecule thumbnail.
        If None, all points are annotated (only sensible for small
        datasets).
    captions : sequence of str, optional
        One caption per *annotated* point (same length/order as
        ``annotate_idx``), e.g. a property value to show under the
        thumbnail. If None, no caption is drawn. A caption can span
        several lines by including ``"\\n"`` in the string, e.g.
        ``f"{name}\\n{molar_mass:.1f} g/mol"``; the box-size estimate
        used for collision avoidance accounts for the longest caption's
        line count automatically.
    connect : bool, optional
        If True, draw a line through the points in their given order
        (e.g. a reaction path or a trajectory), by default False.
    image_size_px : int, optional
        The thumbnail's *displayed* side length, in pixels at a
        reference ``dpi=100`` (i.e. the on-canvas size in points is
        always ``image_size_px * 72 / 100``, whatever ``dpi`` is), by
        default 60. This is the only thing that sets the box's size on
        the figure; it is entirely independent of ``dpi``.
    dpi : float, optional
        Rendering resolution for the molecule depiction, by default
        300.0: the actual RDKit canvas is ``image_size_px * dpi / 100``
        pixels, then scaled back down to the fixed displayed size above.
        Raise it for a crisper depiction (useful mainly with a small
        ``image_size_px``, or a raster ``save_fig``); it never changes
        the box's size. Irrelevant for a ``save_fig`` ending in ``.svg``,
        since the molecules are then re-rendered as true vector paths
        regardless of ``dpi`` (see ``save_fig``).
    offset_points : float, optional
        Minimum distance (in points) between an anchor and its
        thumbnail's center. If None (default), computed automatically
        from the thumbnail footprint so the box clears its own anchor.
        Ignored when ``box_xy`` is given.
    box_xy : sequence of (float, float), optional
        Explicit thumbnail-center position, in *data* coordinates, for
        each annotated point (same length/order as ``annotate_idx``).
        When given, automatic placement is bypassed entirely and the
        thumbnails are drawn exactly where specified, with a leader
        line back to the corresponding data point.
    box_edgecolor : str, optional
        Edge color of the thumbnail's bounding box, by default a
        mid-gray ("0.4").
    mol_scaling : {"fit_box", "fixed_bond_length"}, optional
        How each molecule's size relates to the others; see
        :func:`mol_to_rgba_array` (same parameter, ``scaling``), by
        default "fit_box".
    mol_bond_length : float, optional
        Fixed bond length (pixels) when ``mol_scaling="fixed_bond_length"``;
        see :func:`mol_to_rgba_array` (``bond_length``).
    mol_padding : float, optional
        Empty margin fraction around each molecule inside its own
        thumbnail canvas; see :func:`mol_to_rgba_array` (``padding``), by
        default 0.08. Lower it to make molecules fill more of their box.
    highlight_atoms : sequence of (sequence of int or None), optional
        One entry per *annotated* point (same length/order as
        ``annotate_idx``): the atom indices to highlight in that
        molecule's thumbnail, or None for no highlight on that one.
        e.g. ``[[0, 1], None, [5]]`` highlights atoms 0 and 1 in the
        first molecule, nothing in the second, atom 5 in the third.
    highlight_color : tuple of float, optional
        Shared RGB color (0-1 range) for every highlighted atom, by
        default a soft yellow; see :func:`mol_to_rgba_array`.
    caption_fontsize : float, optional
        Font size (points) for the caption text, by default 8.0.
    caption_color : str, optional
        Color for the caption text, by default "black".
    xlabel, ylabel, title : str, optional
        Passed straight to ``ax.set_xlabel``/``set_ylabel``/``set_title``
        if given, so the call site does not need separate statements for
        them. None of the three is set if omitted.
    xlim, ylim : tuple of (float or None), optional
        Passed straight to ``ax.set_xlim``/``set_ylim`` (applied last,
        after the automatic view-fit around the thumbnails), so you can
        nudge the result by hand instead of calling ``ax.set_ylim(...)``
        on the returned ``ax``, e.g. ``ylim=(None, 2.0)`` to only raise
        the top (a lower bound of None leaves that side as auto-fit set
        it). Typical use: reclaim headroom eaten by a manually-placed
        (``box_xy``) thumbnail sitting close to the title.
    save_fig : str, optional
        If given, the path the finished figure is saved to, via
        pyphyschemtools' own ``save_fig`` (creates missing directories,
        ``bbox_inches="tight"``, confirmation message) when the module is
        imported as part of the package, or a plain ``fig.savefig`` with
        the same defaults otherwise. When the path ends in ``.svg``, the
        molecule thumbnails are additionally swapped for true RDKit
        vector paths after saving, so the file is fully vector (sharp at
        any zoom, editable in Illustrator/Inkscape) rather than bitmaps
        embedded in an SVG container.
    figsize : tuple of float, optional
        ``(width, height)`` in inches for the new figure, by default
        ``(6, 5)``. Ignored if ``ax`` is given (pass your own
        ``fig, ax = plt.subplots(figsize=...)`` instead, in that case).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure/axes is created if None.
    scatter_kwargs : dict, optional
        Extra keyword arguments forwarded to ``ax.scatter``. Prefer this,
        or plain ``**kwargs``, over adding new named parameters here for
        things matplotlib already names (``marker``, ``color``, ``alpha``,
        ...).
    line_kwargs : dict, optional
        Extra keyword arguments forwarded to ``ax.plot`` when
        ``connect=True`` (e.g. ``linestyle``).
    **kwargs
        Convenience alternative to ``scatter_kwargs``: merged into it
        (``scatter_kwargs`` wins on a clash), e.g.
        ``scatter_with_molecules(..., marker="s", color="steelblue")``.

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax : matplotlib.axes.Axes
    """
    scatter_kwargs = {**kwargs, **(scatter_kwargs or {})}
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if len(smiles) != n:
        raise ValueError("x, y and smiles must have the same length")

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize or (6, 5))
    else:
        fig = ax.figure

    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)

    defaults = {"s": 28, "zorder": 3}
    defaults["c"] = "0.25" if "color" not in scatter_kwargs else None
    defaults = {k: v for k, v in defaults.items() if v is not None}
    scatter_kwargs = {**defaults, **scatter_kwargs}
    ax.scatter(x, y, **scatter_kwargs)

    if connect:
        line_kwargs = {"color": "0.6", "lw": 1.0, "zorder": 1, **(line_kwargs or {})}
        ax.plot(x, y, **line_kwargs)

    if annotate_idx is None:
        annotate_idx = range(n)
    annotate_idx = list(annotate_idx)

    if captions is not None and len(captions) != len(annotate_idx):
        raise ValueError("captions must have the same length as annotate_idx")
    if box_xy is not None and len(box_xy) != len(annotate_idx):
        raise ValueError("box_xy must have the same length as annotate_idx")
    if highlight_atoms is not None and len(highlight_atoms) != len(annotate_idx):
        raise ValueError("highlight_atoms must have the same length as annotate_idx")

    # `image_size_px` alone fixes the thumbnail's *displayed* size (at
    # the reference dpi=100); `dpi` alone fixes its *sharpness*, by
    # rendering at a proportionally larger RDKit canvas and scaling it
    # back down to that same displayed size (`effective_zoom = 100/dpi`
    # does only that scaling-down -- there is no separate "zoom" lever
    # left to also move the displayed size). `_estimate_box_points`
    # therefore only ever needs `image_size_px`: the box footprint used
    # for placement/collision avoidance is the same regardless of `dpi`.
    render_px = max(1, round(image_size_px * dpi / 100.0))
    effective_zoom = 100.0 / dpi

    caption_lines = max((c.count("\n") + 1 for c in captions), default=0) if captions is not None else 0
    box_size_pt = _estimate_box_points(image_size_px, caption_lines, caption_fontsize)
    if offset_points is None:
        offset_points = box_size_pt * 0.75

    if box_xy is not None:
        # Manual placement: the user gives the thumbnail-center position
        # directly, in data coordinates; no collision avoidance is applied.
        boxcoords = "data"
        placements: list[tuple[float, float]] = list(box_xy)
    else:
        # Offsets are computed in "points" (72 pt = 1 inch), independent of
        # the data units, using the anchors' pixel positions under the
        # *current* (not-yet-expanded) view, so that nearby points in
        # display space repel each other. This placement is computed once:
        # _fit_axes_to_artists below only grows the view to make room for
        # it afterward and does not move thumbnails relative to each
        # other, so it cannot be allowed to feed back into a second
        # placement pass (doing so lets view growth and ring-search radii
        # amplify each other and diverge).
        fig.canvas.draw()
        all_anchors_px = ax.transData.transform(np.column_stack([x, y]))
        anchors_px = ax.transData.transform(np.column_stack([x[annotate_idx], y[annotate_idx]]))
        fig_dpi = fig.dpi
        anchors_pt = anchors_px / fig_dpi * 72.0
        all_anchors_pt = all_anchors_px / fig_dpi * 72.0
        boxcoords = "offset points"
        placements = _spread_offsets(
            anchors_pt, base_offset=offset_points, box_size=box_size_pt, all_anchors=all_anchors_pt
        )

    annotation_artists = []
    svg_mol_specs = []
    for n_i, idx in enumerate(annotate_idx):
        point_highlight = highlight_atoms[n_i] if highlight_atoms is not None else None
        img = mol_to_rgba_array(
            smiles[idx], size=render_px,
            scaling=mol_scaling, bond_length=mol_bond_length, padding=mol_padding,
            highlight_atoms=point_highlight,
            highlight_color=highlight_color,
        )
        svg_mol_specs.append(dict(
            mol_or_smiles=smiles[idx], size=render_px,
            highlight_atoms=point_highlight, highlight_color=highlight_color,
            scaling=mol_scaling, bond_length=mol_bond_length, padding=mol_padding,
        ))
        imagebox = OffsetImage(img, zoom=effective_zoom)
        imagebox.image.axes = ax

        if captions is not None:
            caption_text = TextArea(
                captions[n_i],
                textprops={"fontsize": caption_fontsize, "color": caption_color, "ha": "center"},
            )
            box_child = VPacker(children=[imagebox, caption_text], align="center", pad=0, sep=2)
        else:
            box_child = imagebox

        ab = AnnotationBbox(
            box_child,
            (x[idx], y[idx]),
            xybox=placements[n_i],
            xycoords="data",
            boxcoords=boxcoords,
            frameon=True,
            bboxprops=dict(edgecolor=box_edgecolor, linewidth=0.8),
            arrowprops=dict(arrowstyle="-", color=box_edgecolor, lw=0.8, shrinkA=0, shrinkB=5),
            zorder=4,
            pad=0.3,
        )
        ax.add_artist(ab)
        annotation_artists.append(ab)

    # Grow the view (once) so every thumbnail fits; this does not re-run
    # collision avoidance, it only reveals more canvas around what was
    # already placed.
    _fit_axes_to_artists(ax, annotation_artists, n_iter=1)

    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)

    _maybe_save_fig(fig, save_fig, svg_mol_specs=svg_mol_specs)
    return fig, ax


def histogram_with_molecules(
    values: Sequence[float] | None = None,
    example_idx: Sequence[int] = (),
    example_values: Sequence[float] = (),
    example_smiles: Sequence[str | Chem.Mol] = (),
    example_captions: Sequence[str] | None = None,
    bins: int | Sequence[float] = 20,
    x: Sequence[float] | None = None,
    y: Sequence[float] | None = None,
    image_size_px: int = 60,
    dpi: float = 300.0,
    arrow_len_points: float | None = None,
    box_xy: Sequence[tuple[float, float]] | None = None,
    mol_scaling: str = "fit_box",
    mol_bond_length: float | None = None,
    mol_padding: float = 0.08,
    highlight_atoms: Sequence[Sequence[int] | None] | None = None,
    highlight_color: tuple[float, float, float] = (1.0, 0.85, 0.3),
    caption_fontsize: float = 8.0,
    caption_color: str = "black",
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    xlim: tuple[float | None, float | None] | None = None,
    ylim: tuple[float | None, float | None] | None = None,
    save_fig: str | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    hist_kwargs: dict | None = None,
    **kwargs,
) -> tuple[Figure, Axes]:
    """Histogram with a handful of representative molecules pointing to their bin.

    Parameters
    ----------
    values : sequence of float, optional
        Full distribution to histogram (counted internally via
        ``ax.hist``). Mutually exclusive with ``x``/``y``: pass exactly
        one of ``values`` or the ``x``, ``y`` pair.
    x, y : sequence of float, optional
        Already-binned data (bar positions and heights/intensities) to
        draw directly via ``ax.bar``, instead of raw samples to be
        counted. Use this when you already have the histogram (e.g.
        computed elsewhere, or a density/spectrum rather than counts).
        The bar width is inferred from the spacing of ``x`` (assumed
        regular); each example's leader line anchors to the ``y`` value
        of the closest ``x``. ``bins`` is ignored in this mode.
    example_idx : sequence of int, optional
        Arbitrary identifiers for the examples (kept for bookkeeping;
        not used for plotting beyond pairing with ``example_smiles``).
        If omitted, defaults to ``range(len(example_smiles))``.
    example_values : sequence of float, optional
        The value (on the histogram's x-axis) of each example molecule.
        Can be omitted when there is an unambiguous default: with ``x``
        given and ``example_smiles`` having exactly one entry per ``x``
        position, defaults to ``x`` itself (one molecule per bar, in
        order); with raw ``values``, defaults to points spread evenly
        across the data range. Required explicitly otherwise (e.g.
        annotating only some of the bars).
    example_smiles : sequence of str or rdkit.Chem.Mol
        One molecule per example, same order as ``example_values``.
    example_captions : sequence of str, optional
        One caption per example (e.g. the numeric value itself), drawn
        under the thumbnail. Can span several lines via ``"\\n"``; see
        :func:`scatter_with_molecules` (``captions``).
    bins : int or sequence of float, optional
        Passed to ``ax.hist``, by default 20.
    image_size_px : int, optional
        The thumbnail's displayed side length (pixels at a reference
        ``dpi=100``), by default 60; see :func:`scatter_with_molecules`
        (same parameter) -- the only thing that sets the box's size.
    dpi : float, optional
        Rendering resolution, decoupled from the displayed size; see
        :func:`scatter_with_molecules` (same parameter). Irrelevant for
        a ``save_fig`` ending in ``.svg`` (true vector molecules then).
    arrow_len_points : float, optional
        Vertical distance (in points) from each example's actual bar
        height up to its thumbnail. If None (default), computed
        automatically from the thumbnail footprint (with some headroom,
        enough that a tall bar's thumbnail doesn't end up hugging its
        own peak). Ignored when ``box_xy`` is given. Being in points
        (a physical unit, tied to the printed figure size rather than
        to the data range or axes size), the apparent gap shrinks or
        grows as a fraction of the plot if you change ``figsize``
        without re-tuning this.
    box_xy : sequence of (float, float), optional
        Explicit thumbnail-center position, in *data* coordinates, for
        each example (same length/order as ``example_idx``). When
        given, automatic placement (including the left-right ordering
        that avoids crossing leader lines) is bypassed entirely.
    mol_scaling : {"fit_box", "fixed_bond_length"}, optional
        How each molecule's size relates to the others; see
        :func:`mol_to_rgba_array` (same parameter, ``scaling``), by
        default "fit_box".
    mol_bond_length : float, optional
        Fixed bond length (pixels) when ``mol_scaling="fixed_bond_length"``;
        see :func:`mol_to_rgba_array` (``bond_length``).
    mol_padding : float, optional
        Empty margin fraction around each molecule inside its own
        thumbnail canvas; see :func:`mol_to_rgba_array` (``padding``), by
        default 0.08.
    highlight_atoms : sequence of (sequence of int or None), optional
        One entry per example (same length/order as ``example_smiles``);
        see :func:`scatter_with_molecules` (same parameter).
    highlight_color : tuple of float, optional
        Shared RGB color (0-1 range) for every highlighted atom; see
        :func:`scatter_with_molecules` (same parameter).
    caption_fontsize : float, optional
        Font size (points) for the caption text, by default 8.0.
    caption_color : str, optional
        Color for the caption text, by default "black".
    xlabel, ylabel, title : str, optional
        Passed straight to ``ax.set_xlabel``/``set_ylabel``/``set_title``
        if given, so the call site does not need separate statements for
        them. None of the three is set if omitted.
    xlim, ylim : tuple of (float or None), optional
        Passed straight to ``ax.set_xlim``/``set_ylim`` (applied last,
        after the automatic view-fit); see :func:`scatter_with_molecules`
        (same parameters).
    save_fig : str, optional
        If given, the path the finished figure is saved to; see
        :func:`scatter_with_molecules` (same parameter).
    figsize : tuple of float, optional
        ``(width, height)`` in inches for the new figure, by default
        ``(6, 4.5)``. Ignored if ``ax`` is given.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure/axes is created if None.
    hist_kwargs : dict, optional
        Extra keyword arguments forwarded to ``ax.hist``.
    **kwargs
        Convenience alternative to ``hist_kwargs``: merged into it
        (``hist_kwargs`` wins on a clash).

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax : matplotlib.axes.Axes
    """
    if not len(example_smiles):
        raise ValueError("example_smiles is required")
    if (values is None) == (x is None and y is None):
        raise ValueError("pass exactly one of `values` (raw samples) or `x` and `y` (precomputed bars)")
    if (x is None) != (y is None):
        raise ValueError("x and y must be given together")

    # example_values (and example_idx) can be left out when there is an
    # unambiguous one-molecule-per-position default to fall back on.
    if not len(example_values):
        if x is not None:
            if len(example_smiles) != len(x):
                raise ValueError(
                    "example_values must be given explicitly when example_smiles "
                    "doesn't have exactly one entry per x position"
                )
            example_values = list(x)
        else:
            n = len(example_smiles)
            lo, hi = float(np.min(values)), float(np.max(values))
            example_values = list(np.linspace(lo, hi, n + 2)[1:-1])
    if not len(example_idx):
        example_idx = list(range(len(example_smiles)))

    if len(example_idx) != len(example_values) or len(example_idx) != len(example_smiles):
        raise ValueError("example_idx, example_values and example_smiles must have the same length")
    if example_captions is not None and len(example_captions) != len(example_idx):
        raise ValueError("example_captions must have the same length as example_idx")
    if box_xy is not None and len(box_xy) != len(example_idx):
        raise ValueError("box_xy must have the same length as example_idx")
    if highlight_atoms is not None and len(highlight_atoms) != len(example_idx):
        raise ValueError("highlight_atoms must have the same length as example_idx")

    hist_kwargs = {**kwargs, **(hist_kwargs or {})}
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize or (6, 4.5))
    else:
        fig = ax.figure

    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)

    hist_kwargs = {"color": "0.75", "edgecolor": "0.3", **(hist_kwargs or {})}
    if values is not None:
        counts, bin_edges, _ = ax.hist(values, bins=bins, **hist_kwargs)
        # Anchor each leader line to the actual bar height at that example's
        # x position (not a fixed height at the top of the axes), so the
        # line visibly reaches down into its own bin instead of floating
        # above the whole plot.
        bin_idx = np.clip(np.searchsorted(bin_edges, example_values, side="right") - 1, 0, len(counts) - 1)
        anchor_y = list(np.asarray(counts)[bin_idx])
    else:
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        if x_arr.shape != y_arr.shape:
            raise ValueError("x and y must have the same length")
        width = np.median(np.diff(np.sort(x_arr))) if len(x_arr) > 1 else 1.0
        ax.bar(x_arr, y_arr, width=width, **hist_kwargs)
        # Anchor to the y value of the closest given x, same spirit as the
        # bin lookup above but for already-binned (not raw-sample) data.
        nearest = np.array([np.argmin(np.abs(x_arr - v)) for v in example_values])
        anchor_y = list(y_arr[nearest])
    ax.set_ylim(bottom=0)  # a count/intensity histogram starts at 0, not at matplotlib's auto margin

    # See scatter_with_molecules: `image_size_px` alone sets the displayed
    # size, `dpi` alone sets the sharpness; box_size_pt below only ever
    # needs `image_size_px`.
    render_px = max(1, round(image_size_px * dpi / 100.0))
    effective_zoom = 100.0 / dpi

    caption_lines = (
        max((c.count("\n") + 1 for c in example_captions), default=0)
        if example_captions is not None else 0
    )
    box_size_pt = _estimate_box_points(image_size_px, caption_lines, caption_fontsize)
    if arrow_len_points is None:
        arrow_len_points = box_size_pt * 1.3

    if box_xy is not None:
        # Manual placement: bypass automatic ordering/spacing entirely.
        boxcoords = "data"
        placements: list[tuple[float, float]] = list(box_xy)
    else:
        # Assign left-right slots in the *same order* as the examples'
        # x-values, so thumbnail order on screen matches anchor order
        # and leader lines never cross each other.
        boxcoords = "offset points"
        n_items = len(example_values)
        order = np.argsort(example_values)
        step = box_size_pt * 1.1
        dx_by_rank = (np.arange(n_items) - (n_items - 1) / 2.0) * step
        dx_used = np.empty(n_items)
        dx_used[order] = dx_by_rank
        placements = [(dx_used[n_i], arrow_len_points) for n_i in range(n_items)]

    annotation_artists = []
    svg_mol_specs = []
    for n_i, idx in enumerate(example_idx):
        point_highlight = highlight_atoms[n_i] if highlight_atoms is not None else None
        img = mol_to_rgba_array(
            example_smiles[n_i], size=render_px,
            scaling=mol_scaling, bond_length=mol_bond_length, padding=mol_padding,
            highlight_atoms=point_highlight,
            highlight_color=highlight_color,
        )
        svg_mol_specs.append(dict(
            mol_or_smiles=example_smiles[n_i], size=render_px,
            highlight_atoms=point_highlight, highlight_color=highlight_color,
            scaling=mol_scaling, bond_length=mol_bond_length, padding=mol_padding,
        ))
        imagebox = OffsetImage(img, zoom=effective_zoom)
        imagebox.image.axes = ax

        if example_captions is not None:
            caption_text = TextArea(
                example_captions[n_i],
                textprops={"fontsize": caption_fontsize, "color": caption_color, "ha": "center"},
            )
            box_child = VPacker(children=[imagebox, caption_text], align="center", pad=0, sep=2)
        else:
            box_child = imagebox

        ab = AnnotationBbox(
            box_child,
            (example_values[n_i], anchor_y[n_i]),
            xybox=placements[n_i],
            xycoords="data",
            boxcoords=boxcoords,
            frameon=True,
            bboxprops=dict(edgecolor="0.4", linewidth=0.8),
            arrowprops=dict(arrowstyle="-", color="0.4", lw=0.8, shrinkA=0, shrinkB=5),
            zorder=4,
            pad=0.3,
        )
        ax.add_artist(ab)
        annotation_artists.append(ab)

    # Grow the view (mostly upward) so every thumbnail fits, unclipped.
    _fit_axes_to_artists(ax, annotation_artists)
    ax.set_ylim(bottom=0)  # the view-fit's own padding can push this below 0 again

    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)

    _maybe_save_fig(fig, save_fig, svg_mol_specs=svg_mol_specs)
    return fig, ax


if __name__ == "__main__":
    # Minimal smoke test / usage demo.
    rng = np.random.default_rng(0)

    demo_smiles = [
        "c1ccccc1",          # benzene
        "CCO",               # ethanol
        "CC(=O)O",           # acetic acid
        "c1ccc2ccccc2c1",    # naphthalene
        "O=C(C)Oc1ccccc1C(=O)O",  # aspirin
        "CC(C)Cc1ccc(cc1)C(C)C(=O)O",  # ibuprofen
    ]
    n = len(demo_smiles)
    x = rng.normal(size=n)
    y = rng.normal(size=n)

    fig1, ax1 = scatter_with_molecules(
        x, y, demo_smiles,
        annotate_idx=[0, 1, 2, 3, 4, 5],
        captions=[f"#{i}" for i in range(n)],
        connect=False,
        xlabel="PC1",
        ylabel="PC2",
        title="Demo: scatter_with_molecules",
    )
    fig1.tight_layout()
    fig1.savefig("/home/claude/demo_scatter.png", dpi=150)

    values = rng.normal(loc=0.0, scale=1.0, size=500)
    fig2, ax2 = histogram_with_molecules(
        values,
        example_idx=[0, 1, 2],
        example_values=[-1.2, 0.1, 1.3],
        example_smiles=demo_smiles[:3],
        example_captions=["A", "B", "C"],
        bins=25,
        xlabel=r"$\Delta E$ / eV",
        ylabel="Count",
        title="Demo: histogram_with_molecules",
    )
    fig2.tight_layout()
    fig2.savefig("/home/claude/demo_histogram.png", dpi=150)

    print("Wrote demo_scatter.png and demo_histogram.png")
