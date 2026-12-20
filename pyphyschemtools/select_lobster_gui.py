"""Windowed report of selectlobster: styled tables in an HTML window.

The numbers are the ones of the terminal report (``selectlobster --t``), put
in pandas DataFrames and drawn as HTML tables with color scales. The page is
shown in a native window with pywebview when it is installed and a screen is
available, otherwise in the default web browser. The same page is always
written to ``selectlobster_report.html``, with an MO tab for the molecular
orbitals, so it can be opened later or sent to a colleague.

Nothing here changes a result: every number comes from a `SelectLobster`
object whose calculations are finished.
"""

from __future__ import annotations

import base64
import glob
import html
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:  # inside the pyphyschemtools package
    from . import select_lobster as sl
except ImportError:  # standalone use, next to select_lobster.py
    import select_lobster as sl

__all__ = [
    "Col",
    "build_atoms_table",
    "build_bonds_table",
    "build_pairs_table",
    "build_pdos_table",
    "build_mo_table",
    "render_report_html",
    "render_mo_html",
    "build_plot_code",
    "latex_to_html",
    "markdown_to_html",
    "find_doc_file",
    "WindowApi",
    "display_available",
    "show_windows",
    "strip_ansi",
]

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(text: str) -> str:
    """Remove the ANSI color codes of the terminal report."""
    return _ANSI.sub("", text)


# ---------------------------------------------------------------------------
# DataFrames
# ---------------------------------------------------------------------------


def build_atoms_table(run: "sl.SelectLobster", atoms_table: pd.DataFrame) -> pd.DataFrame:
    """One row per atom: populations, charges, valence, bond orders, -ICOHP.

    Parameters
    ----------
    run : SelectLobster
        A run with `charges` computed.
    atoms_table : pandas.DataFrame
        Output of `select_lobster.atom_descriptor_table`.

    Returns
    -------
    pandas.DataFrame
        Columns ``atom``, ``label``, ``s``, ``p``, ``d``, ``total``, ``charge``,
        ``charge_lobster``, ``magmom`` and ``magmom_s``, ``magmom_p``, ``magmom_d``
        (spin-polarized runs only), ``valence``,
        ``ox``, ``cn``, ``icohp_sum``, ``icohp_mean``, ``icohp_mean_kcal``,
        ``icobi_sum``, ``valence_far``. The populations are the ones computed
        with the Gaussian smearing window, as in the terminal report.
    """
    rows = []
    ch = run.charges
    for _, r in ch.iterrows():
        atom = int(r["atom"])
        d = atoms_table.loc[atom] if atom in atoms_table.index else pd.Series(dtype=float)
        icohp_mean = d.get("-icohp_mean / eV", np.nan)
        row = {
            "atom": atom,
            "label": f"{r['symbol']} {atom}",
            "s": r["pop_s_smearing"], "p": r["pop_p_smearing"], "d": r["pop_d_smearing"],
            "total": r["pop_total_smearing"], "charge": r["charge_smearing"],
            "charge_lobster": r["charge_lobster"] if "charge_lobster" in ch.columns else np.nan,
            "valence": d.get("valence", np.nan),
            "ox": d.get("oxidation_score", np.nan),
            "cn": d.get("n_contacts", np.nan),
            "icohp_sum": d.get("-icohp_sum / eV", np.nan),
            "icohp_mean": icohp_mean,
            "icohp_mean_kcal": sl.ev_to_kcal_per_mol(icohp_mean) if pd.notna(icohp_mean) else np.nan,
            "icobi_sum": d.get("icobi_sum", np.nan),
            "valence_far": d.get("valence_far", np.nan),
        }
        if run.cohp_header.n_spin == 2:
            row["magmom"] = r["magmom_smearing"]
            for shell in ("s", "p", "d"):
                row["magmom_" + shell] = r.get("magmom_%s_smearing" % shell, np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def _selection_text(spec: Any) -> str:
    """Short description of the atoms and distances of an analysis set."""

    def tag(sym: str, core: bool, surface: bool) -> str:
        text = sym.title()
        return text + (" (core)" if core else " (surface)" if surface else "")

    text = (
        tag(spec.type1, spec.core1, spec.surface1) + " - " + tag(spec.type2, spec.core2, spec.surface2)
        + ", " + format(spec.r_from, "g") + " to " + format(spec.r_to, "g") + " \u00c5"
    )
    if spec.boundto is not None:
        text += (
            ", " + spec.type2.title() + " bound to " + spec.boundto.title()
            + " (mu" + str(spec.boundto_n) + ", R <= " + format(spec.boundto_r, "g") + " \u00c5)"
        )
    elif spec.bridging is not None:
        text += ", mu" + str(spec.bridging) + " " + spec.type2.title()
    return text


def build_bonds_table(run: "sl.SelectLobster") -> pd.DataFrame:
    """One row per COHP/COBI analysis set (family of bonds).

    Columns: ``set``, ``legend``, ``color``, ``selection``, ``n_pairs``,
    ``icohp``, ``icohp_pair``, ``icohp_pair_kcal`` (read from ICOHPLIST),
    ``icohp_calc`` (recomputed from the curve), ``icobi``, ``icobi_pair``,
    ``ratio`` (-ICOHP / ICOBI, eV per bond order), and with ``--coop`` the
    columns ``icoop`` and ``icoop_pair``.
    """
    rows = []
    for k, df in run.cohp_coop_profiles.items():
        integ = df.attrs["integrated"]
        spec = run.control.analysis_specs[k - 1]
        n_pairs = df.attrs["n_selected_pairs"]
        row = {
            "set": k, "legend": df.attrs.get("legend") or str(k), "color": df.attrs.get("color"),
            "selection": _selection_text(spec), "n_pairs": n_pairs,
            "icohp": integ["cohp_read"], "icohp_pair": integ["cohp_read_per_interaction"],
            "icohp_pair_kcal": sl.ev_to_kcal_per_mol(integ["cohp_read_per_interaction"]),
            "icohp_calc": integ["cohp_calc"],
            "icobi": integ.get("cobi_read", np.nan),
            "icobi_pair": integ.get("cobi_read_per_interaction", np.nan),
        }
        cobi = row["icobi"]
        row["ratio"] = row["icohp"] / cobi if pd.notna(cobi) and abs(cobi) > 1e-9 else np.nan
        if run.compute_coop:
            row["icoop"] = integ["coop_read"]
            row["icoop_pair"] = integ["coop_read_per_interaction"]
        rows.append(row)
    return pd.DataFrame(rows)


def build_pairs_table(run: "sl.SelectLobster") -> pd.DataFrame:
    """One row per selected atom pair, with its distance, -ICOHP and ICOBI.

    The -ICOHP and ICOBI are the integrals up to the Fermi level read from
    ``ICOHPLIST.lobster`` and ``ICOBILIST.lobster``, summed over the spins. A
    pair selected by several sets appears once per set. The sum of the -ICOHP of
    a set is the ``icohp`` of `build_bonds_table`.
    """
    rows = []
    labels = run.cohp_header.pair_labels
    for k, df in run.cohp_coop_profiles.items():
        spec = run.control.analysis_specs[k - 1]
        for p in run._select_pairs(spec):
            s1, i1, s2, i2, dist = labels[p]
            rows.append({
                "set": k, "legend": df.attrs.get("legend") or str(k), "color": df.attrs.get("color"),
                "atom1": f"{s1.title()} {i1}", "atom2": f"{s2.title()} {i2}", "distance": dist,
                "icohp": -float(run.icohp[:, p].sum()) if run.icohp is not None else np.nan,
                "icobi": float(run.icobi[:, p].sum()) if run.icobi is not None else np.nan,
            })
    return pd.DataFrame(rows)


def build_pdos_table(run: "sl.SelectLobster", with_spin_rows: bool = True) -> pd.DataFrame:
    """One row per pDOS set (and per spin in a spin-polarized run).

    Columns: ``set``, ``legend``, ``color``, ``comment``, ``spin``, ``n_atoms``,
    ``band_center_abs`` (E_BandC, the bandF of the Jmol files), ``band_center`` (E_BandC - E_F,
    the band_F0 of the Jmol files), ``band_width`` (eV^2), ``electrons`` and
    ``per_atom`` (integrated up to E_F plus the smearing).
    """
    e_fermi = run.cohp_header.e_fermi
    polarized = run.cohp_header.n_spin == 2
    spins = ("alpha", "beta", "sum") if polarized else ("alpha",)
    rows = []
    for k, df in run.pdos_profiles.items():
        n_at = len(df.attrs.get("fragment_atoms") or []) or df.attrs["n_atoms"]
        bm = df.attrs["band_metrics"]
        for spin in spins:
            if spin != "sum" and polarized and not with_spin_rows:
                continue
            m = bm[spin]
            rows.append({
                "set": k, "legend": df.attrs.get("legend") or str(k), "color": df.attrs.get("color"),
                "comment": df.attrs["comment"], "spin": ("a+b" if spin == "sum" else spin) if polarized else "",
                "n_atoms": n_at,
                "band_center_abs": m["band_center_fermi_window"],
                "band_center": m["band_center_fermi_window"] - e_fermi,
                "band_width": m["bandwidth_fermi_window"],
                "electrons": m["integrated_dos_smearing"],
                "per_atom": m["integrated_dos_smearing"] / n_at,
            })
    return pd.DataFrame(rows)


def build_mo_table(mos: "sl.MolecularOrbitals", kpoint: int = 0, threshold: float = 0.10) -> pd.DataFrame:
    """One row per molecular orbital with its largest AO components.

    Columns: ``mo`` (1-indexed within the spin), ``spin``, ``energy`` (eV),
    ``occupation``, ``fermi_before`` (True for the first empty MO),
    ``norm`` (c.S.c, NaN if unknown) and ``components``, a list of
    ``(label, coefficient)`` sorted by decreasing modulus, for the coefficients
    above `threshold` (at least the largest one).
    """
    rows = []
    for isp in range(mos.n_spin):
        coef = mos.coefficients[kpoint, isp]
        ef = mos.fermi_index(kpoint, isp)
        for i in range(mos.n_mo):
            col = coef[:, i]
            order = np.argsort(-np.abs(col))
            keep = [int(p) for p in order if abs(col[p]) > threshold] or [int(order[0])]
            comps = []
            for p in keep:
                b = mos.basis[p]
                comps.append((f"{b.symbol}{b.atom_index} {b.label}", float(col[p])))
            rows.append({
                "mo": i + 1, "spin": ("alpha", "beta")[isp] if mos.n_spin == 2 else "",
                "energy": float(mos.energies[kpoint, isp, i]),
                "occupation": float(mos.occupations[kpoint, isp, i]),
                "fermi_before": ef is not None and i == ef,
                "norm": float(mos.norm_s[kpoint, isp, i]) if mos.norm_s is not None else np.nan,
                "components": comps,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# HTML tables
# ---------------------------------------------------------------------------


@dataclass
class Col:
    """A column of an HTML table.

    Attributes
    ----------
    key : str
        Column of the DataFrame.
    label, unit : str
        Header text and the small unit line under it.
    fmt : str
        ``str.format`` pattern of a number, e.g. ``"{:.2f}"``.
    scale : {None, "div", "seq", "bar"}
        Cell background: none, diverging around 0 (negative red, positive
        blue), sequential, or a horizontal bar.
    vmax : float, optional
        Value giving the strongest color or the full bar; default the maximum
        of the column.
    group : str, optional
        Title spanning the adjacent columns that share it.
    text : bool
        Left-aligned text column.
    """

    key: str
    label: str
    unit: str = ""
    fmt: str = "{:.2f}"
    scale: str | None = None
    vmax: float | None = None
    group: str = ""
    text: bool = False


def _rgba_div(v: float, vmax: float) -> str:
    t = max(-1.0, min(1.0, v / vmax)) if vmax else 0.0
    # red = electron-rich (negative charge), blue = electron-poor, as in the jMol scripts
    r, g, b = (214, 69, 65) if t < 0 else (52, 120, 205)
    return "rgba(%d,%d,%d,%.2f)" % (r, g, b, 0.55 * abs(t))


def _rgba_seq(v: float, vmax: float) -> str:
    t = max(0.0, min(1.0, v / vmax)) if vmax else 0.0
    return "rgba(32,150,140,%.2f)" % (0.5 * t)


def _cell(value: Any, col: Col, vmax: float) -> str:
    if col.text:
        return "<td class='t'>" + html.escape("" if value is None else str(value)) + "</td>"
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return "<td class='n na'>-</td>"
    text = col.fmt.format(value)
    if text in ("-0.00", "-0.0"):
        text = text[1:]
    style = ""
    if col.scale == "div":
        style = " style='background:" + _rgba_div(float(value), vmax) + "'"
    elif col.scale == "seq":
        style = " style='background:" + _rgba_seq(float(value), vmax) + "'"
    elif col.scale == "bar":
        width = 100.0 * max(0.0, min(1.0, float(value) / vmax)) if vmax else 0.0
        return ("<td class='n bar'><span class='barfill' style='width:%.0f%%'></span>"
                "<span class='barval'>%s</span></td>" % (width, html.escape(text)))
    return "<td class='n'" + style + ">" + html.escape(text) + "</td>"


def html_table(
    df: pd.DataFrame,
    cols: list[Col],
    totals: dict[str, str] | None = None,
    swatch: str | None = None,
    row_classes: list[str] | None = None,
    table_id: str = "",
    filterable: bool = False,
) -> str:
    """Render a DataFrame as an HTML table.

    Parameters
    ----------
    df : pandas.DataFrame
    cols : list of Col
        Columns to show, in order.
    totals : dict, optional
        Text of a last row, by column key.
    swatch : str, optional
        Name of a DataFrame column holding a color; a colored square is drawn
        before the first column.
    row_classes : list of str, optional
        One CSS class per row.
    table_id : str
        Identifier of the table, used by the filter box.
    filterable : bool
        Add a text box that hides the rows not containing the typed text.
    """
    vmax = {}
    for c in cols:
        if c.scale and not c.text:
            data = pd.to_numeric(df[c.key], errors="coerce").abs()
            vmax[c.key] = c.vmax if c.vmax else (float(data.max()) if data.notna().any() else 1.0) or 1.0
    out = []
    if filterable:
        out.append("<input class='filter' placeholder='Filter rows...' "
                   "oninput=\"filterRows(this,'" + table_id + "')\">")
    out.append("<div class='tablewrap'><table id='" + table_id + "'><thead>")
    if any(c.group for c in cols):
        out.append("<tr class='grp'>")
        i = 0
        while i < len(cols):
            g = cols[i].group
            j = i
            while j < len(cols) and cols[j].group == g:
                j += 1
            out.append("<th colspan='%d' class='%s'>%s</th>" % (j - i, "gl" if g else "", html.escape(g)))
            i = j
        out.append("</tr>")
    out.append("<tr>" + "".join(
        "<th class='%s'>%s</th>" % ("t" if c.text else "n", html.escape(c.label)) for c in cols) + "</tr>")
    if any(c.unit for c in cols):
        out.append("<tr class='unit'>" + "".join(
            "<th class='%s'>%s</th>" % ("t" if c.text else "n", html.escape(c.unit)) for c in cols) + "</tr>")
    out.append("</thead><tbody>")
    for n, (_, r) in enumerate(df.iterrows()):
        cls = row_classes[n] if row_classes else ""
        out.append("<tr class='%s'>" % cls)
        for i, c in enumerate(cols):
            cell = _cell(r[c.key], c, vmax.get(c.key, 1.0))
            if i == 0 and swatch and isinstance(r.get(swatch), str):
                cell = cell.replace(">", "><span class='sw' style='background:%s'></span>" % html.escape(r[swatch]), 1)
            out.append(cell)
        out.append("</tr>")
    out.append("</tbody>")
    if totals:
        out.append("<tfoot><tr>" + "".join(
            "<td class='%s'>%s</td>" % ("t" if c.text else "n", html.escape(totals.get(c.key, ""))) for c in cols
        ) + "</tr></tfoot>")
    out.append("</table></div>")
    return "".join(out)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

_CSS = """
:root{color-scheme:light dark;--bg:#f5f6f8;--card:#fff;--fg:#1d2330;--mut:#6b7385;--line:#e3e6ec;
--acc:#2563c9;--acc2:#e8f0fd;--warn:#b45309;--warnbg:#fff6e5;--err:#b42318;--errbg:#fdecea;--ok:#177245;
--shadow:0 1px 2px rgba(20,30,50,.06),0 4px 14px rgba(20,30,50,.05)}
@media (prefers-color-scheme:dark){:root{--bg:#14171c;--card:#1d222a;--fg:#e6e9ef;--mut:#98a1b3;--line:#2c333f;
--acc:#6ea0ff;--acc2:#222c40;--warn:#f0b35a;--warnbg:#33290f;--err:#ff8a80;--errbg:#3a1c1a;--ok:#5fcf8f;--shadow:none}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 -apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif}
header{padding:18px 28px 0;background:var(--card);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:5}
h1{margin:0;font-size:20px;font-weight:650;letter-spacing:.2px}
.sub{color:var(--mut);margin:2px 0 10px;font-size:13px}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px}
.chip{background:var(--acc2);color:var(--acc);border-radius:999px;padding:2px 10px;font-size:12px;font-weight:550}
.chip.warn{background:var(--warnbg);color:var(--warn)}
nav{display:flex;gap:2px;overflow-x:auto}
nav button{border:0;background:none;color:var(--mut);padding:9px 14px;font:inherit;font-weight:550;cursor:pointer;
border-bottom:2px solid transparent;white-space:nowrap}
nav button:hover{color:var(--fg)}
nav button.on{color:var(--acc);border-bottom-color:var(--acc)}
main{padding:22px 28px 40px;max-width:1500px;margin:0 auto}
section.tab{display:none}section.tab.on{display:block}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin-bottom:18px;box-shadow:var(--shadow)}
.card h2{margin:0 0 4px;font-size:15px}
.card p.note{margin:0 0 12px;color:var(--mut);font-size:12.5px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin-bottom:18px}
.stat{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 14px;box-shadow:var(--shadow)}
.stat .k{color:var(--mut);font-size:12px}.stat .v{font-size:20px;font-weight:650;margin-top:2px}
.stat .v small{font-size:12px;font-weight:500;color:var(--mut)}
.alert{border-radius:10px;padding:9px 14px;margin-bottom:10px;font-size:13px}
.alert.warn{background:var(--warnbg);color:var(--warn)}.alert.err{background:var(--errbg);color:var(--err)}
.alert.info{background:var(--acc2);color:var(--acc)}
.tablewrap{overflow:auto;max-height:72vh;border:1px solid var(--line);border-radius:10px}
table{border-collapse:separate;border-spacing:0;width:100%;font-variant-numeric:tabular-nums;font-size:13px}
th,td{padding:5px 11px;white-space:nowrap;border-bottom:1px solid var(--line)}
thead th{position:sticky;background:var(--card);font-weight:600;z-index:2}
thead tr:nth-child(1) th{top:0}thead tr:nth-child(2) th{top:29px}thead tr:nth-child(3) th{top:54px}
tr.unit th{color:var(--mut);font-weight:400;font-size:11.5px;padding-top:0}
tr.grp th.gl{text-align:center;border-bottom:2px solid var(--acc);color:var(--acc)}
td.n,th.n{text-align:right}td.t,th.t{text-align:left}td.na{color:var(--mut)}
tbody tr:hover td{background:var(--acc2)!important}
tbody td:first-child,thead th:first-child,tfoot td:first-child{position:sticky;left:0;background:var(--card);z-index:1}
thead th:first-child{z-index:3}
tbody tr.spin td{color:var(--mut)}
tfoot td{font-weight:650;border-top:2px solid var(--line);position:sticky;bottom:0;background:var(--card)}
.sw{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:8px;vertical-align:-1px}
td.bar{position:relative;min-width:90px}.barfill{position:absolute;left:0;top:3px;bottom:3px;background:rgba(32,150,140,.35);border-radius:0 4px 4px 0}
.barval{position:relative}
input.filter{margin:0 0 10px;padding:6px 10px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--fg);width:260px;font:inherit}
pre{margin:0;padding:12px 14px;background:var(--bg);border:1px solid var(--line);border-radius:10px;overflow:auto;
font:12px/1.4 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;max-height:70vh}
.doclink{position:absolute;right:28px;top:20px;font-size:12.5px;text-decoration:none;color:var(--acc);border:1px solid var(--line);border-radius:8px;padding:4px 12px;background:var(--card)}
.doclink:hover{border-color:var(--acc)}
.help{display:grid;grid-template-columns:300px 1fr;gap:20px;align-items:start}
.help aside{position:sticky;top:175px;max-height:calc(100vh - 195px);overflow:auto;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px}
.help aside input{width:100%;box-sizing:border-box;padding:7px 10px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--fg);font:inherit;margin-bottom:8px}
.help .toc{display:block;padding:3px 6px;color:var(--fg);text-decoration:none;border-radius:6px;font-size:12.5px}
.help .toc:hover,.help .hit:hover{background:var(--acc2)}
.help .toc.l1{font-weight:600;margin-top:6px}.help .toc.l3{margin-left:14px;color:var(--mut)}
.help .hit{display:block;padding:7px 8px;border-radius:8px;text-decoration:none;color:var(--fg);font-size:12.5px}
.help .hit span{display:block;color:var(--mut);margin-top:2px;font-size:12px}
mark{background:#ffe58a;color:inherit;border-radius:3px;padding:0 1px}
.doc{background:#fcfcfc;color:#222;border:1px solid var(--line);border-radius:14px;padding:6px 30px 26px;min-width:0;font-family:Carlito,Calibri,'Segoe UI',system-ui,sans-serif;font-size:15px}
.doc [id]{scroll-margin-top:175px}.doc .flash{background:#fff3c4;transition:background .3s}
/* Titles and boxes copied from visualID.css (scoped to the Help tab) */
.doc h1,.doc h2,.doc h3,.doc h4,.doc h5{font-family:Calibri,Candara,'Segoe UI',Carlito,sans-serif;font-weight:bold}
.doc h1{border:0 solid #333;padding:30px;color:#fff;background:#b11d01;text-align:center;font-size:24px;margin:18px 0}
.doc h2{border:3px solid #333;padding:18px;color:#b11d01;background:#fff;text-align:center;font-size:20px;margin:40px 0 22px}
.doc h3{border:0 solid #333;padding:12px;color:#000;background:#c1c1c1;text-align:left;font-size:17px;margin:26px 0 12px}
.doc h4{border:0 solid #333;padding:2px;color:#000;background:#d9fffc;text-align:left;font-size:15px}
.doc h5{border:1px solid #333;padding:2px;color:#000;background:#fff;text-align:left;font-size:14px}
.doc .rqE{background-color:#fcd3d380;border-color:#dfb5b4;border-left:5px solid #dfb5b4;padding:.5em;margin:18px 0}
.doc .rqE::before{background-color:#fcd3d3;color:#f00;content:"Pay attention";margin-left:-.5em;margin-right:-.5em;padding-left:.5em;padding-right:.5em;font-weight:600;display:block}
.doc p,.doc li{line-height:1.55}.doc a{color:#1a5fb4}
.doc table{border-collapse:collapse;margin:12px 0;display:block;overflow-x:auto}
.doc th,.doc td{border:1px solid #ddd;padding:6px 11px;font-size:13.5px;vertical-align:top;text-align:left}
.doc th{background:#f0f0f0}
.doc code{background:#f7f0f0;color:#b3361b;border:1px solid #eadcdc;padding:0 5px;border-radius:4px;font:12.5px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.doc .codebox{position:relative;margin:14px 0}
.doc pre{background:#f5f5f5;border:1px solid #e3e3e3;border-radius:4px;padding:14px 16px;margin:0;overflow-x:auto}
.doc pre code{background:none;border:none;color:#333;padding:0}
.doc .codecopy{position:absolute;top:6px;right:6px;opacity:.35;border:1px solid #ccc;background:#fff;color:#444;border-radius:6px;padding:2px 9px;font-size:11.5px;cursor:pointer}
.doc .codebox:hover .codecopy{opacity:1}
.doc .math{font-family:'Cambria Math','STIX Two Math','Latin Modern Math',Cambria,'Times New Roman',serif;font-size:1.08em;color:#222}
.doc .mathd{display:block;text-align:center;margin:10px 0;font-size:1.15em;overflow-x:auto}
.doc .math sub,.doc .math sup{font-size:.72em;line-height:0}
.doc .mss{display:inline-block;vertical-align:middle;line-height:1;font-size:.72em;margin-left:1px}
.doc .mss>sup,.doc .mss>sub{display:block;position:static;font-size:1em;line-height:1.15}
.doc .mfrac{display:inline-block;vertical-align:middle;text-align:center;margin:0 2px}
.doc .mnum{display:block;padding:0 3px;border-bottom:1px solid #333}.doc .mden{display:block;padding:0 3px}
.doc .msq{border-top:1px solid #333;padding:0 2px}.doc .mover{text-decoration:overline}
.doc .mbig{font-size:1.45em;line-height:1;vertical-align:-.1em}.doc .mop{font-style:normal}
.doc .mdl.big{font-size:1.9em;line-height:1;vertical-align:-.12em;font-weight:200}
.doc .rqE code{background:#fff5f5}
.doc blockquote{border-left:3px solid #ddd;margin:10px 0;padding:2px 14px;color:#555}
.doc hr{border:none;border-top:1px solid #ddd}
.doc .note{color:#666;font-size:13px}
@media (max-width:900px){.help{grid-template-columns:1fr}.help aside{position:static;max-height:none}}
.btn{border:1px solid var(--line);background:var(--card);color:var(--fg);border-radius:8px;padding:5px 12px;cursor:pointer;font:inherit;font-size:12.5px}
.btn:hover:not(:disabled){border-color:var(--acc);color:var(--acc)}
.btn:disabled{opacity:.45;cursor:not-allowed}
.btn.main{background:var(--acc);border-color:var(--acc);color:#fff}
.btn.main:hover:not(:disabled){color:#fff;opacity:.9}
.row{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:6px 0 10px}
.row label{display:flex;align-items:center;gap:6px;color:var(--mut)}
.row input[type=number]{width:92px;padding:5px 8px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--fg);font:inherit}
.status{color:var(--mut);font-size:12.5px;white-space:pre-wrap}
.status.ok{color:var(--ok)}.status.err{color:var(--err);flex-basis:100%}.status.busy{color:var(--acc)}
.btn.mini{padding:2px 9px;font-size:12px}
.colors{margin:10px 0}.colhead{font-weight:600;margin-bottom:6px}.colhead .status{margin-left:12px;font-weight:400}
.colgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:4px 22px}
.colgrp{grid-column:1/-1;color:var(--mut);font-size:12px;margin-top:6px;text-transform:uppercase;letter-spacing:.5px}
.colrow{display:flex;align-items:center;gap:8px}.colrow input[type=color]{width:34px;height:26px;padding:0;border:1px solid var(--line);border-radius:6px;background:none;cursor:pointer}
.colrow input[type=range]{width:110px}.collab{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:13px}.colpct{width:42px;text-align:right;color:var(--mut);font-size:12.5px}
textarea.code{width:100%;min-height:440px;padding:12px 14px;background:var(--bg);color:var(--fg);border:1px solid var(--line);
border-radius:10px;font:12px/1.4 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;resize:vertical;tab-size:4}

.fig img{max-width:100%;height:auto;background:#fff;border-radius:10px;border:1px solid var(--line)}
.comp{display:inline-block;margin:1px 5px 1px 0;padding:0 7px;border-radius:6px;background:var(--acc2);font-size:12px}
.comp.neg{background:rgba(214,69,65,.15)}
tr.fermi td{border-top:2px dashed var(--acc)}
.sliderrow{display:flex;align-items:center;gap:12px;margin-bottom:12px;color:var(--mut)}
"""

_JS = """
function showTab(id){document.querySelectorAll('section.tab').forEach(s=>s.classList.toggle('on',s.id==='tab_'+id));
document.querySelectorAll('nav button').forEach(b=>b.classList.toggle('on',b.dataset.tab===id));window.scrollTo(0,0)}
function filterRows(inp,id){const q=inp.value.toLowerCase();
document.querySelectorAll('#'+id+' tbody tr').forEach(r=>{r.style.display=r.textContent.toLowerCase().includes(q)?'':'none'})}
function moK(i){document.querySelectorAll('.mok').forEach(e=>{e.style.display=e.id==='mok_'+i?'':'none'})}
function setThr(v){document.getElementById('thrv').textContent=Number(v).toFixed(2);
document.querySelectorAll('.comp').forEach(c=>{c.style.display=Number(c.dataset.c)>=Number(v)?'':'none'})}
document.addEventListener('DOMContentLoaded',()=>{const b=document.querySelector('nav button');const h=location.hash.slice(1);
if(b)showTab(document.getElementById('tab_'+h)?h:b.dataset.tab);
const s=document.getElementById('thr');if(s)setThr(s.value);
const ta=document.getElementById('plotcode');if(ta){readLimits();renderColors();ta.addEventListener('input',readLimits);ta.addEventListener('change',renderColors)}
helpInit()});
"""

# Clipboard, figure and Jmol buttons. The window buttons need the Python side
# of the native window (window.pywebview.api) and stay disabled in a browser.
_JS_WINDOW = r"""
const A=()=>window.pywebview&&window.pywebview.api;
function setStatus(id,msg,kind){const e=document.getElementById(id);if(!e)return;e.textContent=msg||'';e.className='status '+(kind||'')}
function fallbackCopy(text){const t=document.createElement('textarea');t.value=text;t.style.position='fixed';t.style.opacity='0';
document.body.appendChild(t);t.select();let ok=false;try{ok=document.execCommand('copy')}catch(e){}document.body.removeChild(t);return ok}
async function copyText(text){
try{if(navigator.clipboard&&window.isSecureContext){await navigator.clipboard.writeText(text);return true}}catch(e){}
if(fallbackCopy(text))return true;
try{const a=A();if(a){const r=await a.copy_text(text);return !!(r&&r.ok)}}catch(e){}
return false}
function copyPre(id,btn){copyText(document.getElementById(id).innerText).then(ok=>{
const t=btn.dataset.t||btn.textContent;btn.dataset.t=t;btn.textContent=ok?'Copied':'Copy failed';setTimeout(()=>btn.textContent=t,1500)})}
function copyBlock(btn){copyText(btn.parentElement.querySelector('code').innerText).then(ok=>{
btn.textContent=ok?'Copied':'Failed';setTimeout(()=>btn.textContent='Copy',1500)})}
function copyCode(btn){copyText(document.getElementById('plotcode').value).then(ok=>{
const t=btn.dataset.t||btn.textContent;btn.dataset.t=t;btn.textContent=ok?'Copied':'Copy failed';setTimeout(()=>btn.textContent=t,1500)})}
function toggleCode(btn){const b=document.getElementById('codebox');b.hidden=!b.hidden;btn.textContent=b.hidden?'Show code':'Hide code'}
function limitRe(n){return new RegExp('^'+n+' = (.*)$','m')}
function readLimits(){const ta=document.getElementById('plotcode');
[['E_MIN','emin'],['E_MAX','emax']].forEach(([n,id])=>{const m=ta.value.match(limitRe(n));const inp=document.getElementById(id);
if(m){const t=m[1].trim();inp.value=(t==='None'||isNaN(Number(t)))?'':t}})}
function writeLimits(){const ta=document.getElementById('plotcode');let ok=true;
[['E_MIN','emin'],['E_MAX','emax']].forEach(([n,id])=>{const v=document.getElementById(id).value.trim();
if(v!==''&&isNaN(Number(v))){ok=false;return}
ta.value=ta.value.replace(limitRe(n),n+' = '+(v===''?'None':String(Number(v))))});return ok}
let colTimer=null;
function toHex(c){const x=document.createElement('canvas').getContext('2d');x.fillStyle='#888888';x.fillStyle=c;const v=x.fillStyle;
if(v[0]==='#')return v;const m=v.match(/\d+/g)||[136,136,136];return '#'+m.slice(0,3).map(n=>(+n).toString(16).padStart(2,'0')).join('')}
function setsOf(code){const out=[];let grp=null;
for(const ln of code.split('\n')){
if(/^PDOS_SETS\s*=\s*\[/.test(ln)){grp='pDOS';continue}
if(/^COHP_SETS\s*=\s*\[/.test(ln)){grp='COHP and COBI';continue}
if(grp&&/^\]/.test(ln)){grp=null;continue}
if(!grp)continue;
const m=ln.match(/"col":\s*"([^"]+)"/);if(!m)continue;
const lab=ln.match(/"label":\s*(?:'((?:[^'\\]|\\.)*)'|"((?:[^"\\]|\\.)*)")/);
const col=ln.match(/"color":\s*(?:'([^']*)'|"([^"]*)")/);
const al=ln.match(/"alpha":\s*([0-9.eE+-]+)/);
out.push({grp:grp,id:m[1],label:lab?(lab[1]||lab[2]||m[1]):m[1],color:toHex(col?(col[1]||col[2]):'#888888'),alpha:al?parseFloat(al[1]):0.5})}
return out}
function renderColors(){const box=document.getElementById('colors');const ta=document.getElementById('plotcode');if(!box||!ta)return;
const sets=setsOf(ta.value);if(!sets.length){box.innerHTML='';return}
let h='<div class="colhead">Colors and fill opacity<span class="status">Pick a color or move the slider: the figure is redrawn. COBI uses the colors of COHP.</span></div><div class="colgrid">';
let last='';
sets.forEach(s=>{if(s.grp!==last){h+='<div class="colgrp">'+s.grp+'</div>';last=s.grp}
const pct=Math.round(s.alpha*100);
h+='<div class="colrow"><input type="color" value="'+s.color+'" data-id="'+s.id+'" oninput="colEdit(this,\'c\')">'
+'<span class="collab" title="'+escHtml(s.label)+'">'+escHtml(s.label)+'</span>'
+'<input type="range" min="0" max="100" value="'+pct+'" data-id="'+s.id+'" oninput="colEdit(this,\'a\')">'
+'<span class="colpct" id="pct_'+s.id+'">'+pct+' %</span></div>'});
box.innerHTML=h+'</div>'}
function colEdit(el,kind){const ta=document.getElementById('plotcode');const id=el.dataset.id;
const lines=ta.value.split('\n');const key='"col": "'+id+'"';
for(let i=0;i<lines.length;i++){if(lines[i].indexOf(key)<0)continue;
if(kind==='c'){lines[i]=lines[i].replace(/("color":\s*)(?:'[^']*'|"[^"]*")/,"$1'"+el.value+"'")}
else{lines[i]=lines[i].replace(/("alpha":\s*)[0-9.eE+-]+/,'$1'+(el.value/100).toFixed(2));
const p=document.getElementById('pct_'+id);if(p)p.textContent=el.value+' %'}
break}
ta.value=lines.join('\n');clearTimeout(colTimer);colTimer=setTimeout(figUpdate,350)}
async function figUpdate(){const a=A();if(!a)return;
if(!writeLimits()){setStatus('fig_status','The energy limits must be numbers.','err');return}
setStatus('fig_status','Drawing...','busy');
try{const r=await a.render_figure(document.getElementById('plotcode').value);
if(r.ok){document.getElementById('figimg').src='data:image/png;base64,'+r.png;setStatus('fig_status','Figure updated.','ok')}
else{setStatus('fig_status',r.error,'err')}}catch(e){setStatus('fig_status',String(e),'err')}}
async function figSave(){const a=A();if(!a)return;
if(!writeLimits()){setStatus('fig_status','The energy limits must be numbers.','err');return}
setStatus('fig_status','Saving...','busy');
try{const r=await a.save_figure(document.getElementById('plotcode').value);
if(r.ok){setStatus('fig_status','Saved '+r.py+(r.svg?' and '+r.svg:'')+'.','ok')}
else{setStatus('fig_status',(r.py?'Saved '+r.py+' but the script failed:\n':'')+r.error,'err')}}catch(e){setStatus('fig_status',String(e),'err')}}
function figReset(){const ta=document.getElementById('plotcode');ta.value=ta.defaultValue;readLimits();renderColors();figUpdate()}
async function refreshJmol(){const a=A();if(!a)return;
try{const r=await a.jmol_status();const e=document.getElementById('jmol_status');
if(e){e.textContent=r.text;e.className='alert '+(r.found?'info':'warn')}}catch(e){}}
async function locateJmol(){const a=A();if(!a)return;
try{const r=await a.choose_jmol();const e=document.getElementById('jmol_status');
if(e&&r&&r.text){e.textContent=r.text;e.className='alert '+(r.found?'info':'warn')}}catch(e){}}
async function loadJmol(btn){const a=A();if(!a)return;const id='st_'+btn.dataset.key;
setStatus(id,'Starting Jmol...','busy');
try{const r=await a.load_in_jmol(btn.dataset.spt);setStatus(id,r.ok?r.message:r.error,r.ok?'ok':'err')}
catch(e){setStatus(id,String(e),'err')}}
async function showMo(btn,spt,n){const a=A();if(!a)return;const row=btn.closest('tr');const old=btn.textContent;btn.textContent='...';
try{const r=await a.show_mo(spt,n);btn.textContent=old;const el=document.getElementById('mo_status');
if(el){el.textContent=r.ok?r.message:r.error;el.className='status '+(r.ok?'ok':'err')}}
catch(e){btn.textContent=old;const el=document.getElementById('mo_status');if(el){el.textContent=String(e);el.className='status err'}}}
let HELP=null;
function normText(s){let o='';for(const c of s){o+=c.charCodeAt(0)>127?c.normalize('NFD')[0].toLowerCase():c.toLowerCase()}return o}
function escHtml(s){return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')}
function markHtml(raw,tokens){const n=normText(raw);const r=[];
tokens.forEach(t=>{let i=n.indexOf(t);while(i>=0){r.push([i,i+t.length]);i=n.indexOf(t,i+t.length)}});
r.sort((a,b)=>a[0]-b[0]);let o='',p=0;
for(const [a,b] of r){if(a<p)continue;o+=escHtml(raw.slice(p,a))+'<mark>'+escHtml(raw.slice(a,b))+'</mark>';p=b}
return o+escHtml(raw.slice(p))}
function helpInit(){const e=document.getElementById('helpdata');if(!e)return;
HELP=JSON.parse(e.textContent);HELP.forEach(s=>{s.nt=normText(s.title);s.nx=normText(s.text)});helpSearch();
document.getElementById('doc').addEventListener('click',ev=>{const a=ev.target.closest('a');if(!a)return;
const h=a.getAttribute('href')||'';
if(h.startsWith('#')){ev.preventDefault();helpGo(h.slice(1))}
else if(/^https?:/.test(h)){if(!openUrl(h))return;ev.preventDefault()}})}
function helpGo(id){const el=document.getElementById(id);if(!el)return;el.scrollIntoView({behavior:'smooth',block:'start'});
el.classList.add('flash');setTimeout(()=>el.classList.remove('flash'),1500)}
function helpSearch(){if(!HELP)return;const q=document.getElementById('hq').value;
const tokens=normText(q).split(/[^a-z0-9_.\-]+/).filter(Boolean);const box=document.getElementById('hres');
if(!tokens.length){box.innerHTML=HELP.filter(s=>s.level<=3&&s.title).map(s=>
"<a class='toc l"+s.level+"' href='#' onclick=\"helpGo('"+s.id+"');return false\">"+escHtml(s.title)+"</a>").join('');return}
const hits=[];HELP.forEach(s=>{let score=0,all=true;
tokens.forEach(t=>{let c=0,i=s.nx.indexOf(t);while(i>=0&&c<20){c++;i=s.nx.indexOf(t,i+t.length)}
const inTitle=s.nt.indexOf(t)>=0;if(!c&&!inTitle)all=false;score+=(inTitle?10:0)+Math.min(c,5)});
if(score>0)hits.push({s,score:score+(all?1000:0),all})});
hits.sort((a,b)=>b.score-a.score);
if(!hits.length){box.innerHTML="<p class='note'>No section matches.</p>";return}
box.innerHTML="<p class='note'>"+hits.length+" section"+(hits.length>1?"s":"")+(hits.some(h=>!h.all)?" (the first ones have all the words)":"")+"</p>"+
hits.slice(0,30).map(h=>{const s=h.s;let i=-1;tokens.forEach(t=>{const j=s.nx.indexOf(t);if(j>=0&&(i<0||j<i))i=j});
const snip=i>=0?(i>50?'...':'')+markHtml(s.text.slice(Math.max(0,i-50),i+140),tokens)+'...':'';
return "<a class='hit' href='#' onclick=\"helpGo('"+s.id+"');return false\"><b>"+markHtml(s.title,tokens)+"</b><span>"+snip+"</span></a>"}).join('')}
function openUrl(url){const a=A();if(a){a.open_url(url);return false}return true}
window.addEventListener('pywebviewready',()=>{document.querySelectorAll('.needwin').forEach(b=>b.disabled=false);
setStatus('fig_status','');document.querySelectorAll('.winnote').forEach(n=>n.style.display='none');refreshJmol()});
"""


def _page(title: str, subtitle: str, chips: list[tuple[str, str]], tabs: list[tuple[str, str, str]]) -> str:
    """Assemble a page: header with chips, tab bar and one section per tab."""
    chip_html = "".join("<span class='chip %s'>%s</span>" % (c, html.escape(t)) for t, c in chips)
    nav = "".join("<button data-tab='%s' onclick=\"showTab('%s')\">%s</button>" % (i, i, html.escape(n))
                  for i, n, _ in tabs)
    body = "".join("<section class='tab' id='tab_%s'>%s</section>" % (i, content) for i, _, content in tabs)
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>" + html.escape(title)
        + "</title><link rel='icon' type='image/png' href='data:image/png;base64," + _ICON_PNG_B64
        + "'><style>" + _CSS + "</style></head><body><header><a class='doclink' href='" + DOC_URL
        + "' target='_blank' rel='noopener' onclick='return openUrl(this.href)'>Online documentation</a><h1>" + html.escape(title) + "</h1><div class='sub'>"
        + html.escape(subtitle) + "</div><div class='chips'>" + chip_html + "</div><nav>" + nav
        + "</nav></header><main>" + body + "</main><script>" + _JS + _JS_WINDOW + "</script></body></html>"
    )


def _card(title: str, content: str, note: str = "") -> str:
    return ("<div class='card'><h2>" + html.escape(title) + "</h2>"
            + ("<p class='note'>" + html.escape(note) + "</p>" if note else "") + content + "</div>")


def _stat(key: str, value: str, small: str = "") -> str:
    return ("<div class='stat'><div class='k'>" + html.escape(key) + "</div><div class='v'>" + html.escape(value)
            + (" <small>" + html.escape(small) + "</small>" if small else "") + "</div></div>")


def _alerts(lines: list[str], kind: str = "warn") -> str:
    return "".join("<div class='alert " + kind + "'>" + html.escape(strip_ansi(t)) + "</div>" for t in lines if t.strip())


def _pre(text: str, pid: str, copy: bool = False) -> str:
    button = ("<div class='row'><button class='btn' onclick=\"copyPre('" + pid + "',this)\">Copy</button></div>"
              if copy else "")
    return button + "<pre id='" + pid + "'>" + html.escape(strip_ansi(text)) + "</pre>"


def _figure_svg(run: "sl.SelectLobster") -> str:
    """The combined pDOS/COHP/COBI figure as an inline PNG image, or '' without matplotlib.

    A PNG keeps the page light: the curves have thousands of points, so the SVG
    of the same figure weighs several MB (it is still written by --plots).
    """
    try:
        import matplotlib

        backend = matplotlib.get_backend()
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        pdos_keys = [k for k in run.pdos_profiles if k != "total"]
        cohp_keys = list(run.cohp_coop_profiles) or None
        fig, _ = sl.plot_pdos_cohp_figure(run, pdos_keys=pdos_keys, cohp_keys=cohp_keys)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=170)
        plt.close(fig)
        try:
            matplotlib.use(backend, force=True)
        except Exception:
            pass
        import base64

        return "<img alt='pDOS, COHP and COBI' src='data:image/png;base64," + base64.b64encode(buf.getvalue()).decode() + "'>"
    except Exception:
        return ""


# Window icon (256 x 256 PNG, drawn from selectlobster_icon.svg): a COHP profile, antibonding above
# and bonding below the dashed Fermi level.
_ICON_PNG_B64 = (
    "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"
)

DOC_URL = "https://pyphyschemtools.readthedocs.io/en/latest/theoryDocs/SelectLobster.html"
_DOC_NAMES = ("SelectLobster.md", "SelectLOBSTER.md")


def find_doc_file() -> Path | None:
    """The documentation file shipped with the module, or None.

    Looked for next to the module (the copy installed with the package), then in
    ``theoryDocs``, ``docs/theoryDocs`` and ``docs/source/theoryDocs`` of the module
    folder and of its two parents (a source checkout).
    """
    here = Path(__file__).resolve().parent
    for folder in (here, *(root / sub for root in (here, here.parent, here.parent.parent)
                           for sub in ("theoryDocs", "docs/theoryDocs", "docs/source/theoryDocs"))):
        for name in _DOC_NAMES:
            if (folder / name).is_file():
                return folder / name
    return None


_TEX_GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ϵ", "varepsilon": "ε",
    "zeta": "ζ", "eta": "η", "theta": "θ", "vartheta": "ϑ", "iota": "ι", "kappa": "κ",
    "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ", "varrho": "ϱ",
    "sigma": "σ", "varsigma": "ς", "tau": "τ", "upsilon": "υ", "phi": "ϕ", "varphi": "φ",
    "chi": "χ", "psi": "ψ", "omega": "ω",
}
_TEX_GREEK_UP = {
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π",
    "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
}
_TEX_SYMBOLS = {
    "cdot": "·", "times": "×", "pm": "±", "mp": "∓", "leq": "≤", "le": "≤", "geq": "≥",
    "ge": "≥", "neq": "≠", "ne": "≠", "approx": "≈", "sim": "∼", "propto": "∝", "infty": "∞",
    "partial": "∂", "nabla": "∇", "rightarrow": "→", "to": "→", "leftarrow": "←",
    "leftrightarrow": "↔", "Rightarrow": "⇒", "Leftrightarrow": "⇔", "langle": "⟨",
    "rangle": "⟩", "dots": "…", "ldots": "…", "cdots": "⋯", "circ": "∘", "hbar": "ħ",
    "ell": "ℓ", "in": "∈", "forall": "∀", "exists": "∃", "oplus": "⊕", "otimes": "⊗",
    "dagger": "†", "star": "⋆", "ast": "∗", "equiv": "≡", "gg": "≫", "ll": "≪",
    "uparrow": "↑", "downarrow": "↓", "lbrace": "{", "rbrace": "}", "vert": "|", "Vert": "‖",
    "AA": "Å", "degree": "°", "perp": "⊥", "parallel": "∥", "angle": "∠", "%": "%", "&": "&",
    "#": "#", "_": "_", "{": "{", "}": "}", "|": "‖", "$": "$",
}
_TEX_BIG = {"sum": "∑", "int": "∫", "prod": "∏", "oint": "∮"}
_TEX_SPACES = {",": "&thinsp;", ";": "&ensp;", ":": "&ensp;", "!": "", "quad": "&emsp;",
               "qquad": "&emsp;&emsp;", " ": " "}
_TEX_OPS = {"sin", "cos", "tan", "exp", "log", "ln", "Re", "Im", "det", "max", "min", "lim",
            "arg", "tr", "sinh", "cosh", "tanh", "sup", "inf"}
_TEX_STYLES = {"mathrm": "rm", "text": "rm", "textrm": "rm", "operatorname": "rm",
               "mathbf": "bf", "boldsymbol": "bf", "bm": "bf", "textbf": "bf",
               "mathbb": "rm", "mathcal": "it", "mathit": "it", "mathsf": "rm", "mathtt": "rm"}
_TEX_ACCENTS = {"tilde": "\u0303", "hat": "\u0302", "bar": "\u0304", "vec": "\u20d7",
                "dot": "\u0307", "ddot": "\u0308", "widetilde": "\u0303", "widehat": "\u0302"}
_TEX_DELIMS = {".": "", "\\{": "{", "\\}": "}", "\\|": "‖", "\\langle": "⟨", "\\rangle": "⟩",
               "\\vert": "|", "\\Vert": "‖", "\\lbrace": "{", "\\rbrace": "}"}


def _tex_scripts(sub: "str | None", sup: "str | None") -> str:
    if sub is None and sup is None:
        return ""
    if sup is None:
        return "<sub>%s</sub>" % sub
    if sub is None:
        return "<sup>%s</sup>" % sup
    return "<span class='mss'><sup>%s</sup><sub>%s</sub></span>" % (sup, sub)


def _tex_arg(tk: list[str], i: int, style: str) -> tuple[str, int]:
    """One argument: a braced group or a single token."""
    while i < len(tk) and tk[i] == " ":
        i += 1
    if i >= len(tk):
        return "", i
    if tk[i] == "{":
        inner, j = _tex_seq(tk, i + 1, style)
        return inner, min(j + 1, len(tk))
    return _tex_atom(tk, i, style)


def _tex_seq(tk: list[str], i: int, style: str) -> tuple[str, int]:
    """Atoms with their scripts, up to the closing brace or ``\\right``."""
    out: list[str] = []
    while i < len(tk) and tk[i] not in ("}", "\\right"):
        if tk[i] in ("^", "_"):
            node = ""
        else:
            node, i = _tex_atom(tk, i, style)
        sub = sup = None
        while i < len(tk) and tk[i] in ("^", "_"):
            kind = tk[i]
            arg, i = _tex_arg(tk, i + 1, style)
            if kind == "^":
                sup = arg
            else:
                sub = arg
        out.append(node + _tex_scripts(sub, sup))
    return "".join(out), i


def _tex_atom(tk: list[str], i: int, style: str) -> tuple[str, int]:
    """One symbol, command or group; returns its HTML and the next index."""
    t = tk[i]
    i += 1
    if t == "{":
        inner, j = _tex_seq(tk, i, style)
        return inner, min(j + 1, len(tk))
    if t.startswith("\\"):
        name = t[1:]
        if name in _TEX_SPACES:
            return _TEX_SPACES[name], i
        if name == "frac" or name == "dfrac":
            num, i = _tex_arg(tk, i, style)
            den, i = _tex_arg(tk, i, style)
            return ("<span class='mfrac'><span class='mnum'>%s</span>"
                    "<span class='mden'>%s</span></span>" % (num, den)), i
        if name == "sqrt":
            arg, i = _tex_arg(tk, i, style)
            return "√<span class='msq'>%s</span>" % arg, i
        if name in _TEX_STYLES:
            arg, i = _tex_arg(tk, i, _TEX_STYLES[name])
            return arg, i
        if name in _TEX_ACCENTS:
            arg, i = _tex_arg(tk, i, style)
            return arg + _TEX_ACCENTS[name], i
        if name == "overline":
            arg, i = _tex_arg(tk, i, style)
            return "<span class='mover'>%s</span>" % arg, i
        if name == "left":
            return _tex_left(tk, i, style)
        if name == "right":  # a stray one: just its delimiter
            return _tex_delim(tk, i)
        if name in _TEX_GREEK:
            ch = _TEX_GREEK[name]
            return (ch if style == "rm" else "<b>%s</b>" % ch if style == "bf" else "<i>%s</i>" % ch), i
        if name in _TEX_GREEK_UP:
            return _TEX_GREEK_UP[name], i
        if name in _TEX_BIG:
            return "<span class='mbig'>%s</span>" % _TEX_BIG[name], i
        if name in _TEX_SYMBOLS:
            return _TEX_SYMBOLS[name], i
        if name in _TEX_OPS:
            return "<span class='mop'>%s</span>&thinsp;" % name, i
        if name == "\\":
            return "<br>", i
        return html.escape(name, quote=False), i  # unknown command: its name, upright
    if t == " ":
        return (" " if style == "rm" else ""), i
    if t == "-":
        return "−", i
    if t == "*":
        return "∗", i
    if t == "'":
        return "′", i
    if t.isalpha():
        if style == "rm":
            return html.escape(t, quote=False), i
        return ("<b>%s</b>" if style == "bf" else "<i>%s</i>") % html.escape(t, quote=False), i
    return html.escape(t, quote=False), i


def _tex_delim(tk: list[str], i: int) -> tuple[str, int]:
    if i >= len(tk):
        return "", i
    d = tk[i]
    return _TEX_DELIMS.get(d, d), i + 1


def latex_to_html(tex: str) -> str:
    """Render a LaTeX formula (the usual subset of the documentation) as HTML.

    Handles sub and superscripts, fractions, roots, Greek letters, ``\\mathrm``,
    ``\\mathbf``, ``\\left ... \\right``, sums and integrals with limits, accents
    and the common symbols. It needs no network and no JavaScript library.
    Commands that are not known are written with their name.

    Parameters
    ----------
    tex : str
        The formula, without the dollar signs.

    Returns
    -------
    str
        HTML, to be placed in a ``math`` span.
    """
    tex = re.sub(r"\\\\(?=[A-Za-z])", r"\\", tex)  # a doubled backslash typed before a command
    tk = re.findall(r"\\[A-Za-z]+|\\.|[{}^_]|[^\\{}^_]", tex)
    out: list[str] = []
    i = 0
    while i < len(tk):
        chunk, i = _tex_seq(tk, i, "")
        out.append(chunk)
        if i < len(tk):  # a stray closing brace or \right
            if tk[i] == "\\right":
                d, i = _tex_delim(tk, i + 1)
                out.append(d)
            else:
                i += 1
    return "".join(out)


def _tex_left(tk: list[str], i: int, style: str) -> tuple[str, int]:
    """``\\left d ... \\right d``; the delimiters grow when the content holds a fraction."""
    d, i = _tex_delim(tk, i)
    inner, i = _tex_seq(tk, i, style)
    close = ""
    if i < len(tk) and tk[i] == "\\right":
        close, i = _tex_delim(tk, i + 1)
    cls = "mdl big" if "mfrac" in inner else "mdl"
    return ("<span class='%s'>%s</span>%s<span class='%s'>%s</span>"
            % (cls, html.escape(d, quote=False), inner, cls, html.escape(close, quote=False))), i


def _inline_md(text: str) -> str:
    """Inline Markdown (code, math, links, bold, italic) to HTML."""
    kept: list[str] = []

    def keep(match: "re.Match[str]") -> str:
        kept.append(match.group(0))
        return "\x00%d\x00" % (len(kept) - 1)

    text = re.sub(r"`[^`]+`", keep, text)
    text = re.sub(r"\$\$.+?\$\$|\$[^$\n]+\$", keep, text)
    text = html.escape(text, quote=False)
    text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)",
                  lambda m: "<a href='%s'>%s</a>" % (html.escape(m.group(2), quote=True), m.group(1)), text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<![\*\w])\*(?!\s)(.+?)(?<!\s)\*(?![\*\w])", r"<em>\1</em>", text)

    def restore(match: "re.Match[str]") -> str:
        raw = kept[int(match.group(1))]
        if raw.startswith("`"):
            return "<code>" + html.escape(raw[1:-1], quote=False) + "</code>"
        display = raw.startswith("$$")
        inner = raw[2:-2] if display else raw[1:-1]
        try:
            body = latex_to_html(inner)
        except Exception:  # never lose a formula: show its source
            body = html.escape(inner, quote=False)
        return ("<span class='math%s' title='%s'>%s</span>"
                % (" mathd" if display else "", html.escape(inner.strip(), quote=True), body))

    return re.sub(r"\x00(\d+)\x00", restore, text)


def _plain_text(fragment: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", fragment))).strip()


def markdown_to_html(md: str) -> tuple[str, list[dict]]:
    """Convert the documentation (headings, paragraphs, lists, tables, code) to HTML.

    A small converter for the subset of Markdown used by the documentation of
    selectlobster; formulas are kept as LaTeX text, in a ``math`` span.

    Returns
    -------
    html : str
        The document.
    sections : list of dict
        One entry per heading: ``id`` (anchor of the heading), ``title``,
        ``level`` and ``text`` (plain text of the section, for the search).
    """
    lines = md.splitlines()
    out: list[str] = []
    sections: list[dict] = [{"id": "doc_top", "title": "Introduction", "level": 1, "text": ""}]
    used: set[str] = set()
    para: list[str] = []

    def add(fragment: str, plain: str | None = None) -> None:
        out.append(fragment)
        sections[-1]["text"] += " " + (_plain_text(fragment) if plain is None else plain)

    def flush() -> None:
        if para:
            add("<p>" + _inline_md(" ".join(para)) + "</p>")
            para.clear()

    def cells(row: str) -> list[str]:
        parts = re.split(r"(?<!\\)\|(?=(?:[^`]*`[^`]*`)*[^`]*$)", row.strip())
        return [c.strip().replace("\\|", "|") for c in parts[1:-1]]

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("```"):
            flush()
            i += 1
            code: list[str] = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            add("<div class='codebox'><button class='codecopy' title='Copy the code' onclick='copyBlock(this)'>Copy</button>"
                "<pre><code>" + html.escape("\n".join(code), quote=False) + "</code></pre></div>", " ".join(code))
        elif not stripped:
            flush()
        elif re.match(r"^#{1,6}\s", stripped):
            flush()
            level = len(stripped) - len(stripped.lstrip("#"))
            title = stripped[level:].strip()
            slug = re.sub(r"[^a-z0-9]+", "-", re.sub(r"[`*$]", "", title).lower()).strip("-") or "section"
            ident, n = "doc_" + slug, 2
            while ident in used:
                ident, n = "doc_%s-%d" % (slug, n), n + 1
            used.add(ident)
            sections.append({"id": ident, "title": _plain_text(_inline_md(title)), "level": level, "text": ""})
            out.append("<h%d id='%s'>%s</h%d>" % (level, ident, _inline_md(title), level))
        elif re.match(r"^-{3,}$", stripped):
            flush()
            out.append("<hr>")
        elif stripped.startswith("<"):
            flush()
            out.append(stripped)
        elif stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            flush()
            head = cells(stripped)
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(cells(lines[i]))
                i += 1
            i -= 1
            table = ("<table><thead><tr>" + "".join("<th>%s</th>" % _inline_md(c) for c in head) + "</tr></thead><tbody>"
                     + "".join("<tr>" + "".join("<td>%s</td>" % _inline_md(c) for c in r) + "</tr>" for r in rows)
                     + "</tbody></table>")
            add(table)
        elif re.match(r"^\s*([-*]|\d+\.)\s+", line):
            flush()
            ordered = bool(re.match(r"^\s*\d+\.", line))
            items: list[tuple[int, str]] = []
            while i < len(lines) and (re.match(r"^\s*([-*]|\d+\.)\s+", lines[i])
                                      or (lines[i].startswith("  ") and lines[i].strip() and items)):
                m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", lines[i])
                if m:
                    items.append((len(m.group(1)), m.group(3)))
                else:
                    items[-1] = (items[-1][0], items[-1][1] + " " + lines[i].strip())
                i += 1
            i -= 1
            tag = "ol" if ordered else "ul"
            add("<%s>" % tag + "".join("<li style='margin-left:%dpx'>%s</li>" % (indent * 8, _inline_md(t))
                                        for indent, t in items) + "</%s>" % tag)
        elif stripped.startswith(">"):
            flush()
            quote = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quote.append(lines[i].strip().lstrip(">").strip())
                i += 1
            i -= 1
            add("<blockquote>" + _inline_md(" ".join(quote)) + "</blockquote>")
        else:
            para.append(stripped)
        i += 1
    flush()
    return "\n".join(out), sections


def _help_tab() -> str:
    """Help tab: the documentation with a table of contents and a keyword search."""
    link = ("<a href='" + DOC_URL + "' target='_blank' rel='noopener' onclick='return openUrl(this.href)'>"
            "online documentation</a>")
    path = find_doc_file()
    if path is None:
        return ("<div class='card'><h2>Help</h2><p class='note'>The documentation file was not found next to the module. "
                "Read the " + link + ".</p></div>")
    body, sections = markdown_to_html(path.read_text(encoding="utf-8"))
    data = json.dumps(sections, ensure_ascii=True).replace("</", "<\\/")
    return (
        "<div class='help'><aside><input id='hq' type='search' placeholder='Search the documentation...' "
        "oninput='helpSearch()'><div id='hres'></div></aside>"
        "<article class='doc' id='doc'><p class='note'>The same text as the " + link
        + " (formulas appear as LaTeX source).</p>" + body + "</article></div>"
        "<script type='application/json' id='helpdata'>" + data + "</script>"
    )


PLOT_SCRIPT_NAME = "plot_pdos_cohp.py"


def build_plot_code(run: "sl.SelectLobster") -> str:
    """Code of the pDOS/COHP/COBI figure, as written by ``--plots``.

    The script reads ``pdos.csv`` and ``cohp_coop.csv`` (written in the LOBSTER
    folder) and draws the figure with matplotlib. The window shows it, lets the
    user edit it and runs it again.
    """
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / PLOT_SCRIPT_NAME
        sl.write_pdos_cohp_plot_script(run, path, run.lobster_dir)
        return path.read_text(encoding="utf-8")


def _figure_tab(image_html: str, code: str) -> str:
    """Figure tab: energy limits, update and save buttons, editable code."""
    bar = (
        "<div class='row'>"
        "<label>E min <input id='emin' type='number' step='0.5' placeholder='auto'></label>"
        "<label>E max <input id='emax' type='number' step='0.5' placeholder='auto'></label><span class='status'>eV</span>"
        "<button class='btn main needwin' disabled onclick='figUpdate()'>Update figure</button>"
        "<button class='btn needwin' disabled onclick='figSave()'>Save .py and .svg</button>"
        "<button class='btn needwin' disabled onclick='figReset()'>Reset</button>"
        "<button class='btn' onclick='toggleCode(this)'>Show code</button>"
        "<span class='status winnote'>The buttons need the native window (pywebview).</span>"
        "<span id='fig_status' class='status'></span></div>"
        "<div id='colors' class='colors'></div>"
    )
    image = "<div class='fig'>" + (image_html.replace("<img ", "<img id='figimg' ", 1) if image_html
                                   else "<p class='note'>matplotlib is needed for the figure.</p>") + "</div>"
    editor = (
        "<div id='codebox' hidden><div class='row'><button class='btn' onclick='copyCode(this)'>Copy code</button>"
        "<span class='status'>Edit the code by hand, then press Update figure. E_MIN and E_MAX follow the two fields above.</span></div>"
        "<textarea id='plotcode' class='code' spellcheck='false'>" + html.escape(code) + "</textarea></div>"
    )
    return ("<div class='card'><h2>Figure</h2><p class='note'>COHP, COBI and pDOS on the same energy axis. "
            "Update redraws the figure from the code with the energy limits above; Save writes "
            + html.escape(PLOT_SCRIPT_NAME) + " and the SVG in the LOBSTER folder.</p>" + bar + image + editor + "</div>")


def _jmol_tab(items: list[dict]) -> str:
    """Jmol tab: Jmol status and one card per script, with Copy and Load in Jmol."""
    status = WindowApi({"workdir": "."}).jmol_status()
    help_text = (
        "Jmol is a Java program. On Linux, install it with your package manager (for instance sudo apt install jmol on "
        "Debian and Ubuntu). On Windows and macOS, download the binary archive from jmol.sourceforge.net and unzip it "
        "anywhere (Java is needed), then press Locate Jmol and choose jmol.bat, jmol.sh or Jmol.jar: the choice is kept "
        "for the next runs. The environment variable SELECTLOBSTER_JMOL can also hold the Jmol command."
    )
    top = (
        "<div class='card'><h2>Jmol</h2>"
        "<div id='jmol_status' class='alert " + ("info" if status["found"] else "warn") + "'>" + html.escape(status["text"]) + "</div>"
        "<div class='row'><button class='btn needwin' disabled onclick='locateJmol()'>Locate Jmol...</button>"
        "<span class='status winnote'>The buttons need the native window (pywebview).</span></div>"
        "<p class='note'>" + html.escape(help_text) + "</p></div>"
    )
    cards = ""
    for it in items:
        pid = "p_jmol_" + it["key"]
        cards += (
            "<div class='card'><h2>" + html.escape(it["title"]) + "</h2>"
            "<div class='row'><button class='btn' onclick=\"copyPre('" + pid + "',this)\">Copy script</button>"
            "<button class='btn main needwin' disabled data-key='" + html.escape(it["key"]) + "' data-spt='" + html.escape(it["file"])
            + "' onclick='loadJmol(this)'>Load in Jmol</button><span id='st_" + html.escape(it["key"]) + "' class='status'></span></div>"
            "<pre id='" + pid + "'>" + html.escape(it["text"]) + "</pre>"
            "<p class='note'>Saved as " + html.escape(it["file"]) + " in the LOBSTER folder. From a terminal there: jmol -s "
            + html.escape(it["file"]) + "</p></div>"
        )
    return top + (cards or "<div class='card'><p class='note'>No Jmol script for this run.</p></div>")


def render_report_html(
    run: "sl.SelectLobster",
    atoms_table: pd.DataFrame,
    text_report: str,
    notes: dict[str, list[str]] | None = None,
    jmol_items: list[dict] | None = None,
    plot_code: str | None = None,
    mo_items: list[dict] | None = None,
    mo_threshold: float = 0.20,
    mo_error: str = "",
) -> str:
    """The main window: summary, atoms, bonds, pairs, pDOS, figure, Jmol, text.

    Parameters
    ----------
    run : SelectLobster
        A finished run (profiles, charges and fragment charges computed).
    atoms_table : pandas.DataFrame
        Output of `select_lobster.atom_descriptor_table`.
    text_report : str
        The terminal report as text (shown in the last tab).
    notes : dict, optional
        ``{"warnings": [...], "errors": [...]}``, shown in the summary.
    jmol_items : list of dict, optional
        Output of `select_lobster.write_jmol_script_files`. Default: the scripts
        are written in the LOBSTER folder now.
    plot_code : str, optional
        Code of the editable figure. Default: `build_plot_code`.
    """
    notes = notes or {}
    polarized = run.cohp_header.n_spin == 2
    name = run.lobster_dir.resolve().name
    formula = _formula(run)
    atoms = build_atoms_table(run, atoms_table)
    bonds = build_bonds_table(run)
    pairs = build_pairs_table(run)
    pdos = build_pdos_table(run)

    # -- summary
    n_elec, mag = run.outcar_electron_count if run.outcar_electron_count is not None else (None, None)
    total = run.pdos_profiles["total"].attrs["band_metrics"]
    n_int = total["alpha"]["integrated_dos_smearing"] + (total["beta"]["integrated_dos_smearing"] if polarized else 0.0)
    spill = sl.read_lobster_spilling(run.lobster_dir)
    stats = [
        _stat("Atoms", str(run.structure.n_atoms), formula),
        _stat("Electrons (integrated pDOS)", "%.1f" % n_int, ("VASP %.1f" % n_elec) if n_elec else ""),
        _stat("Fermi level", "%.2f" % run.cohp_header.e_fermi, "eV"),
        _stat("Spin", "polarized" if polarized else "restricted",
              ("M = %.2f" % mag) if (polarized and mag is not None) else ""),
    ]
    if run.mid_gap is not None:
        g = run.mid_gap
        stats.append(_stat("HOMO-LUMO gap", "%.2f" % g["gap"], "eV, middle of the gap"))
    if spill:
        stats.append(_stat("Charge spilling", "%.2f %%" % spill[0][1], "LOBSTER"))
    alerts = ""
    if run.mid_gap is not None:
        g = run.mid_gap
        alerts += _alerts(["Non-metallic system: the pDOS is integrated up to the middle of the gap (%+.2f eV from "
                           "the Fermi level of VASP). Use --ef-no-mid-gap to keep the VASP value." % g["shift"]], "info")
    for key, kind in (("warnings", "warn"), ("errors", "err")):
        alerts += _alerts(notes.get(key, []), kind)
    timings = pd.DataFrame([{"step": k.replace("_", " "), "time": v} for k, v in run.timings.items()])
    summary = (
        alerts + "<div class='grid'>" + "".join(stats) + "</div>"
        + _card("LOBSTER run", _pre("\n".join(sl.lobster_settings_lines(run.lobster_dir)) or "No lobsterin or lobsterout found.", "p_settings"))
        + _card("Electron count", _pre(sl.format_electron_summary(run), "p_electrons"))
        + _card("Timings", html_table(timings, [Col("step", "Step", text=True), Col("time", "Time", "s", "{:.3f}", "bar")], table_id="t_timings"))
    )

    # -- atoms
    acols = [
        Col("label", "Atom", text=True),
        Col("s", "s", "e", "{:.2f}", group="Mulliken population"), Col("p", "p", "e", group="Mulliken population"),
        Col("d", "d", "e", group="Mulliken population"), Col("total", "Total", "e", group="Mulliken population"),
        Col("charge", "Charge", "e", "{:+.2f}", "div", 1.0, group="Mulliken population"),
        Col("charge_lobster", "LOBSTER", "e", "{:+.2f}", "div", 1.0, group="Mulliken population"),
    ]
    if polarized:
        acols += [Col("magmom_" + k, k, "muB", "{:+.2f}", "div", group="Magnetic moment") for k in ("s", "p", "d")]
        acols.append(Col("magmom", "Total", "muB", "{:+.2f}", "div", group="Magnetic moment"))
    acols += [
        Col("valence", "Valence", "", "{:.2f}", "seq", group="Bonding"),
        Col("ox", "Ox. score", "", "{:+.2f}", "div", 3.0, group="Bonding"),
        Col("cn", "CN", "", "{:.0f}", group="Bonding"),
        Col("icohp_sum", "-ICOHP sum", "eV", "{:.1f}", "seq", group="Bonding"),
        Col("icohp_mean", "-ICOHP mean", "eV", "{:.1f}", group="Bonding"),
        Col("icohp_mean_kcal", "-ICOHP mean", "kcal.mol-1", "{:.1f}", group="Bonding"),
        Col("icobi_sum", "ICOBI sum", "bond order", "{:.2f}", "bar", group="Bond order"),
        Col("valence_far", "Far valence", "bond order", "{:.2f}", group="Bond order"),
    ]
    tot = {"label": "Total"}
    for key in ("s", "p", "d", "total"):
        tot[key] = "%.1f" % atoms[key].sum()
    tot["charge"] = "%+.2f" % (round(float(atoms["charge"].sum()), 2) + 0.0)
    tot["charge_lobster"] = "%+.2f" % (round(float(atoms["charge_lobster"].sum()), 2) + 0.0)
    if polarized:
        tot["magmom"] = "%+.2f" % atoms["magmom"].sum()
    if atoms["ox"].notna().any():
        tot["ox"] = "%+.2f" % (round(float(atoms["ox"].sum()), 2) + 0.0)
    atoms_html = _card(
        "Atomic descriptors", html_table(atoms, acols, tot, table_id="t_atoms", filterable=len(atoms) > 12),
        "Populations computed with the Gaussian smearing window. Valence and ICOBI are bond orders; the far valence is "
        "the part of the valence carried by atoms not listed in the cohpGenerator lines.",
    )
    coverage = sl.bond_order_coverage_lines(atoms_table)
    extra = sl.oxidation_score_sum_lines(run, atoms_table) + sl.charge_anomaly_lines(run)
    atoms_html = _alerts(coverage, "warn" if len(coverage) > 1 else "info") + _alerts(extra, "warn") + atoms_html

    # -- bonds
    bcols = [
        Col("legend", "Set", text=True), Col("selection", "Selection", text=True),
        Col("n_pairs", "Pairs", "", "{:.0f}"),
        Col("icohp", "Total", "eV", "{:.2f}", "seq", group="-ICOHP"),
        Col("icohp_pair", "Per pair", "eV", group="-ICOHP"),
        Col("icohp_pair_kcal", "Per pair", "kcal.mol-1", "{:.1f}", group="-ICOHP"),
        Col("icobi", "Total", "bond order", "{:.2f}", "seq", group="ICOBI"),
        Col("icobi_pair", "Per pair", "bond order", group="ICOBI"),
        Col("ratio", "-ICOHP / ICOBI", "eV", "{:.2f}"),
    ]
    if run.compute_coop:
        bcols += [Col("icoop", "Total", "e", group="ICOOP"), Col("icoop_pair", "Per pair", "e", group="ICOOP")]
    bonds_html = _card("Bond families", html_table(bonds, bcols, swatch="color", table_id="t_bonds"),
                       "One row per analysis set of the control file. Integrals up to the Fermi level, read from "
                       "ICOHPLIST and ICOBILIST.")
    pcols = [
        Col("legend", "Set", text=True), Col("atom1", "Atom 1", text=True), Col("atom2", "Atom 2", text=True),
        Col("distance", "Distance", "\u00c5", "{:.3f}"),
        Col("icohp", "-ICOHP", "eV", "{:.2f}", "seq"), Col("icobi", "ICOBI", "bond order", "{:.2f}", "seq"),
    ]
    pairs_html = _card("Bond list", html_table(pairs, pcols, swatch="color", table_id="t_pairs", filterable=True),
                       "Every pair of every set, with the values summed over the spins.")

    # -- pDOS
    dcols = [
        Col("legend", "Set", text=True), Col("comment", "Definition", text=True),
    ]
    if polarized:
        dcols.append(Col("spin", "Spin", text=True))
    dcols += [
        Col("n_atoms", "Atoms", "", "{:.0f}"),
        Col("band_center_abs", "Band center F", "eV", "{:+.2f}", group="Band center"),
        Col("band_center", "Band center F0", "eV vs E_F", "{:+.2f}", group="Band center"),
        Col("band_width", "Band width", "eV^2", "{:.2f}"),
        Col("electrons", "Electrons", "e", "{:.2f}", "seq"),
        Col("per_atom", "Per atom", "e", "{:.2f}"),
    ]
    classes = ["spin" if (polarized and s in ("alpha", "beta")) else "" for s in pdos["spin"]]
    pdos_html = _card("Projected densities of states", html_table(pdos, dcols, swatch="color", row_classes=classes, table_id="t_pdos"),
                      "Band center F is the energy of the center of the band (the bc<n>F.dat files of the Jmol scripts); "
                      "F0 is the same energy counted from the Fermi level (bc<n>F-EF.dat). Both and the width are "
                      "computed in the window around the Fermi level; electrons are integrated up to the Fermi level "
                      "plus the smearing.")

    # -- fragments (shown under the atoms)
    if run.fragment_charges is not None:
        fr = run.fragment_charges
        fcols = [Col("set", "Set", text=True), Col("comment", "Definition", text=True),
                 Col("n_atoms", "Atoms", "", "{:.0f}"), Col("n_electrons", "Electrons", "e", "{:.2f}", group="With smearing"),
                 Col("charge", "Charge", "e", "{:+.2f}", "div", 1.0, group="With smearing"),
                 Col("n_electrons_lobster", "Electrons", "e", "{:.2f}", group="LOBSTER"),
                 Col("charge_lobster", "Charge", "e", "{:+.2f}", "div", 1.0, group="LOBSTER")]
        if polarized:
            fcols.append(Col("magmom", "Magn. moment", "muB", "{:+.2f}", "div", group="Spin"))
        atoms_html += _card("Fragments", html_table(fr.astype({"set": str}), fcols, table_id="t_frag"),
                            "Sums over the atoms of each fragment defined in the control file.")

    # -- figure and Jmol
    if plot_code is None:
        plot_code = build_plot_code(run)
    figure_html = _figure_tab(_figure_svg(run), plot_code)
    if jmol_items is None:
        jmol_items = sl.write_jmol_script_files(run, run.lobster_dir)
    mo_items = list(mo_items or [])
    jmol_html = _jmol_tab(list(jmol_items) + mo_items)
    mo_html = ""
    if getattr(run, "mos", None) is not None or mo_error:
        mo_html = _mo_tab(run, mo_threshold, mo_error, mo_items)
    text_html = _card("Terminal report", _pre(text_report, "p_text", copy=True),
                      "The same text as the --t output, with the timings.")

    tabs = [
        ("summary", "Summary", summary), ("atoms", "Atoms", atoms_html), ("bonds", "Bonds", bonds_html + pairs_html),
        ("pdos", "pDOS", pdos_html), ("figure", "Figure", figure_html),
    ] + ([("mo", "MO", mo_html)] if mo_html else []) + [
        ("jmol", "Jmol", jmol_html), ("text", "Text report", text_html), ("help", "Help", _help_tab()),
    ]
    chips = [("%d atoms" % run.structure.n_atoms, ""), (formula, ""), ("spin polarized" if polarized else "closed shell", "")]
    if run.mid_gap is not None:
        chips.append(("mid-gap integration", "warn"))
    return _page("selectlobster: " + name, str(run.lobster_dir.resolve()), chips, tabs)


def _formula(run: "sl.SelectLobster") -> str:
    counts: dict[str, int] = {}
    for s in run.structure.symbols:
        counts[s] = counts.get(s, 0) + 1
    return "".join(s + (str(n) if n > 1 else "") for s, n in counts.items())


def _mo_tab(run: "sl.SelectLobster", threshold: float = 0.20, error: str = "",
            jmol_items: list[dict] | None = None) -> str:
    """Content of the MO tab: a k-point selector, a threshold slider and one table per k-point.

    Each table gives the energy, the occupation, the dashed line marking the
    Fermi level, the true norm c.S.c, and the AO components as chips. The
    slider hides the components below a threshold (from 0.05 to 0.60). With
    `jmol_items`, each row has a button that shows the orbital in Jmol.

    Parameters
    ----------
    run : SelectLobster
        A run with `mos` computed (``run.mos``); if it is missing, `error`
        is shown instead.
    threshold : float
        Initial value of the slider, the ``--tmo`` option.
    error : str
        Message to show when the orbitals could not be read.
    jmol_items : list of dict, optional
        Scripts of `select_lobster.jmol_mo_script_items`.
    """
    mos = getattr(run, "mos", None)
    if mos is None:
        return "<div class='alert err'>" + html.escape(strip_ansi(error or "Molecular orbitals were not computed.")) + "</div>"
    min_thr = min(0.05, threshold)
    n_kp = mos.kpoints.shape[0]
    cards = []
    for ik in range(n_kp):
        df = build_mo_table(mos, ik, threshold=min_thr)
        rows = []
        for _, r in df.iterrows():
            comps = "".join(
                "<span class='comp %s' data-c='%.3f'>%s %+.2f</span>" % ("neg" if c < 0 else "", abs(c), html.escape(lab), c)
                for lab, c in r["components"])
            norm = "" if pd.isna(r["norm"]) else "%.3f" % r["norm"]
            button = ""
            if jmol_items:
                button = ("<td class='t'><button class='btn mini needwin' disabled title='Show this orbital in Jmol' "
                          "onclick=\"showMo(this,'jmol_mo_k%03d.spt',%d)\">Jmol</button></td>"
                          % (ik + 1, r["mo"] + (mos.n_mo if r["spin"] == "beta" else 0)))
            rows.append(
                "<tr class='%s'><td class='n'>%d</td>%s<td class='n'>%.2f</td><td class='n'>%.2f</td>"
                "<td class='n'>%s</td>%s<td class='t'>%s</td></tr>" % (
                    "fermi" if r["fermi_before"] else "", r["mo"],
                    "<td class='t'>%s</td>" % r["spin"] if mos.n_spin == 2 else "",
                    r["energy"], r["occupation"], norm, button, comps))
        head = ("<tr><th class='n'>MO</th>" + ("<th class='t'>Spin</th>" if mos.n_spin == 2 else "")
                + "<th class='n'>E / eV</th><th class='n'>Occupation</th><th class='n'>c.S.c</th>"
                + ("<th class='t'>Show</th>" if jmol_items else "") + "<th class='t'>Main AO components</th></tr>")
        kx, ky, kz, w = mos.kpoints[ik]
        table = ("<input class='filter' placeholder='Filter, e.g. O3 or 2p_z...' oninput=\"filterRows(this,'t_mo%d')\">" % ik
                 + "<div class='tablewrap'><table id='t_mo%d'><thead>%s</thead><tbody>%s</tbody></table></div>" % (ik, head, "".join(rows)))
        title = "k-point %d at (%.3f, %.3f, %.3f), weight %.2f" % (ik + 1, kx, ky, kz, w)
        cards.append("<div class='mok' id='mok_%d'%s>%s</div>" % (
            ik, "" if ik == 0 else " style='display:none'",
            _card(title, table, "The dashed line is the Fermi level. Energies are the ones of VASP. Source of the eigenvalues: "
                  + mos.eigen_source + ".")))
    selector = ""
    if n_kp > 1:
        selector = ("<label>k-point <select id='mo_k' onchange='moK(this.value)'>"
                    + "".join("<option value='%d'>%d of %d</option>" % (ik, ik + 1, n_kp) for ik in range(n_kp))
                    + "</select></label> ")
    status = (" <span id='mo_status' class='status'>The Jmol button of a row shows that orbital (native window only).</span>"
              if jmol_items else "")
    slider = ("<div class='sliderrow'>%sShow components above <input id='thr' type='range' min='%.2f' max='0.60' step='0.01' value='%.2f' "
              "oninput='setThr(this.value)'> <b id='thrv'></b>%s</div>" % (selector, min_thr, threshold, status))
    warn = ""
    if mos.norm_s is not None:
        bad = np.abs(mos.norm_s - 1.0) > sl._NORM_S_TOLERANCE
        if bad.any():
            warn = _alerts(["The true norm c.S.c differs from 1 for %d of %d orbitals: use --mo-file "
                            "coefficientMatricesLSO1.lobster for Jmol." % (int(bad.sum()), bad.size)], "warn")
    else:
        warn = _alerts(["overlapMatrices.lobster was not found, so the true norm c.S.c was not checked."], "warn")
    summary = ("<p class='note'>%d MOs, %d AOs, %s.</p>" % (
        mos.n_mo, len(mos.basis), "spin polarized" if mos.n_spin == 2 else "closed shell"))
    return warn + summary + slider + "".join(cards)


def render_mo_html(run: "sl.SelectLobster", threshold: float = 0.20, error: str = "",
                   jmol_items: list[dict] | None = None) -> str:
    """The molecular orbitals alone, as a page of their own (for a notebook or a script).

    The report itself has them in its MO tab; see `render_report_html`.
    """
    name = run.lobster_dir.resolve().name
    tabs = [("mo", "Molecular orbitals", _mo_tab(run, threshold, error, jmol_items))]
    if jmol_items:
        tabs.append(("jmol", "Jmol", _jmol_tab(jmol_items)))
    return _page("Molecular orbitals: " + name, str(run.lobster_dir.resolve()), [], tabs)


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------


def display_available() -> bool:
    """True if a graphical session seems to be available.

    On Linux this needs ``DISPLAY`` or ``WAYLAND_DISPLAY`` (no screen over
    SSH or on a cluster node); macOS and Windows always have one.
    """
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


class WindowApi:
    """What the buttons of the report window do: redraw and save the figure, start Jmol, copy text.

    The native window runs in its own Python process, which must not import
    selectlobster (slow, and a crash there would take the window down). The
    source of this class is therefore copied as text into that process (see
    `_child_code`): keep it standard-library only, and every public method
    returns a dict that the page reads.

    Parameters
    ----------
    config : dict
        ``workdir`` (the LOBSTER folder), ``script_name`` (file written by Save)
        and ``jmol_files`` (names of the ``.spt`` scripts that may be started).
    """

    _PREVIEW = (
        "import sys, runpy\n"
        "import matplotlib\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n"
        "from matplotlib.figure import Figure\n"
        "_save = Figure.savefig\n"
        "def _savefig(self, fname, *a, **k):\n"
        "    if str(fname).lower().endswith('.svg'):\n"
        "        return None\n"
        "    return _save(self, fname, *a, **k)\n"
        "Figure.savefig = _savefig\n"
        "runpy.run_path(sys.argv[1], run_name='__main__')\n"
        "plt.gcf().savefig(sys.argv[2], dpi=int(sys.argv[3]))\n"
    )

    def __init__(self, config: dict) -> None:
        self._cfg = dict(config)
        self._dir = Path(self._cfg.get("workdir", "."))

    @staticmethod
    def _tail(text: str, n: int = 25) -> str:
        lines = [t for t in (text or "").strip().splitlines() if t.strip()]
        return "\n".join(lines[-n:]) or "no message"

    def _python_env(self, **extra: str) -> dict:
        env = dict(os.environ)
        env["PYTHONSAFEPATH"] = "1"  # Python 3.11+: do not put the current folder on sys.path
        env.update(extra)
        return env

    # -- figure
    def render_figure(self, code: str, dpi: int = 150) -> dict:
        """Run the plot code (without writing its SVG) and return the figure as a base64 PNG."""
        script = self._dir / ".selectlobster_preview.py"
        png = self._dir / ".selectlobster_preview.png"
        try:
            script.write_text(code, encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-c", self._PREVIEW, str(script), str(png), str(int(dpi))],
                cwd=str(self._dir), env=self._python_env(MPLBACKEND="Agg"),
                capture_output=True, text=True, timeout=300,
            )
            if proc.returncode != 0 or not png.exists():
                return {"ok": False, "error": self._tail(proc.stderr)}
            return {"ok": True, "png": base64.b64encode(png.read_bytes()).decode("ascii")}
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "The plot code took more than 5 minutes."}
        except OSError as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            for f in (script, png):
                try:
                    f.unlink()
                except OSError:
                    pass

    def save_figure(self, code: str) -> dict:
        """Write the plot code (the previous version goes to ``.bak``) and run it to write the SVG."""
        py = self._dir / self._cfg.get("script_name", "plot_pdos_cohp.py")
        try:
            if py.exists() and py.read_text(encoding="utf-8") != code:
                shutil.copy2(py, py.with_name(py.name + ".bak"))
            py.write_text(code, encoding="utf-8")
        except OSError as exc:
            return {"ok": False, "error": str(exc)}
        try:
            proc = subprocess.run([sys.executable, str(py)], cwd=str(self._dir),
                                  env=self._python_env(MPLBACKEND="Agg"),
                                  capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired:
            return {"ok": False, "py": str(py), "error": "The plot code took more than 5 minutes."}
        if proc.returncode != 0:
            return {"ok": False, "py": str(py), "error": self._tail(proc.stderr)}
        svg = py.with_suffix(".svg")
        return {"ok": True, "py": str(py), "svg": str(svg) if svg.exists() else ""}

    # -- Jmol
    def _jmol_command(self) -> tuple:
        """``(command, description)`` of the Jmol found in this environment, or ``(None, reason)``."""
        java = shutil.which("java")

        def from_path(path: str) -> tuple:
            path = os.path.expanduser(path.strip().strip('"'))
            if path.lower().endswith(".jar"):
                if java is None:
                    return None, "Jmol.jar was found (%s) but Java is not: install a Java runtime." % path
                return [java, "-jar", path], path
            return [path], path

        given = os.environ.get("SELECTLOBSTER_JMOL", "").strip()
        if given:
            return shlex.split(given, posix=(os.name != "nt")), "SELECTLOBSTER_JMOL: " + given
        saved = Path.home() / ".selectlobster_jmol"
        try:
            chosen = saved.read_text(encoding="utf-8").strip() if saved.exists() else ""
        except OSError:
            chosen = ""
        if chosen and Path(chosen).exists():
            return from_path(chosen)
        for name in ("jmol", "jmol.sh", "jmol.bat"):
            found = shutil.which(name)
            if found:
                return [found], found
        home = Path.home()
        roots = [os.environ.get("JMOL_HOME", ""), "/usr/share/jmol", "/usr/share/java", "/usr/local/share/jmol",
                 str(home / "jmol*"), str(home / "Jmol*"), str(home / "Downloads" / "jmol*"),
                 str(home / "Applications" / "jmol*"), "/opt/jmol*", "/Applications/Jmol*",
                 "C:/Program Files/Jmol*", "C:/Program Files (x86)/Jmol*", "C:/jmol*"]
        for root in roots:
            for folder in glob.glob(root) if root else []:
                for jar in ("Jmol.jar", "jmol.jar"):
                    if (Path(folder) / jar).exists():
                        return from_path(str(Path(folder) / jar))
        return None, ("Jmol was not found. Install it, or press Locate Jmol and choose jmol.sh, jmol.bat or "
                      "Jmol.jar (SELECTLOBSTER_JMOL can also hold the command).")

    def jmol_status(self) -> dict:
        """Whether Jmol is known in this environment, and where."""
        cmd, info = self._jmol_command()
        if cmd is None:
            return {"found": False, "text": info}
        return {"found": True, "text": "Jmol found: " + info}

    def choose_jmol(self) -> dict:
        """Ask for the Jmol program in a file dialog and remember the choice."""
        try:
            import webview

            dialog = webview.FileDialog.OPEN if hasattr(webview, "FileDialog") else webview.OPEN_DIALOG
            chosen = webview.windows[0].create_file_dialog(dialog)
        except Exception as exc:  # no dialog backend
            return {"found": False, "text": "The file dialog is not available: %s" % exc}
        if chosen:
            try:
                (Path.home() / ".selectlobster_jmol").write_text(str(chosen[0]) + "\n", encoding="utf-8")
            except OSError as exc:
                return {"found": False, "text": "The choice could not be saved: %s" % exc}
        return self.jmol_status()

    def load_in_jmol(self, name: str) -> dict:
        """Start Jmol on one of the ``.spt`` scripts of the LOBSTER folder."""
        if name not in self._cfg.get("jmol_files", []):
            return {"ok": False, "error": "Unknown script: %s" % name}
        return self._start_jmol(name)

    def show_mo(self, name: str, index: int) -> dict:
        """Start Jmol on the Molden file of one of the ``jmol_mo_k*.spt`` scripts, showing orbital `index`."""
        if name not in self._cfg.get("jmol_files", []) or not str(name).startswith("jmol_mo_k"):
            return {"ok": False, "error": "Unknown script: %s" % name}
        try:
            index = int(index)
            text = (self._dir / name).read_text(encoding="utf-8")
            first = re.search(r'load\s*"([^"]+)"', text)
            if first is None or index < 1:
                return {"ok": False, "error": "No orbital to show."}
            tmp_name = "jmol_mo_selected.spt"
            (self._dir / tmp_name).write_text(
                'load "%s" filter "nosort";\nmo %d;\nmo fill nomesh translucent 0.4;\n' % (first.group(1), index), encoding="utf-8")
        except (OSError, ValueError) as exc:
            return {"ok": False, "error": "Could not prepare the script: %s" % exc}
        return self._start_jmol(tmp_name)

    def _start_jmol(self, name: str) -> dict:
        """Run Jmol on the script `name` of the LOBSTER folder (the part shared by the buttons)."""
        cmd, info = self._jmol_command()
        if cmd is None:
            return {"ok": False, "error": info}
        try:
            text = (self._dir / name).read_text(encoding="utf-8")
            first = re.search(r'load\s*\(?\s*"([^"]+)"', text)  # the structure, relative to the LOBSTER folder
            structure = first.group(1) if first else None
            if structure is not None and not (self._dir / structure).is_file():
                return {"ok": False, "error": "The structure file %s does not exist in %s. Jmol was not started."
                        % (structure, self._dir)}
            log_path = Path(tempfile.mkdtemp(prefix="selectlobster_jmol_")) / "jmol.log"
            # Jmol is started in the LOBSTER folder, and the script keeps its relative file names.
            # The structure is also given on the command line, so that it is shown even if the script fails.
            # The script goes through -j (a command), not -s: a launcher that already has its own -s
            # (a startup script of the user) would otherwise ignore ours.
            args = cmd + (["./" + structure] if structure is not None else []) + ["-j", "script ./" + name]
            with open(log_path, "w") as log:
                proc = subprocess.Popen(args, cwd=str(self._dir), stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=log, start_new_session=(os.name != "nt"))
            try:
                code = proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                said = self._tail(log_path.read_text(errors="replace"), 6) if log_path.exists() else ""
                msg = "Jmol started with %s (structure: %s)." % (name, structure or "none")
                if said != "no message":
                    msg += "\nJmol says:\n" + said
                return {"ok": True, "message": msg}
            if code != 0:
                return {"ok": False, "error": "Jmol stopped (exit code %d):\n%s" % (code, self._tail(log_path.read_text(errors="replace")))}
            return {"ok": True, "message": "Jmol started with %s." % name}
        except OSError as exc:
            return {"ok": False, "error": "Jmol could not be started: %s" % exc}

    def open_url(self, url: str) -> dict:
        """Open a web page in the web browser (the window itself must not leave the report)."""
        import webbrowser

        if not str(url).startswith(("http://", "https://")):
            return {"ok": False}
        return {"ok": bool(webbrowser.open(str(url)))}

    # -- clipboard
    def copy_text(self, text: str) -> dict:
        """Copy text with a clipboard tool of the system, for windows that refuse the page to do it."""
        tools = [["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"],
                 ["pbcopy"], ["clip"]]
        for tool in tools:
            if shutil.which(tool[0]):
                try:
                    subprocess.run(tool, input=text.encode("utf-8"), check=True, timeout=5)
                    return {"ok": True}
                except (OSError, subprocess.SubprocessError):
                    continue
        return {"ok": False}


def _child_code() -> str:
    """Python source run by the window process: the API class, then the windows."""
    import inspect

    head = ("from __future__ import annotations\n"
            "import base64, glob, json, os, re, shlex, shutil, subprocess, sys, tempfile\n"
            "from pathlib import Path\n"
            "import webview\n\n")
    main = (
        "\n\ncfg = json.load(open(sys.argv[1], encoding='utf-8'))\n"
        "for i, w in enumerate(cfg['windows']):\n"
        "    webview.create_window(w['title'], html=Path(w['path']).read_text(encoding='utf-8'),\n"
        "                          js_api=WindowApi(cfg), width=1280, height=840, min_size=(720, 480))\n"
        "icon = cfg.get('icon')\n"
        "try:  # application name for the task bar; static calls, no QApplication is created here\n"
        "    from qtpy import QtWebEngineWidgets  # must be imported before any QApplication exists\n"
        "    from qtpy import QtCore, QtGui\n"
        "    QtCore.QCoreApplication.setApplicationName('selectlobster')\n"
        "    QtGui.QGuiApplication.setDesktopFileName('selectlobster')\n"
        "except Exception:\n"
        "    pass\n"
        "try:\n"
        "    webview.start(icon=icon)\n"
        "except TypeError:  # a pywebview without the icon option\n"
        "    webview.start()\n"
    )
    try:
        return head + inspect.getsource(WindowApi) + main
    except (OSError, TypeError):  # source not available: plain windows, no buttons
        return head + main.replace("js_api=WindowApi(cfg)", "js_api=None")


_CHILD_CODE = _child_code()


def show_windows(pages: list[tuple[str, str, Path]], use_window: bool = True, config: dict | None = None) -> str:
    """Show HTML pages in native windows, or in the web browser as a fallback.

    The windows are opened by a child Python process. A Qt or GTK failure that
    kills the process (a segmentation fault, for instance) then only sends the
    pages to the web browser instead of ending selectlobster. The first window
    gets the buttons of `WindowApi` (figure, Jmol, clipboard).

    Parameters
    ----------
    pages : list of (title, html, path)
        Each page is written to `path` first, then shown. The first window is the
        main one.
    use_window : bool, default True
        False skips the native window and opens the web browser directly.
    config : dict, optional
        Settings of `WindowApi` (``workdir``, ``script_name``, ``jmol_files``).
        ``workdir`` defaults to the folder of the first page.

    Returns
    -------
    str
        ``"window"`` if pywebview showed them, ``"browser"`` otherwise. The call
        returns when the last window is closed (window mode) or at once (browser).
    """
    for _, content, path in pages:
        Path(path).write_text(content, encoding="utf-8")
    if use_window:
        cfg = dict(config or {})
        cfg["windows"] = [{"title": t, "path": str(Path(p).resolve())} for t, _, p in pages]
        cfg.setdefault("workdir", str(Path(pages[0][2]).resolve().parent))
        icon_path = Path(tempfile.gettempdir()) / "selectlobster_icon.png"
        try:
            icon_path.write_bytes(base64.b64decode(_ICON_PNG_B64))
            cfg["icon"] = str(icon_path)
        except OSError:
            pass
        fd, cfg_path = tempfile.mkstemp(prefix="selectlobster_", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(cfg, handle)
        cmd = [sys.executable, "-c", _CHILD_CODE, cfg_path]
        env = dict(os.environ)
        if (sys.platform.startswith("linux") and env.get("XDG_SESSION_TYPE") == "wayland"
                and env.get("WAYLAND_DISPLAY") and "QT_QPA_PLATFORM" not in env):
            # Qt may crash in its X11 (xcb) connection under Wayland: try Wayland
            # first and fall back to X11 if the Wayland plugin is missing.
            env["QT_QPA_PLATFORM"] = "wayland;xcb"
        try:
            proc = subprocess.run(cmd, stderr=subprocess.PIPE, text=True, env=env)
        finally:
            try:
                os.unlink(cfg_path)
            except OSError:
                pass
        if proc.returncode == 0:
            return "window"
        tail = [t for t in proc.stderr.strip().splitlines() if t.strip()][-1:] or [""]
        print("selectlobster: native window not available (exit code %d: %s), opening the web browser."
              % (proc.returncode, tail[0]))
        if "No module named 'webview'" in proc.stderr:
            print("  pywebview is not installed in this Python (%s). Install it with: pip install pywebview"
                  % sys.executable)
        elif proc.returncode < 0:
            print("  Qt crashed. Try QT_QPA_PLATFORM=wayland (or xcb) before the command, "
                  "or use --browser to skip the window.")
        else:
            print("  Details of the failure:")
            for line in [t for t in proc.stderr.strip().splitlines() if t.strip()][-6:]:
                print("    " + line[:200])
            if "You must have either" in proc.stderr:
                print("  Check the installation of Qt: python -c 'import webview.platforms.qt'")
    for _, _, path in pages:
        webbrowser.open(Path(path).resolve().as_uri())
    return "browser"
