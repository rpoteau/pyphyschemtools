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
            "d_center": d.get("d_center / eV", np.nan),
            "d_center_cond": d.get("d_center_cond / eV", np.nan),
            "d_center_full": d.get("d_center_full / eV", np.nan),
            "d_electrons": d.get("d_electrons", np.nan),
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
    spins = ("sum", "alpha", "beta") if polarized else ("alpha",)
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
                "band_center_c": m["band_center_conduction"] - e_fermi,
                "band_width_c": m["bandwidth_conduction"],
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
    scale : {None, "div", "seq", "bo", "bar"}
        Cell background: none, diverging around 0 (negative red, positive
        blue), sequential, or a horizontal bar.
    vmax : float, optional
        Value giving the strongest color or the full bar; default the maximum
        of the column.
    group : str, optional
        Title spanning the adjacent columns that share it.
    text : bool
        Left-aligned text column.
    ref : str, optional
        Column that holds the reference value of a difference column. A difference
        larger than 1 % of it (and than `tol`) is shown in bold, bright blue if
        positive and bright red if negative.
    tol : float
        Smallest difference that can be flagged, in the unit of the column.
    """

    key: str
    label: str
    unit: str = ""
    fmt: str = "{:.2f}"
    scale: str | None = None
    vmax: float | None = None
    group: str = ""
    text: bool = False
    ref: str = ""
    tol: float = 0.0


def _rgba_div(v: float, vmax: float) -> str:
    t = max(-1.0, min(1.0, v / vmax)) if vmax else 0.0
    # red = negative values (electron-rich), blue = positive ones, as in the Jmol scripts
    r, g, b = (214, 69, 65) if t < 0 else (52, 120, 205)
    return "rgba(%d,%d,%d,%.2f)" % (r, g, b, 0.55 * abs(t))


_BUGN = ((240, 249, 251), (229, 245, 249), (204, 236, 230), (153, 216, 201), (102, 194, 164),
         (65, 174, 118), (35, 139, 69), (0, 109, 44), (0, 68, 27))  # ColorBrewer BuGn, pale -> dark


def _bugn_style(v: float, vmax: float) -> str:
    """CSS of a bond-order cell: very pale green for a weak bond, dark green for a strong one."""
    t = max(0.0, min(1.0, v / vmax)) if vmax else 0.0
    x = t * (len(_BUGN) - 1)
    i = min(int(x), len(_BUGN) - 2)
    f = x - i
    rgb = [round(a + (b - a) * f) for a, b in zip(_BUGN[i], _BUGN[i + 1])]
    fg = "#14202b" if t < 0.55 else "#ffffff"
    return "background:rgb(%d,%d,%d);color:%s" % (rgb[0], rgb[1], rgb[2], fg)


def _rgba_seq(v: float, vmax: float) -> str:
    t = max(0.0, min(1.0, v / vmax)) if vmax else 0.0
    return "rgba(32,150,140,%.2f)" % (0.5 * t)


def _is_anomaly(value: float, ref: Any, tol: float) -> bool:
    """True if `value` is more than 1 % of `ref` and at least `tol` in absolute value."""
    if ref is None or pd.isna(ref) or not np.isfinite(value):
        return False
    return abs(value) >= tol and abs(value) > 0.01 * abs(float(ref))


def _cell(value: Any, col: Col, vmax: float, ref: Any = None) -> str:
    if col.text:
        return "<td class='t'>" + html.escape("" if value is None else str(value)) + "</td>"
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return "<td class='n na'>-</td>"
    text = col.fmt.format(value)
    if text[:1] in "+-" and not text.strip("+-0. "):
        text = text[1:]  # a number that rounds to zero has no sign
    style = ""
    if col.scale == "div":
        style = " style='background:" + _rgba_div(float(value), vmax) + "'"
    elif col.scale == "bo":
        style = " style='" + _bugn_style(float(value), vmax) + "'"
    elif col.scale == "seq":
        style = " style='background:" + _rgba_seq(float(value), vmax) + "'"
    elif col.scale == "bar":
        width = 100.0 * max(0.0, min(1.0, float(value) / vmax)) if vmax else 0.0
        return ("<td class='n bar'><span class='barfill' style='width:%.0f%%'></span>"
                "<span class='barval'>%s</span></td>" % (width, html.escape(text)))
    if col.ref and _is_anomaly(float(value), ref, col.tol):
        return ("<td class='n anom %s'" % ("pos" if value > 0 else "neg") + style + ">" + html.escape(text) + "</td>")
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
            cell = _cell(r[c.key], c, vmax.get(c.key, 1.0), r[c.ref] if c.ref else None)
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

_JS_THEME = """
function applyTheme(dark){document.documentElement.classList.toggle('dark',dark);
var b=document.getElementById('themebtn');if(b)b.textContent=dark?'Light mode':'Dark mode';}
function toggleTheme(){var d=!document.documentElement.classList.contains('dark');applyTheme(d);
try{localStorage.setItem('selectlobsterTheme',d?'dark':'light');}catch(e){}}
(function(){var d=false;try{d=localStorage.getItem('selectlobsterTheme')==='dark';}catch(e){}
applyTheme(d);document.addEventListener('DOMContentLoaded',function(){applyTheme(d);});})();
"""

_CSS = """
:root{color-scheme:light;--bg:#f5f6f8;--card:#fff;--fg:#1d2330;--mut:#6b7385;--line:#e3e6ec;
--acc:#2563c9;--acc2:#e8f0fd;--warn:#b45309;--warnbg:#fff6e5;--err:#b42318;--errbg:#fdecea;--ok:#177245;
--shadow:0 1px 2px rgba(20,30,50,.06),0 4px 14px rgba(20,30,50,.05)}
html.dark{color-scheme:dark;--bg:#14171c;--card:#1d222a;--fg:#e6e9ef;--mut:#98a1b3;--line:#2c333f;
--acc:#6ea0ff;--acc2:#222c40;--warn:#f0b35a;--warnbg:#33290f;--err:#ff8a80;--errbg:#3a1c1a;--ok:#5fcf8f;--shadow:none}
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
nav button[data-tab=reaction]{color:#0b7a43;font-weight:700;margin-right:12px}
nav button[data-tab=reaction].on{color:#0b7a43;border-bottom-color:#0b7a43}
html.dark nav button[data-tab=reaction],html.dark nav button[data-tab=reaction].on{color:#4cd08a}
html.dark nav button[data-tab=reaction].on{border-bottom-color:#4cd08a}
nav button[data-tab=diff]{color:#d9480f;font-weight:700;margin-left:12px}
nav button[data-tab=diff].on{color:#d9480f;border-bottom-color:#d9480f}
html.dark nav button[data-tab=diff],html.dark nav button[data-tab=diff].on{color:#ff9a5c}
html.dark nav button[data-tab=diff].on{border-bottom-color:#ff9a5c}
main{padding:22px 28px 40px;max-width:none;margin:0}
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
td.anom{font-weight:700}td.anom.pos{color:#0a4fff}td.anom.neg{color:#e5001f}
html.dark td.anom.pos{color:#6aa5ff}html.dark td.anom.neg{color:#ff6577}
.tablewrap{overflow:auto;max-height:72vh;border:1px solid var(--line);border-radius:10px}
.mok .tablewrap{max-height:calc(100vh - 440px);min-height:260px}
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
#t_pdos tr.spin{display:none}
#t_gauss tr.opt td{font-weight:700}
#t_pdos.show_alpha tr.spin_alpha,#t_pdos.show_beta tr.spin_beta{display:table-row}
.chk{margin-right:18px;font-size:13px;cursor:pointer}.chk input{margin-right:5px}
tfoot td{font-weight:650;border-top:2px solid var(--line);position:sticky;bottom:0;background:var(--card)}
.sw{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:8px;vertical-align:-1px}
td.bar{position:relative;min-width:90px}.barfill{position:absolute;left:0;top:3px;bottom:3px;background:rgba(32,150,140,.35);border-radius:0 4px 4px 0}
.barval{position:relative}
input.filter{margin:0 0 10px;padding:6px 10px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--fg);width:260px;font:inherit}
pre{margin:0;padding:12px 14px;background:var(--bg);border:1px solid var(--line);border-radius:10px;overflow:auto;
font:12px/1.4 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;max-height:70vh}
.doclink{position:absolute;right:28px;top:20px;font-size:12.5px;text-decoration:none;color:var(--acc);border:1px solid var(--line);border-radius:8px;padding:4px 12px;background:var(--card)}
.doclink:hover{border-color:var(--acc)}
.themebtn{position:absolute;right:178px;top:20px;font:inherit;font-size:12.5px;cursor:pointer;color:var(--acc);border:1px solid var(--line);border-radius:8px;padding:4px 12px;background:var(--card)}
.themebtn:hover{border-color:var(--acc)}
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
.doc img.docimg{display:block;max-width:100%;height:auto;margin:14px auto;border:1px solid #ddd;border-radius:8px}.doc img.docimg[alt$='logo']{max-width:190px;border:0;margin:6px auto 14px}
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

.fig{position:relative}
.fig img,.fig svg{display:block;width:100%;height:auto;background:#fff;border-radius:10px;border:1px solid var(--line)}
.legtarget{position:absolute;cursor:pointer;border-radius:5px}.legtarget:hover{background:rgba(70,120,255,.16)}
.comp{display:inline-block;margin:1px 5px 1px 0;padding:0 7px;border-radius:6px;background:var(--acc2);font-size:12px}
.comp.neg{background:rgba(214,69,65,.15)}
tr.fermi td{border-bottom:2px dashed var(--acc)}
.sliderrow{display:flex;align-items:center;gap:12px;margin-bottom:12px;color:var(--mut)}
"""

_JS = """
function showTab(id){document.querySelectorAll('section.tab').forEach(s=>s.classList.toggle('on',s.id==='tab_'+id));
document.querySelectorAll('nav button').forEach(b=>b.classList.toggle('on',b.dataset.tab===id));window.scrollTo(0,0);try{if(id==='figure'&&window.legendOverlay)legendOverlay();if(id==='mo')moBottom()}catch(e){}lazyLoad(id)}
async function lazyLoad(id){const s=document.getElementById('tab_'+id);if(!s||!s.dataset.lazy)return;const a=A();if(!a)return;
s.dataset.lazy='';try{s.innerHTML=await a.get_tab(id);s.querySelectorAll('.needwin').forEach(b=>b.disabled=false);s.querySelectorAll('.winnote').forEach(n=>n.style.display='none');if(id==='mo')moBottom();if(id==='figure'&&s.querySelector('#figbox img'))figUpdate();if(id==='jmol')refreshJmol();if(id==='help')helpInit()}catch(e){s.textContent=String(e)}}
function pdosSpin(spin,on){const t=document.getElementById('t_pdos');if(t)t.classList.toggle('show_'+spin,on)}
function filterRows(inp,id){const q=inp.value.toLowerCase();
document.querySelectorAll('#'+id+' tbody tr').forEach(r=>{r.style.display=r.textContent.toLowerCase().includes(q)?'':'none'})}
function moBottom(){document.querySelectorAll('.mok .tablewrap').forEach(t=>{t.scrollTop=t.scrollHeight});window.scrollTo(0,document.body.scrollHeight)}
function moK(i){document.querySelectorAll('.mok').forEach(e=>{e.style.display=e.id==='mok_'+i?'':'none'});moBottom()}
function setThr(v){document.getElementById('thrv').textContent=Number(v).toFixed(2);
document.querySelectorAll('.comp').forEach(c=>{c.style.display=Number(c.dataset.c)>=Number(v)?'':'none'})}
document.addEventListener('DOMContentLoaded',()=>{const b=document.querySelector('nav button');const h=location.hash.slice(1);
if(b)showTab(document.getElementById('tab_'+h)?h:b.dataset.tab);
const s=document.getElementById('thr');if(s)setThr(s.value);
legendInit();const ta=document.getElementById('plotcode');if(ta){readLimits();renderColors();ta.addEventListener('input',readLimits);ta.addEventListener('change',renderColors)}
helpInit()});
"""

# Clipboard, figure and Jmol buttons. The window buttons need the Python side
# of the native window (window.pywebview.api) and stay disabled in a browser.
_JS_WINDOW = r"""
const A=()=>window.pywebview&&window.pywebview.api;
document.addEventListener('keydown',e=>{if(!(e.ctrlKey||e.metaKey)||e.altKey)return;const k=e.key.toLowerCase();
if(k!=='q'&&k!=='w')return;const a=A();if(!a)return;e.preventDefault();
if(k==='q'&&a.quit_all)a.quit_all();else if(a.close_window)a.close_window()});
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
const HIDDEN=new Set();
function legendKey(id){const m=/^(?:k|leg)_(.+)__\d+$/.exec(id);return m?m[1]:null}
function legendApply(){const box=document.getElementById('figbox');if(!box)return;
box.querySelectorAll("[id^='k_'],[id^='leg_']").forEach(e=>{const k=legendKey(e.id);if(!k)return;
const off=HIDDEN.has(k);if(e.id.startsWith('leg_'))e.style.opacity=off?'0.3':'';else e.style.display=off?'none':''})}
function legendAll(show){const box=document.getElementById('figbox');if(!box)return;
box.querySelectorAll("svg [id^='leg_']").forEach(e=>{const k=legendKey(e.id);if(!k)return;if(show)HIDDEN.delete(k);else HIDDEN.add(k)});legendApply()}
function legendToggle(k){if(HIDDEN.has(k))HIDDEN.delete(k);else HIDDEN.add(k);legendApply()}
function legendOverlay(){const box=document.getElementById('figbox');if(!box)return;
box.querySelectorAll('.legtarget').forEach(e=>e.remove());if(!box.offsetParent)return;
const br=box.getBoundingClientRect();const groups={};
box.querySelectorAll("svg [id^='leg_']").forEach(e=>{const k=legendKey(e.id);if(k)(groups[k]=groups[k]||[]).push(e)});
Object.keys(groups).forEach(k=>{let l=1e9,t=1e9,r=-1e9,b=-1e9;
groups[k].forEach(e=>{const q=e.getBoundingClientRect();l=Math.min(l,q.left);t=Math.min(t,q.top);r=Math.max(r,q.right);b=Math.max(b,q.bottom)});
if(r<l)return;const px=8,py=Math.max(3,(b-t)*0.45);
const d=document.createElement('div');d.className='legtarget';d.title='Click to hide or show';
d.style.cssText='left:'+(l-br.left-px)+'px;top:'+(t-br.top-py)+'px;width:'+(r-l+2*px)+'px;height:'+(b-t+2*py)+'px';
d.addEventListener('click',()=>legendToggle(k));box.appendChild(d)})}
window.addEventListener('resize',()=>{clearTimeout(window._lgt);window._lgt=setTimeout(legendOverlay,150)});
function legendInit(){const box=document.getElementById('figbox');if(!box)return;
legendApply();legendOverlay()}
async function figUpdate(){const a=A();if(!a)return;
if(!writeLimits()){setStatus('fig_status','The energy limits must be numbers.','err');return}
setStatus('fig_status','Drawing...','busy');
try{const r=await a.render_figure(document.getElementById('plotcode').value);
if(r.ok){document.getElementById('figbox').innerHTML=r.svg;legendInit();setStatus('fig_status','Figure updated.','ok')}
else{setStatus('fig_status',r.error,'err')}}catch(e){setStatus('fig_status',String(e),'err')}}
async function figSave(){const a=A();if(!a)return;
if(!writeLimits()){setStatus('fig_status','The energy limits must be numbers.','err');return}
setStatus('fig_status','Saving...','busy');
try{const r=await a.save_figure(document.getElementById('plotcode').value,Array.from(HIDDEN));
if(r.ok){setStatus('fig_status','Saved '+r.py+(r.svg?' and '+r.svg:'')+'.','ok')}
else{setStatus('fig_status',(r.py?'Saved '+r.py+' but the script failed:\n':'')+r.error,'err')}}catch(e){setStatus('fig_status',String(e),'err')}}
function figReset(){const ta=document.getElementById('plotcode');ta.value=ta.defaultValue;readLimits();renderColors();figUpdate()}
async function refreshJmol(){const a=A();if(!a)return;
try{const r=await a.jmol_status();const e=document.getElementById('jmol_status');
if(e){e.textContent=r.text;e.className='alert '+(r.found?'info':'warn')}}catch(e){}}
async function locateJmol(){const a=A();if(!a)return;
try{const r=await a.choose_jmol();const e=document.getElementById('jmol_status');
if(e&&r&&r.text){e.textContent=r.text;e.className='alert '+(r.found?'info':'warn')}}catch(e){}}
function rxSys(i){document.querySelectorAll('.rxsys').forEach((e,k)=>{e.style.display=k===i?'':'none'});
document.querySelectorAll('#rxnav button').forEach((b,k)=>b.classList.toggle('main',k===i))}
function diffSys(i){document.querySelectorAll('.diffsys').forEach((e,k)=>{e.style.display=k===i?'':'none'});
document.querySelectorAll('#diffnav button').forEach((b,k)=>b.classList.toggle('main',k===i))}
async function loadJmol(btn){const a=A();if(!a)return;const id='st_'+btn.dataset.key;
setStatus(id,'Starting Jmol...','busy');
try{const r=btn.dataset.diff?await a.load_diff_in_jmol(btn.dataset.spt):await a.load_in_jmol(btn.dataset.spt);setStatus(id,r.ok?r.message:r.error,r.ok?'ok':'err')}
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
document.querySelectorAll('.winnote').forEach(n=>n.style.display='none');
for(const f of [()=>{const on=document.querySelector('section.tab.on');if(on&&on.dataset.lazy)lazyLoad(on.id.slice(4))},
()=>{if(document.querySelector('#figbox img'))figUpdate()},()=>setStatus('fig_status',''),()=>refreshJmol()]){try{f()}catch(e){}}});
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
        + "'><style>" + _CSS + "</style><script>" + _JS_THEME + "</script></head><body><header><button class='themebtn' id='themebtn' onclick='toggleTheme()'>Dark mode</button><a class='doclink' href='" + DOC_URL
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
    """One box for all the messages of a kind: the text alone for one message, a bulleted list for several."""
    items = [html.escape(strip_ansi(t)) for t in lines if t.strip()]
    if not items:
        return ""
    if len(items) == 1:
        return "<div class='alert " + kind + "'>" + items[0] + "</div>"
    return ("<div class='alert " + kind + "'><ul style='margin:0;padding-left:18px'>"
            + "".join("<li>" + t + "</li>" for t in items) + "</ul></div>")


def _pre(text: str, pid: str, copy: bool = False) -> str:
    button = ("<div class='row'><button class='btn' onclick=\"copyPre('" + pid + "',this)\">Copy</button></div>"
              if copy else "")
    return button + "<pre id='" + pid + "'>" + html.escape(strip_ansi(text)) + "</pre>"


def _figure_svg(run: "sl.SelectLobster", png: bool = False) -> str:
    """The combined pDOS/COHP/COBI figure as an inline SVG, or '' without matplotlib.

    With ``png=True`` the figure is a light inline PNG instead (the page of the window stays small:
    Qt WebEngine shows a blank window for a big page). The window then replaces it by the SVG.

    The artists carry ids so that a click on a legend entry hides its curve, its
    fill and its horizontal lines (see the JavaScript ``legendInit``). The
    coordinates are rounded to keep the page light.
    """
    try:
        import matplotlib

        backend = matplotlib.get_backend()
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        pdos_keys = [k for k in run.pdos_profiles if k != "total"]
        cohp_keys = list(run.cohp_coop_profiles) or None
        fig, _ = sl.plot_pdos_cohp_figure(run, pdos_keys=pdos_keys, cohp_keys=cohp_keys)
        try:
            namespace: dict = {}
            exec(WindowApi._TAG_SRC, namespace)
            namespace["selectlobster_tag_figure"](fig)
        except Exception:
            pass
        if png:
            import base64

            pbuf = io.BytesIO()
            fig.savefig(pbuf, format="png", dpi=170)
            plt.close(fig)
            result = ("<img alt='pDOS, COHP and COBI' src='data:image/png;base64,"
                      + base64.b64encode(pbuf.getvalue()).decode() + "'>")
        else:
            buf = io.StringIO()
            fig.savefig(buf, format="svg")
            plt.close(fig)
            result = WindowApi._clean_svg(buf.getvalue())
        try:
            matplotlib.use(backend, force=True)
        except Exception:
            pass
        return result
    except Exception:
        return ""


# Window icon (256 x 256 PNG, drawn from selectlobster_icon.svg): a COHP profile, antibonding above
# and bonding below the dashed Fermi level.
_ICON_PNG_B64 = (
    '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'
    'egv/4MxIAAAAAElFTkSuQmCC'
)

DOC_URL = "https://pyphyschemtools.readthedocs.io/en/latest/theoryDocs/SelectLobster.html"
_DOC_NAMES = ("SelectLobster.md", "SelectLOBSTER.md")


def find_doc_file() -> Path | None:
    """The documentation file shipped with the module, or None.

    Looked for next to the module, in ``resources/doc`` of the package (the copy installed
    with the package, with the images of the documentation), then in ``theoryDocs``,
    ``docs/theoryDocs`` and ``docs/source/theoryDocs`` of the module folder and of its two
    parents (a source checkout).
    """
    here = Path(__file__).resolve().parent
    for folder in (here, here / "resources" / "doc",
                   *(root / sub for root in (here, here.parent, here.parent.parent)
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


_DOC_BASE: Path | None = None   # folder of the documentation file, where its images are looked for
_IMAGE_TYPES = {".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".gif": "image/gif"}


def _image_tag(alt: str, src: str, width: str = "") -> str:
    """``<img>`` of a Markdown image: a file next to the documentation is embedded in the page.

    `width` is an optional CSS width such as ``70%`` (the ``:width:`` option of the MyST ``image`` directive).
    """
    uri = src
    if _DOC_BASE is not None and "://" not in src and not src.startswith("data:"):
        path = _DOC_BASE / src
        kind = _IMAGE_TYPES.get(path.suffix.lower())
        try:
            if kind is not None and path.is_file():
                uri = f"data:{kind};base64," + base64.b64encode(path.read_bytes()).decode("ascii")
        except OSError:
            pass
    style = " style='width:%s'" % html.escape(width, quote=True) if re.fullmatch(r"\d+(\.\d+)?(%|px)", width or "") else ""
    return "<img class='docimg' alt='%s' src='%s'%s>" % (html.escape(alt, quote=True), uri, style)


def _inline_md(text: str) -> str:
    """Inline Markdown (images, code, math, links, bold, italic) to HTML."""
    kept: list[str] = []

    def keep(match: "re.Match[str]") -> str:
        kept.append(match.group(0))
        return "\x00%d\x00" % (len(kept) - 1)

    text = re.sub(r"!\[[^\]]*\]\([^)\s]+\)", keep, text)
    text = re.sub(r"`[^`]+`", keep, text)
    text = re.sub(r"\$\$.+?\$\$|\$[^$\n]+\$", keep, text)
    text = html.escape(text, quote=False)
    text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)",
                  lambda m: "<a href='%s'>%s</a>" % (html.escape(m.group(2), quote=True), m.group(1)), text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<![\*\w])\*(?!\s)(.+?)(?<!\s)\*(?![\*\w])", r"<em>\1</em>", text)

    def restore(match: "re.Match[str]") -> str:
        raw = kept[int(match.group(1))]
        if raw.startswith("!["):
            alt, _, src = raw[2:-1].partition("](")
            return _image_tag(alt, src)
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


def markdown_to_html(md: str, base: Path | None = None) -> tuple[str, list[dict]]:
    """Convert the documentation (headings, paragraphs, lists, tables, code) to HTML.

    A small converter for the subset of Markdown used by the documentation of
    selectlobster; formulas are kept as LaTeX text, in a ``math`` span.

    The images (``![text](file)``) are looked for in the folder `base` and embedded in the page.

    Returns
    -------
    html : str
        The document.
    sections : list of dict
        One entry per heading: ``id`` (anchor of the heading), ``title``,
        ``level`` and ``text`` (plain text of the section, for the search).
    """
    global _DOC_BASE
    _DOC_BASE = base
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
        directive = re.match(r"^```\{image\}\s+(\S+)\s*$", stripped)
        if directive:
            flush()
            i += 1
            options: dict[str, str] = {}
            while i < len(lines) and not lines[i].strip().startswith("```"):
                m = re.match(r"^:(\w+):\s*(.*)$", lines[i].strip())
                if m:
                    options[m.group(1)] = m.group(2)
                i += 1
            add(_image_tag(options.get("alt", ""), directive.group(1), options.get("width", "")), options.get("alt", ""))
        elif stripped.startswith("```"):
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
    body, sections = markdown_to_html(path.read_text(encoding="utf-8"), base=path.parent)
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

    The script reads ``pdos.csv`` and ``cohp_coop.csv`` (written next to it) and draws the figure with matplotlib. The window shows it, lets the
    user edit it and runs it again.
    """
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / PLOT_SCRIPT_NAME
        sl.write_pdos_cohp_plot_script(run, path, Path(tmp))  # the csv files only serve to build the code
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
        "<button class='btn' onclick='legendAll(true)'>Select all</button>"
        "<button class='btn' onclick='legendAll(false)'>Unselect all</button>"
        "<span class='status winnote'>The buttons need the native window (pywebview).</span>"
        "<span id='fig_status' class='status'></span></div>"
    )
    image = ("<div class='fig' id='figbox'>" + (image_html or "<p class='note'>matplotlib is needed for the figure.</p>")
             + "</div><p class='note'>Click an entry of the legend to hide or show its curve in the three panels.</p>")
    editor = (
        "<div id='codebox' hidden><div class='row'><button class='btn' onclick='copyCode(this)'>Copy code</button>"
        "<span class='status'>Edit the code by hand, then press Update figure. E_MIN and E_MAX follow the two fields above.</span></div>"
        "<textarea id='plotcode' class='code' spellcheck='false'>" + html.escape(code) + "</textarea></div>"
    )
    return ("<div class='card'><h2>Figure</h2><p class='note'>COHP, COBI and pDOS on the same energy axis. "
            "Update redraws the figure from the code with the energy limits above; Save writes "
            + html.escape(PLOT_SCRIPT_NAME) + " and the SVG in the LOBSTER folder.</p>" + bar + image
            + "<div id='colors' class='colors'></div>" + editor + "</div>")


_JMOL_BASIC_COMMANDS = (
    "label off                       remove the labels\n"
    "label %3.2P                     show the value of each atom again (two decimals)\n"
    "mo cutoff 0.02                  isosurface value of an orbital (smaller = bigger lobes)\n"
    "mo 25                           show orbital number 25 (mo HOMO, mo LUMO)\n"
    "mo fill nomesh translucent 0.4  filled lobes, no mesh, 40 % translucent\n"
    "mo delete                       hide the orbital\n"
    "background white                white background (background black to come back)\n"
    "spin on                         rotate the molecule (spin off to stop)\n"
    "select atomno=1,atomno=2; set bondmode AND; color bonds red     color one bond\n"
)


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
        "<p class='note'>" + html.escape(help_text) + "</p>"
        "<h3 style='margin:14px 0 6px;font-size:14px'>Basic commands (type them in the Jmol console)</h3>"
        "<pre>" + html.escape(_JMOL_BASIC_COMMANDS) + "</pre></div>"
    )
    cards = ""
    for it in items:
        pid = "p_jmol_" + it["key"]
        cards += (
            "<div class='card'><h2>" + html.escape(it["title"]) + "</h2>"
            "<div class='row'><button class='btn' onclick=\"copyPre('" + pid + "',this)\">Copy script</button>"
            "<button class='btn main needwin' disabled data-key='" + html.escape(it["key"]) + "' data-spt='" + html.escape(it["file"])
            + "'" + (" data-diff='1'" if it.get("diff") else "") + " onclick='loadJmol(this)'>Load in Jmol</button>"
            "<span id='st_" + html.escape(it["key"]) + "' class='status'></span></div>"
            "<pre id='" + pid + "'>" + html.escape(it["text"]) + "</pre>"
            "<p class='note'>Saved as " + html.escape(it["file"]) + (" in the folder reaction" if it.get("diff") else " in the LOBSTER folder") + ". From a terminal there: jmol -s "
            + html.escape(it["file"]) + "</p></div>"
        )
    return top + (cards or "<div class='card'><p class='note'>No Jmol script for this run.</p></div>")


# ---------------------------------------------------------------------------
# About tab
# ---------------------------------------------------------------------------

#: Logo of selectlobster: a lobster whose claws are the bonding (blue) and
#: antibonding (red) lobes of a -COHP curve, with a pDOS histogram as tail.
_LOGO_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 400 470' width='190' height='223' role='img' aria-label='selectLOBSTER logo'><rect width='400' height='470' rx='60' fill='#1d3557'/><g transform='translate(40,6) scale(0.8)'><g fill='none' stroke='#f6f3ec' stroke-width='9' stroke-linecap='round'><path d='M193 100 C180 62 150 42 112 38'/><path d='M207 100 C220 62 250 42 288 38'/></g><path d='M168 150 L120 128' stroke='#f6f3ec' stroke-width='14' stroke-linecap='round'/><path d='M232 150 L280 128' stroke='#f6f3ec' stroke-width='14' stroke-linecap='round'/><path d='M126 134 C50 150 14 100 40 56 C64 80 100 78 146 94 Z' fill='#4aa3df'/><path d='M274 134 C350 150 386 100 360 56 C336 80 300 78 254 94 Z' fill='#ff7a4d'/><ellipse cx='200' cy='165' rx='48' ry='72' fill='#f6f3ec'/><circle cx='184' cy='122' r='8' fill='#1d3557'/><circle cx='216' cy='122' r='8' fill='#1d3557'/><g fill='#f6f3ec'><rect x='158' y='245' width='84' height='18' rx='6'/><rect x='166' y='269' width='68' height='18' rx='6'/><rect x='175' y='293' width='50' height='18' rx='6'/><path d='M172 318 L228 318 L246 354 L200 342 L154 354 Z'/></g></g><!-- -COHP profile --><line x1='34' y1='350' x2='366' y2='350' stroke='#f6f3ec' stroke-width='4'/><path d='M34 350 C72 350 82 314 112 312 C142 310 152 336 178 324 C202 314 216 334 250 350 Z' fill='#4aa3df'/><path d='M250 350 C262 366 282 378 300 370 C320 362 336 350 366 350 Z' fill='#ff7a4d'/><path d='M34 350 C72 350 82 314 112 312 C142 310 152 336 178 324 C202 314 216 334 250 350 C262 366 282 378 300 370 C320 362 336 350 366 350' fill='none' stroke='#f6f3ec' stroke-width='5'/><line x1='250' y1='296' x2='250' y2='384' stroke='#f6f3ec' stroke-width='4' stroke-dasharray='8 6'/><text x='200' y='443' text-anchor='middle' font-family='DejaVu Sans, Arial, sans-serif' font-size='40' font-weight='bold' fill='#f6f3ec'>select<tspan fill='#ff7a4d'>LOBSTER</tspan></text></svg>"
)

#: Banner of the Universite de Toulouse and of the LPCNO (PNG, base64).
_AFFILIATION_PNG_B64 = (
    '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'
    'dl5VeVEUa0aP/vXLx44dEfr27Usj9rm5uf7k5NRFXq93VCAQwEuR3ao6nY7LGzo3FjGyHCAZGen3zJ+/sJff7zcZDILq9XpP2u32'
    '7dOmTdupLw4atMVjkWidkB7/wx/uppy0oW08Nla49jNmzLnZ5XL82uNxDxo7dlzqgw8+5LBYEk5ZraZPbrjhhryf/vSnxbHMYeQh'
    '4LyNOYmw4x08uNH+2mv/usPr9f/C4/F0Hzt2XMof/zi22mq1HrPbbZ/+9re/fbdXr141rXVtLzQ0mqUKmcMqQoT0jbv/Wzi4z3sp'
    'ovCrSkmWeY5rs1mhHEc4j6IoRoFbfPzKHl+SvAMn27Kt3aosIkBqUTio92ATz13mgedXDLsEHFGlZFE0lEnSwo6b932j0sTB87TQ'
    'TJSo3XKHrhZkVHvux6J9aw7Cz6UVU2GcA8ui2i8G+J5eddWVZODAy4nP59PJc+379u3fR4uZoNhJNAl27JyhDgVnVr3FJCxKMNIG'
    'izpWEnz79u2UQKNNGA9Jlki3bhfTRMPS0rKQQiraDoPW9uZFd2vHnxWxCb0eDaOh+dPcdrQE2ANz7dq1iZ999sX0uXPn3ev1ervq'
    'RCZ4CmjN9fY3uHpjx/r44487rV79v+eKikp/jQOgjDrVp3M8on99RVEctXnz+qmzZ2fPnTdv7ksgSeE+vuxYc+fOvXXx4qeXBQJS'
    'byyC0AZde0qqqqoHuFyeW9555+/Tn3xy1sSFC+d92NIEQPMRl4nL5fwJIeT1oqIiOmkSE+0ixxU2ee+z9ixZsjy9qOjQa0ePHr6D'
    '7ZLg2KjU6fMFBno83tu/+mr19ClTps/Izc1dCZI4duxYPE8De/fu/5Xb7X4G93RpabFz+vQZnw0ePHDqjh07uq9Y8eoKSZJ6wl6Q'
    'RbRdLifxej1XlJeXj5k4cfJX/ftfOu4Pf/jD/khjwxYpL7/88qUHDx569dixI8OxW4M5zsY5EJAu83p9P//662+mzJ49+4nc3Nz3'
    'YiF6UYKSUJDhRx4ZT8un6vIMYjQai6688soandxCzkJv4vLy4n26Rhp6ZPo7l8sZkbvoOwA8rqXb7fntiRMnfsvahXlVWFisjB07'
    'bm27du2XPfVU9kf63yIS4+ef/4/xxInVRvb+zp1H+SdMuNUX3k823itXruy1a9fu5cXFRT/BvY42sLH1+6svc7vFm95//8Pp06fP'
    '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'
    'AABJRU5ErkJggg=='
)


#: Shown when the package metadata cannot be read.
_FALLBACK_VERSION = "0.14.0"


def _package_version() -> str:
    """Version of pyphyschemtools.

    In a source checkout (``pyproject.toml`` one folder above the module) the
    version of that file is used, since the metadata of an editable install
    keeps the version of the day of the install. Otherwise the installed
    metadata, then `_FALLBACK_VERSION`.
    """
    try:
        pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
        text = pyproject.read_text(encoding="utf-8")
        if re.search(r'^name\s*=\s*"pyphyschemtools"', text, re.M):
            found = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
            if found:
                return found.group(1)
    except (OSError, ValueError):
        pass
    try:
        from importlib.metadata import version

        return version("pyphyschemtools")
    except Exception:
        return _FALLBACK_VERSION


def _about_tab() -> str:
    """About tab: logo, version, copyright and affiliation."""
    banner = ("<div style='background:#fff;border-radius:12px;padding:10px 16px;display:inline-block'>"
              "<img alt='Universite de Toulouse, LPCNO' style='height:70px;display:block' "
              "src='data:image/png;base64," + _AFFILIATION_PNG_B64 + "'></div>")
    return (
        "<div class='card' style='text-align:center'>"
        "<div style='display:flex;justify-content:center'>" + _LOGO_SVG + "</div>"
        "<p class='note' style='margin-top:12px'>Post-processing of LOBSTER calculations: COHP, COBI, pDOS, charges, molecular orbitals and Jmol scripts.</p>"
        "<p><b>Version " + html.escape(_package_version()) + "</b>, module of "
        "<a href='https://pypi.org/project/pyphyschemtools/' target='_blank' rel='noopener' onclick='return openUrl(this.href)'>"
        "pyphyschemtools</a></p>"
        "<p>&copy; Romuald Poteau / Claude (Anthropic)</p>"
        "<p>LPCNO, Universit&eacute;  de Toulouse, INSA, CNRS, France</p>"
        "<div style='margin:14px 0'>" + banner + "</div>"
        "<p class='note'>Reads the output of "
        "<a href='http://www.cohp.de/' target='_blank' rel='noopener' onclick='return openUrl(this.href)'>LOBSTER</a>"
        " (Dronskowski group, RWTH Aachen).<br>See the "
        "<a href='" + DOC_URL + "' target='_blank' rel='noopener' onclick='return openUrl(this.href)'>online documentation</a>"
        " for the references.</p></div>"
    ).replace("Universit&eacute;  de", "Universit&eacute; de")



def _gaussian_card(run) -> str:
    """Card with the two Gaussian widths and the scan behind the optimised offset."""
    lines = sl.gaussian_summary_lines(run)
    g = run.gaussian_opt
    body = _pre("\n".join(lines), "p_gaussian")
    if g is not None and "scan" in g:
        rows = [dict(r, mark="") for r in g["scan"]]
        rows.append({"x": g["x"], "n_electrons": g["n_electrons"], "delta_n": g["n_electrons"] - g["target"],
                     "mae": g["mae"] if g["mae"] is not None else float("nan"), "mark": "optimum"})
        rows.sort(key=lambda r: r["x"])
        df = pd.DataFrame(rows)
        df["mae"] = df["mae"].astype(float)
        cols = [Col("x", "Offset", "eV", "{:+.3f}"), Col("n_electrons", "N", "e", "{:.3f}"),
                Col("delta_n", "N - target", "e", "{:+.3f}", "div"),
                Col("mae", "MAE vs LOBSTER", "e", "{:.4f}", "bar"), Col("mark", "", text=True)]
        classes = ["opt" if m else "" for m in df["mark"]]
        body += ("<p class='note'>Offset above the integration limit, number of electrons in the integrated pDOS "
                 "and mean absolute error of the atomic charges against the Mulliken charges of LOBSTER. "
                 "The optimum is the offset where N equals the target.</p>"
                 + html_table(df, cols, row_classes=classes, table_id="t_gauss"))
    return _card("Gaussian smearing and integration limit", body)


_DIFF_FORMATS = {"n_contacts": "{:+.0f}", "d_center": "{:+.3f}", "d_electrons": "{:+.3f}"}


def _vfloor(df: pd.DataFrame, key: str, floor: float = 0.01) -> float:
    """Full-color value of a difference column: its largest absolute value, at least `floor`."""
    values = pd.to_numeric(df[key], errors="coerce").abs()
    return max(float(values.max()) if values.notna().any() else 0.0, floor)


def _diff_family_card(name: str, items: list[tuple[str, str, str]], frame: pd.DataFrame, ref: str,
                      system: str, tid: str) -> str:
    """Card of one family of properties: one row per atom, reference value and difference."""
    keep = [(k, lab, unit) for k, lab, unit in items
            if f"{k}_d" in frame.columns and frame[f"{k}_d"].notna().any()]
    if not keep:
        return ""
    df = frame.copy()
    if "reactant" in df.columns:
        df["label"] = [("%s %d" % (s, a)) + ("" if not r else " (%s %d)" % (who, r))
                       for s, a, r, who in zip(df["symbol"], df["atom"], df["atom_ref"], df["reactant"])]
    else:
        df["label"] = [("%s %d" % (s, a)) + ("" if r in (0, a) else " (ref %d)" % r)
                       for s, a, r in zip(df["symbol"], df["atom"], df["atom_ref"])]
    show = df[df[[f"{k}_d" for k, _, _ in keep]].notna().any(axis=1)] if name == "Band centers" else df
    cols = [Col("label", "Atom", text=True)]
    for key, label, unit in keep:
        fmt_d = _DIFF_FORMATS.get(key, "{:+.4f}")
        cols.append(Col(f"{key}_ref", "Reference", unit, "{:.3f}" if key != "n_contacts" else "{:.0f}", group=label))
        top = float(np.nanmax(np.abs(show[f"{key}_d"].to_numpy(dtype=float))))
        # the color scale goes to the largest difference, but at least to 0.01: rounding noise stays pale
        cols.append(Col(f"{key}_d", "Difference", unit, fmt_d, "div", max(top, 0.01), group=label,
                        ref=f"{key}_ref", tol=0.001))
    return _card(name, html_table(show, cols, table_id=tid, filterable=len(show) > 12),
                 "Difference = %s - %s, on the atoms that have a counterpart in the reference. A difference in bold "
                 "blue (positive) or red (negative) is more than 1 %% of the reference value and at least 0.001." % (system, ref))


def _diff_system(i: int, ref: str, d: dict) -> str:
    """The content of the Diff tab for one system."""
    tables, label = d["tables"], d["label"]
    sid = "d%d" % i
    out = ""
    st = tables["settings"]
    warn = []
    for name, tol in (("Energy step", 1e-9), ("Energy points", 0.5), ("Decimal places", 0.5)):
        row = st[st["quantity"] == name]
        if len(row) and abs(float(row["delta"].iloc[0])) > tol:
            warn.append("%s differs (%g in the reference, %g in the system): the differences may reflect "
                        "this setting." % (name.lower(), row["reference"].iloc[0], row["system"].iloc[0]))
    if d["n_unmatched"]:
        warn.append("%d atom(s) of the system have no counterpart in the reference: they are left out of the "
                    "differences (see atommap.dat in the documentation)." % d["n_unmatched"])
    out += _alerts(warn, "warn")

    lob = tables["lobsterin"]
    if len(lob):
        lob_html = html_table(lob, [Col("keyword", "Keyword", text=True), Col("reference", ref, text=True),
                                    Col("system", label, text=True)], table_id="t_%s_lobsterin" % sid)
        lob_note = "Keywords of lobsterin that are not the same in the two folders (numbers compared as numbers)."
    else:
        lob_html = "<p class='note'>The two lobsterin files hold the same keywords.</p>"
        lob_note = ""
    out += _card("lobsterin: keywords that differ", lob_html, lob_note)

    scols = [Col("quantity", "Quantity", text=True), Col("unit", "Unit", text=True),
             Col("reference", "Reference", "", "{:.4g}"), Col("system", "System", "", "{:.4g}"),
             Col("delta", "Difference", "", "{:+.4g}", ref="reference", tol=1e-9)]
    out += _card("Settings and global results",
                 html_table(st, scols, table_id="t_%s_settings" % sid),
                 "Numerical settings of the two LOBSTER runs, and the integration limits chosen by selectLOBSTER.")

    tcols = [Col("step", "Step", text=True), Col("reference", "Reference", "s", "{:.2f}"),
             Col("system", "System", "s", "{:.2f}"), Col("delta", "Difference", "s", "{:+.2f}", "div", ref="reference", tol=0.5),
             Col("ratio", "System / reference", "", "{:.2f}")]
    out += _card("Times", html_table(tables["times"], tcols, table_id="t_%s_times" % sid),
                 "LOBSTER times are read from lobsterout; the other lines are the steps of selectLOBSTER.")
    fcols = [Col("file", "File", text=True), Col("reference", "Reference", "MB", "{:.3f}"),
             Col("system", "System", "MB", "{:.3f}"), Col("delta", "Difference", "MB", "{:+.3f}", "div", ref="reference", tol=0.001),
             Col("ratio", "System / reference", "", "{:.2f}")]
    out += _card("File sizes", html_table(tables["files"], fcols, table_id="t_%s_files" % sid, filterable=True),
                 "Global size of the .lobster files first, then each file, the largest first.")

    for fam, items in tables["families"].items():
        out += _diff_family_card(fam, items, tables["properties"], ref, label, "t_%s_%s" % (sid, fam[:3].lower()))

    frag = tables["fragments"]
    if len(frag):
        cols = [Col("fragment", "Fragment", text=True), Col("atoms", "Atoms", "", "{:.0f}")]
        for key, lab, unit in (("q_mull", "Mulliken, LOBSTER", "e"), ("q_loew", "Loewdin, LOBSTER", "e"),
                               ("q_pdos_smear", "pDOS, with smearing", "e"), ("q_pdos", "pDOS, up to E_F", "e"),
                               ("magmom_smear", "Magnetic moment, with smearing", "muB"),
                               ("magmom", "Magnetic moment, up to E_F", "muB")):
            if frag[f"{key}_d"].notna().any() and (key.startswith("q") or frag[f"{key}_ref"].abs().sum() > 0):
                cols.append(Col(f"{key}_ref", "Reference", unit, "{:.3f}", group=lab))
                cols.append(Col(f"{key}_d", "Difference", unit, "{:+.4f}", "div", _vfloor(frag, f"{key}_d"), group=lab,
                                ref=f"{key}_ref", tol=0.001))
        out += _card("Fragments", html_table(frag, cols, table_id="t_%s_frag" % sid),
                     "Sums over the matched atoms of each pdosadd set of the control file.")
    bc = tables["bandcenters"]
    if len(bc):
        out += _card("Band centers of the pDOS sets", html_table(bc, [
            Col("set", "Set", text=True), Col("atoms", "Atoms", "", "{:.0f}"),
            Col("reference", "Reference", "eV vs E_F", "{:+.3f}", group="Valence band"),
            Col("system", "System", "eV vs E_F", "{:+.3f}", group="Valence band"),
            Col("delta", "Difference", "eV", "{:+.3f}", "div", _vfloor(bc, "delta"), group="Valence band",
                ref="reference", tol=0.001),
            Col("reference_n", "Reference", "e / atom", "{:.3f}", group="Valence band"),
            Col("system_n", "System", "e / atom", "{:.3f}", group="Valence band"),
            Col("delta_n", "Difference", "e / atom", "{:+.3f}", "div", _vfloor(bc, "delta_n"), group="Valence band",
                ref="reference_n", tol=0.001),
            Col("reference_c", "Reference", "eV vs E_F", "{:+.3f}", group="Conduction band"),
            Col("system_c", "System", "eV vs E_F", "{:+.3f}", group="Conduction band"),
            Col("delta_c", "Difference", "eV", "{:+.3f}", "div", _vfloor(bc, "delta_c"), group="Conduction band",
                ref="reference_c", tol=0.001)],
            table_id="t_%s_bc" % sid),
            "Mean over the matched atoms of each set. The conduction band is the part of the energy window of "
            "LOBSTER above the Fermi level. The electrons are those of the orbitals of the set, per atom, integrated "
            "up to the Fermi level plus the smearing offset.")
    sel = tables["selections"]
    if len(sel):
        out += _card("Contact families", html_table(sel, [
            Col("selection", "Selection", text=True), Col("common", "Common pairs", "", "{:.0f}"),
            Col("d_icohp", "Sum", "eV", "{:+.3f}", "div", _vfloor(sel, "d_icohp"), group="Difference of -ICOHP"),
            Col("d_icohp_pair", "Per pair", "eV", "{:+.3f}", "div", _vfloor(sel, "d_icohp_pair"), group="Difference of -ICOHP"),
            Col("d_icobi", "Sum", "bond order", "{:+.3f}", "div", _vfloor(sel, "d_icobi"), group="Difference of ICOBI"),
            Col("new", "Pairs", "", "{:.0f}", group="New pairs"),
            Col("icohp_new", "-ICOHP", "eV", "{:.3f}", group="New pairs"),
            Col("lost", "Pairs", "", "{:.0f}", group="Lost pairs"),
            Col("icohp_lost", "-ICOHP", "eV", "{:.3f}", group="Lost pairs")], table_id="t_%s_sel" % sid),
            "One row per cohpGenerator line. -ICOHP is positive for a bonding contact. New and lost pairs are "
            "the contacts that exist in only one of the two calculations.")
    pr = tables["pairs"]
    if len(pr):
        ref_sym = d["run"].structure.symbols
        rsym = d["reference_symbols"]
        rows = []
        for _, r in pr.iterrows():
            new = pd.isna(r["dist_ref"])
            sy = ref_sym if new else rsym
            rows.append({
                "selection": r["selection"],
                "pair": "%s%d - %s%d%s" % (sy[int(r["atom1"]) - 1], r["atom1"], sy[int(r["atom2"]) - 1],
                                           r["atom2"], " (system numbers)" if new else ""),
                "status": "new" if new else ("lost" if pd.isna(r["dist_sys"]) else "common"),
                **{k: r[k] for k in ("dist_ref", "dist_sys", "-ICOHP_ref", "-ICOHP_sys", "delta",
                                     "ICOBI_ref", "ICOBI_sys", "delta_ICOBI")}})
        pt = pd.DataFrame(rows)
        out += _card("Bond list", html_table(pt, [
            Col("selection", "Selection", text=True), Col("pair", "Pair", text=True),
            Col("status", "Status", text=True),
            Col("dist_ref", "Reference", "\u00c5", "{:.3f}", group="Distance"),
            Col("dist_sys", "System", "\u00c5", "{:.3f}", group="Distance"),
            Col("-ICOHP_ref", "Reference", "eV", "{:.2f}", group="-ICOHP"),
            Col("-ICOHP_sys", "System", "eV", "{:.2f}", group="-ICOHP"),
            Col("delta", "Difference", "eV", "{:+.3f}", "div", _vfloor(pt, "delta"), group="-ICOHP",
                ref="-ICOHP_ref", tol=0.001),
            Col("ICOBI_ref", "Reference", "bond order", "{:.3f}", group="ICOBI"),
            Col("ICOBI_sys", "System", "bond order", "{:.3f}", group="ICOBI"),
            Col("delta_ICOBI", "Difference", "bond order", "{:+.3f}", "div", _vfloor(pt, "delta_ICOBI"), group="ICOBI",
                ref="ICOBI_ref", tol=0.001)],
            table_id="t_%s_pairs" % sid, filterable=True),
            "Every contact of every selection, with the values summed over the spins.")

    cards = ""
    for it in d["jmol_items"]:
        pid = "p_jmol_" + it["key"]
        cards += (
            "<div class='card'><h2>" + html.escape(it["title"]) + "</h2>"
            "<div class='row'><button class='btn' onclick=\"copyPre('" + pid + "',this)\">Copy script</button>"
            "<button class='btn main needwin' disabled data-key='" + html.escape(it["key"]) + "' data-spt='"
            + html.escape(it["file"]) + "' data-diff='1' onclick='loadJmol(this)'>Load in Jmol</button>"
            "<span id='st_" + html.escape(it["key"]) + "' class='status'></span></div>"
            "<pre id='" + pid + "'>" + html.escape(it["text"]) + "</pre></div>")
    out += ("<h3 style='margin:22px 0 10px;font-size:15px'>Jmol: differences on the structure of the system</h3>"
            + (cards or "<div class='card'><p class='note'>No Jmol script for this system.</p></div>"))
    return out


def render_diff_tab(results: dict) -> str:
    """The Diff tab: tables of the differences, system minus reference, for each system.

    Parameters
    ----------
    results : dict
        What ``select_lobster.run_diff`` stored in its `results` argument.

    Returns
    -------
    str
        HTML of the tab. With several systems a row of buttons chooses the one shown.
    """
    systems = results["systems"]
    ref = results["reference"].label
    ref_symbols = results["reference"].run.structure.symbols
    for d in systems:
        d["reference_symbols"] = ref_symbols
    out_dir = results["out"]

    ov_rows = []
    for d in systems:
        t = d["tables"]
        prop = t["properties"]

        def worst(col: str) -> float:
            v = prop[col].to_numpy(dtype=float) if col in prop.columns else np.array([])
            return float(np.nanmax(np.abs(v))) if v.size and np.isfinite(v).any() else float("nan")

        times, files = t["times"], t["files"]
        wall = times[times["step"] == "LOBSTER, wall time"]
        total = files[files["file"] == "All .lobster files"]
        ov_rows.append({
            "system": d["label"], "matched": d["n_matched"],
            "keywords": len(t["lobsterin"]),
            "wall": float(wall["delta"].iloc[0]) if len(wall) else np.nan,
            "size": float(total["delta"].iloc[0]) if len(total) else np.nan,
            "q_mull": worst("q_mull_d"), "q_pdos": worst("q_pdos_smear_d"),
            "magmom": worst("magmom_smear_d"), "icohp": worst("icohp_sum_d"), "icobi": worst("icobi_sum_d"),
        })
    ov = pd.DataFrame(ov_rows)
    ov_cols = [Col("system", "System", text=True), Col("matched", "Matched atoms", "", "{:.0f}"),
               Col("keywords", "lobsterin differences", "keywords", "{:.0f}"),
               Col("wall", "LOBSTER wall time", "s", "{:+.1f}"), Col("size", "Size of .lobster files", "MB", "{:+.2f}"),
               Col("q_mull", "Mulliken charge", "e", "{:.4f}", group="Largest |difference|"),
               Col("q_pdos", "pDOS charge", "e", "{:.4f}", group="Largest |difference|"),
               Col("magmom", "Magnetic moment", "muB", "{:.4f}", group="Largest |difference|"),
               Col("icohp", "-ICOHP sum", "eV", "{:.4f}", group="Largest |difference|"),
               Col("icobi", "ICOBI sum", "bond order", "{:.4f}", group="Largest |difference|")]
    summary = results.get("summary")
    if summary is not None and "E_ads_total_kcal.mol-1" in summary.columns:
        ads = summary.set_index("system")["E_ads_total_kcal.mol-1"]
        ov["e_ads"] = [float(ads.get(s, np.nan)) for s in ov["system"]]
        ov_cols.append(Col("e_ads", "Adsorption energy", "kcal.mol-1", "{:.2f}"))
    head = _card(
        "Differences: system - reference",
        "<div class='alert info'>Reference: <b>%s</b>. All the tables and the Jmol files are also in "
        "<code>%s</code>.</div>" % (html.escape(ref), html.escape(str(out_dir)))
        + html_table(ov, ov_cols, table_id="t_diff_overview"),
        "One row per system. Meant for calculations whose LOBSTER options differ (or any two calculations "
        "with matched atoms, see atommap.dat). In the tables, a difference in bold bright blue (positive) or "
        "bright red (negative) is more than 1 % of the reference value.")
    nav = ""
    if len(systems) > 1:
        nav = "<div class='row' id='diffnav'>" + "".join(
            "<button class='btn%s' onclick='diffSys(%d)'>%s</button>" % (" main" if i == 0 else "", i, html.escape(d["label"]))
            for i, d in enumerate(systems)) + "</div>"
    body = "".join(
        "<div class='diffsys' id='diffsys_%d'%s>%s</div>" % (
            i, "" if i == 0 else " style='display:none'", _diff_system(i, ref, d))
        for i, d in enumerate(systems))
    return head + nav + body


def _reaction_energy_card(rx: dict, tid: str) -> str:
    """Card with the equation, the energy of each species and the energy balance."""
    en = rx["energy"]
    table = en["table"].copy()
    table["signed"] = [(-1 if r == "reactant" else 1) * c * e
                       for r, c, e in zip(table["role"], table["coefficient"], table["energy"])]
    totals = {"species": "Reaction energy", "signed": "%+.2f" % en["e_ev"],
              "kcal": "%+.1f" % en["e_kcal"]}
    table["kcal"] = [sl.ev_to_kcal_per_mol(v) for v in table["signed"]]
    cols = [Col("species", "Species", text=True), Col("role", "Role", text=True),
            Col("coefficient", "Coefficient", "", "{:g}"),
            Col("energy", "Energy", "eV", "{:.6f}"),
            Col("signed", "Contribution", "eV", "{:+.2f}", group="Products - reactants"),
            Col("kcal", "Contribution", "kcal.mol-1", "{:+.1f}", group="Products - reactants"),
            Col("source", "Folder or source", text=True)]
    body = _alerts(en["warnings"], "warn")
    body += ("<p><b>%s</b>: <b>%+.2f eV</b> = <b>%+.1f kcal.mol-1</b></p>"
             % (html.escape(en["equation"]), en["e_ev"], en["e_kcal"]))
    body += html_table(table, cols, totals, table_id=tid)
    return _card("Energy balance", body,
                 "Total energy (sigma to 0) of the last ionic step of each OUTCAR. The reaction energy is the sum "
                 "of the products minus the sum of the reactants. A species with no calculation is given as an "
                 "energy in the reaction file.")


def _reaction_system(i: int, rx: dict) -> str:
    """The content of the Reaction tab for one reaction."""
    sid = "r%d" % i
    comb = rx["combined"]
    out = ""
    warn = []
    if comb["n_unmatched"]:
        warn.append("%d atom(s) of %s have no counterpart in any reactant: they are left out of the differences "
                    "(see atommap_<species>.dat in the documentation)." % (comb["n_unmatched"], rx["label"]))
    for d in rx["reactants"]:
        st = d["tables"]["settings"]
        for name, tol in (("Energy step", 1e-4), ("Energy points", 0.5), ("Decimal places", 0.5)):
            row = st[st["quantity"] == name]
            if len(row) and abs(float(row["delta"].iloc[0])) > tol:
                warn.append("%s differs between %s and %s (%g and %g): the differences may reflect this setting."
                            % (name.lower(), d["reference"], rx["label"], row["reference"].iloc[0], row["system"].iloc[0]))
    fnotes = comb.get("fragment_notes") or {"warnings": [], "info": []}
    out += _alerts(warn + fnotes["warnings"], "warn")
    out += _alerts(fnotes["info"], "info")
    out += _reaction_energy_card(rx, "t_%s_energy" % sid)
    out += _integration_card(rx.get("diagnostics", []), "t_%s_diag" % sid)

    frag = comb["fragments"]
    if len(frag):
        cols = [Col("fragment", "Fragment", text=True), Col("atoms", "Atoms", "", "{:.0f}"),
                Col("matched", "With counterpart", "", "{:.0f}"), Col("reactants", "From", text=True)]
        for key, lab, unit in _DIFF_KEYS_FRAG:
            if frag[f"{key}_d"].notna().any() and (key.startswith("q") or frag[f"{key}_sys"].abs().sum() > 0):
                cols.append(Col(f"{key}_ref", "Reactant", unit, "{:.3f}", group=lab))
                cols.append(Col(f"{key}_sys", "Product", unit, "{:.3f}", group=lab))
                cols.append(Col(f"{key}_d", "Difference", unit, "{:+.4f}", "div", _vfloor(frag, f"{key}_d"), group=lab,
                                ref=f"{key}_ref", tol=0.001))
        out += _card("Charge transfer by fragment", html_table(frag, cols, table_id="t_%s_frag" % sid),
                     "Sums over the atoms of each pdosadd set of the control file that have a counterpart in a reactant. "
                     "The last row sums every atom with a counterpart: the difference of the charges is the charge "
                     "that is not accounted for, and is zero when the charge is conserved.")
    bc = comb["bandcenters"]
    if len(bc):
        out += _card("Band centers of the pDOS sets", html_table(bc, [
            Col("set", "Set", text=True), Col("atoms", "Atoms", "", "{:.0f}"), Col("reactant", "Reactant", text=True),
            Col("reference", "Reactant", "eV vs E_F", "{:+.3f}", group="Valence band"),
            Col("system", "Product", "eV vs E_F", "{:+.3f}", group="Valence band"),
            Col("delta", "Difference", "eV", "{:+.3f}", "div", _vfloor(bc, "delta"), group="Valence band",
                ref="reference", tol=0.001),
            Col("reference_n", "Reactant", "e / atom", "{:.3f}", group="Valence band"),
            Col("system_n", "Product", "e / atom", "{:.3f}", group="Valence band"),
            Col("delta_n", "Difference", "e / atom", "{:+.3f}", "div", _vfloor(bc, "delta_n"), group="Valence band",
                ref="reference_n", tol=0.001),
            Col("reference_c", "Reactant", "eV vs E_F", "{:+.3f}", group="Conduction band"),
            Col("system_c", "Product", "eV vs E_F", "{:+.3f}", group="Conduction band"),
            Col("delta_c", "Difference", "eV", "{:+.3f}", "div", _vfloor(bc, "delta_c"), group="Conduction band",
                ref="reference_c", tol=0.001)],
            table_id="t_%s_bc" % sid),
            "Mean over the atoms of each set, compared with the reactant that holds them. The conduction band is "
            "the part of the energy window of LOBSTER above the Fermi level. The electrons are those of the orbitals "
            "of the set, per atom, integrated up to the Fermi level plus the smearing offset.")
    fb = comb.get("fragment_bonds")
    if fb is not None and len(fb):
        fb = fb.copy()
        fb["pair"] = [a if a == b else f"{a} - {b}" for a, b in zip(fb["a"], fb["b"])]
        fb["kind"] = ["intra" if a == b else "inter" for a, b in zip(fb["a"], fb["b"])]
        net_tot = float(fb["net_icohp"].sum())
        fb_totals = {"pair": "Total", "common": "%d" % fb["common"].sum(), "strengthened": "%d" % fb["strengthened"].sum(),
                     "weakened": "%d" % fb["weakened"].sum(), "unchanged": "%d" % fb["unchanged"].sum(),
                     "d_icohp": "%+.3f" % fb["d_icohp"].sum(), "d_icobi": "%+.3f" % fb["d_icobi"].sum(),
                     "formed": "%d" % fb["formed"].sum(), "broken": "%d" % fb["broken"].sum(),
                     "net_icohp": "%+.3f" % net_tot, "net_icobi": "%+.3f" % fb["net_icobi"].sum(),
                     "trend": "strengthened" if net_tot > 0.01 else ("weakened" if net_tot < -0.01 else "unchanged")}
        for c_ in ("strengthened", "weakened", "unchanged", "d_icohp", "d_icobi", "common"):
            fb[c_] = fb[c_].astype(float).where(fb["common"] > 0)
        out += _card("Bonds strengthened or weakened, by fragment", html_table(fb, [
            Col("pair", "Fragments", text=True), Col("kind", "Kind", text=True),
            Col("common", "Bonds", "", "{:.0f}", group="Common to a reactant and the product"),
            Col("strengthened", "Stronger", "", "{:.0f}", group="Common to a reactant and the product"),
            Col("weakened", "Weaker", "", "{:.0f}", group="Common to a reactant and the product"),
            Col("unchanged", "Unchanged", "", "{:.0f}", group="Common to a reactant and the product"),
            Col("d_icohp", "Sum", "eV", "{:+.3f}", "div", _vfloor(fb, "d_icohp"), group="Difference of -ICOHP"),
            Col("d_icobi", "Sum", "bond order", "{:+.3f}", "div", _vfloor(fb, "d_icobi"), group="Difference of ICOBI"),
            Col("formed", "Formed", "", "{:.0f}", group="Contacts"),
            Col("broken", "Broken", "", "{:.0f}", group="Contacts"),
            Col("net_icohp", "Net -ICOHP", "eV", "{:+.3f}", "div", _vfloor(fb, "net_icohp"), group="Balance"),
            Col("net_icobi", "Net ICOBI", "bond order", "{:+.3f}", "div", _vfloor(fb, "net_icobi"), group="Balance"),
            Col("trend", "Trend", text=True, group="Balance")], fb_totals, table_id="t_%s_fragchg" % sid),
            "Each contact is assigned to the pdosadd fragments that hold its two atoms (inside a fragment, or between "
            "two fragments). A bond common to a reactant and the product is stronger (weaker) when -ICOHP grows (drops) "
            "by more than 0.01 eV; the sums are over these bonds. The net balance adds the -ICOHP of the formed "
            "contacts and subtracts that of the broken ones, and the trend says whether the bonding of the fragment "
            "grew or dropped. -ICOHP is positive for a bonding contact. A dash means that there is nothing to "
            "compare, for example between two fragments that are separate in the reactants. Every contact is in one "
            "row only, so the Total row is the change of the sum of -ICOHP over all the contacts. The same bonds are "
            "coloured in the first Jmol scripts below.")
    sel = comb["selections"]
    if len(sel):
        sel = sel.copy()
        sel_totals = {"selection": "Total", "common": "%d" % sel["common"].sum(),
                      "d_icohp": "%+.3f" % sel["d_icohp"].sum(), "d_icobi": "%+.3f" % sel["d_icobi"].sum(),
                      "formed": "%d" % sel["formed"].sum(), "icohp_formed": "%.3f" % sel["icohp_formed"].sum(),
                      "icobi_formed": "%.3f" % sel["icobi_formed"].sum(),
                      "broken": "%d" % sel["broken"].sum(), "icohp_broken": "%.3f" % sel["icohp_broken"].sum(),
                      "icobi_broken": "%.3f" % sel["icobi_broken"].sum(),
                      "net_icohp": "%+.3f" % sel["net_icohp"].sum(), "net_icobi": "%+.3f" % sel["net_icobi"].sum()}
        for c_ in ("d_icohp", "d_icobi"):
            sel[c_] = sel[c_].astype(float).where(sel["common"] > 0)
        for c_ in ("icohp_formed", "icobi_formed"):
            sel[c_] = sel[c_].astype(float).where(sel["formed"] > 0)
        for c_ in ("icohp_broken", "icobi_broken"):
            sel[c_] = sel[c_].astype(float).where(sel["broken"] > 0)
        out += _card("Bonds formed and broken, by type of bond", html_table(sel, [
            Col("selection", "Selection", text=True), Col("common", "Common pairs", "", "{:.0f}"),
            Col("d_icohp", "Sum", "eV", "{:+.3f}", "div", _vfloor(sel, "d_icohp"), group="Difference of -ICOHP, common pairs"),
            Col("d_icobi", "Sum", "bond order", "{:+.3f}", "div", _vfloor(sel, "d_icobi"), group="Difference of ICOBI, common pairs"),
            Col("formed", "Pairs", "", "{:.0f}", group="Formed"),
            Col("icohp_formed", "-ICOHP", "eV", "{:.3f}", group="Formed"),
            Col("icobi_formed", "ICOBI", "bond order", "{:.3f}", group="Formed"),
            Col("broken", "Pairs", "", "{:.0f}", group="Broken"),
            Col("icohp_broken", "-ICOHP", "eV", "{:.3f}", group="Broken"),
            Col("icobi_broken", "ICOBI", "bond order", "{:.3f}", group="Broken"),
            Col("net_icohp", "Net -ICOHP", "eV", "{:+.3f}", "div", _vfloor(sel, "net_icohp"), group="Balance"),
            Col("net_icobi", "Net ICOBI", "bond order", "{:+.3f}", "div", _vfloor(sel, "net_icobi"), group="Balance")],
            sel_totals, table_id="t_%s_sel" % sid),
            "One row per cohpGenerator line, which is one type of bond (for example Ru-Ru or Ru-O). A formed pair "
            "exists in the product and in no reactant, a broken pair exists in a reactant and not in the product "
            "(its atoms are numbered as in that reactant). -ICOHP is positive for a bonding contact, and the net "
            "balance is the difference of the common pairs, plus the formed pairs, minus the broken ones. A dash "
            "means that there is nothing to count. A contact that two lines select is counted in both rows here, "
            "so the Total can differ from the one of the table by fragment, which counts it once.")
    pl = comb["pairs"]
    if len(pl):
        cols = [Col("selection", "Selection", text=True), Col("pair", "Pair", text=True),
                Col("status", "Status", text=True), Col("reactant", "Reactant", text=True),
                Col("dist_ref", "Reactant", "\u00c5", "{:.3f}", group="Distance"),
                Col("dist_sys", "Product", "\u00c5", "{:.3f}", group="Distance"),
                Col("icohp_ref", "Reactant", "eV", "{:.2f}", group="-ICOHP"),
                Col("icohp_sys", "Product", "eV", "{:.2f}", group="-ICOHP"),
                Col("d_icohp", "Difference", "eV", "{:+.3f}", "div", _vfloor(pl, "d_icohp"), group="-ICOHP",
                    ref="icohp_ref", tol=0.001),
                Col("icobi_ref", "Reactant", "bond order", "{:.3f}", group="ICOBI"),
                Col("icobi_sys", "Product", "bond order", "{:.3f}", group="ICOBI"),
                Col("d_icobi", "Difference", "bond order", "{:+.3f}", "div", _vfloor(pl, "d_icobi"), group="ICOBI",
                    ref="icobi_ref", tol=0.001)]
        order = {"formed": 0, "broken": 1, "common": 2}
        show = pl.assign(_o=pl["status"].map(order)).sort_values(["_o", "k"], kind="stable")
        out += _card("Contact list", html_table(show, cols, table_id="t_%s_pairs" % sid, filterable=True),
                     "Every contact of every selection, the formed and broken ones first.")

    props = comb["properties"]
    for fam, items in comb["families"].items():
        out += _diff_family_card(fam, items, props, "the reactants", rx["label"], "t_%s_%s" % (sid, fam[:3].lower()))

    cards = ""
    for it in rx["jmol_items"]:
        pid = "p_jmol_" + it["key"]
        cards += (
            "<div class='card'><h2>" + html.escape(it["title"]) + "</h2>"
            "<div class='row'><button class='btn' onclick=\"copyPre('" + pid + "',this)\">Copy script</button>"
            "<button class='btn main needwin' disabled data-key='" + html.escape(it["key"]) + "' data-spt='"
            + html.escape(it["file"]) + "' data-diff='1' onclick='loadJmol(this)'>Load in Jmol</button>"
            "<span id='st_" + html.escape(it["key"]) + "' class='status'></span></div>"
            "<pre id='" + pid + "'>" + html.escape(it["text"]) + "</pre></div>")
    out += ("<h3 style='margin:22px 0 10px;font-size:15px'>Jmol: differences on the structure of the product</h3>"
            + (cards or "<div class='card'><p class='note'>No Jmol script for this reaction.</p></div>"))
    return out


_DIFF_KEYS_FRAG = [("q_mull", "Mulliken, LOBSTER", "e"), ("q_loew", "Loewdin, LOBSTER", "e"),
                   ("q_pdos_smear", "pDOS, with smearing", "e"),
                   ("magmom_smear", "Magnetic moment, with smearing", "muB")]


def _integration_card(rows: list[dict], table_id: str) -> str:
    """Card that checks the integration of the pDOS of every calculation of the reaction."""
    if not rows:
        return ""
    df = pd.DataFrame(rows)
    cols = [Col("species", "Calculation", text=True), Col("mode", "GAUSSIAN", text=True),
            Col("offset", "Offset", "eV", "{:+.3f}"),
            Col("n_electrons", "Integrated", "e", "{:.2f}", group="Electrons"),
            Col("n_vasp", "VASP", "e", "{:.1f}", group="Electrons"),
            Col("deviation", "Deviation", "%", "{:+.2f}", "div", 1.0, group="Electrons"),
            Col("mae", "MAE of the populations", "e", "{:.4f}", group="Comparison with LOBSTER"),
            Col("spilling", "Charge spilling", "%", "{:.2f}", group="Comparison with LOBSTER"),
            Col("status", "Status", text=True)]
    return _card("Integration diagnostic", html_table(df, cols, table_id=table_id),
                 "The pDOS is integrated with the offset GAUSSIAN (auto: optimised so that the integrated pDOS holds "
                 "the electrons of VASP). The deviation of the electron count, the mean absolute difference between the "
                 "pDOS populations and the Mulliken populations of LOBSTER (MAE) and the charge spilling tell whether "
                 "the populations of the species can be compared; the scan of each offset is in the Summary tab of the "
                 "calculation. With GAUSSIAN auto the integrated electrons equal those of VASP by construction, so the "
                 "deviation is near zero whatever the quality of the projection: the MAE and the charge spilling are "
                 "the real checks. The charge spilling is the part of the charge that the LOBSTER basis does not "
                 "capture, and has nothing to do with the electron count; it is flagged above 1.5 %. The status is ok, "
                 "or says what to check.")


def render_reaction_tab(results: dict) -> str:
    """The Reaction tab: energy balance and differences product - reactants.

    Parameters
    ----------
    results : dict
        What ``select_lobster.run_reaction`` stored in its `results` argument.

    Returns
    -------
    str
        HTML of the tab. With several reactions, a row of buttons chooses the one shown.
    """
    reactions = results["reactions"]
    out_dir = results["out"]
    summary = results["summary"]
    head = "<div class='alert info'>Differences are product - reactants. The files of the analysis are in <code>%s</code>.</div>" \
        % html.escape(str(out_dir))
    if len(reactions) > 1:
        cols = [Col("product", "Product", text=True), Col("reaction", "Reaction", text=True),
                Col("E_rxn_eV", "Reaction energy", "eV", "{:+.2f}"),
                Col("E_rxn_kcal.mol-1", "Reaction energy", "kcal.mol-1", "{:+.1f}")]
        head += _card("Reactions", html_table(summary, cols, table_id="t_reaction_overview"),
                      "The usual tabs show the first product.")
    nav = ""
    if len(reactions) > 1:
        nav = "<div class='row' id='rxnav'>" + "".join(
            "<button class='btn%s' onclick='rxSys(%d)'>%s</button>" % (" main" if i == 0 else "", i, html.escape(r["label"]))
            for i, r in enumerate(reactions)) + "</div>"
    body = "".join(
        "<div class='rxsys' id='rxsys_%d'%s>%s</div>" % (i, "" if i == 0 else " style='display:none'", _reaction_system(i, r))
        for i, r in enumerate(reactions))
    return head + nav + body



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
    extra_tabs: list[tuple[str, str, str]] | None = None,
    extra_chips: list[tuple[str, str]] | None = None,
    lead_tabs: list[tuple[str, str, str]] | None = None,
    reaction: dict | None = None,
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
    extra_tabs : list of (id, name, html), optional
        Tabs added after the About tab, at the far right (the Diff tab of ``--diff``).
    extra_chips : list of (text, kind), optional
        Chips added to the header.
    lead_tabs : list of (id, name, html), optional
        Tabs added before the Summary tab, at the far left (the Reaction tab of ``--reaction``).
    reaction : dict, optional
        One reaction of ``select_lobster.run_reaction`` whose product is `run`: its energy
        balance goes to the Summary tab and the differences with the reactants are added
        to the tables of the Atoms, pDOS and Bonds tabs.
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
    sig = getattr(run, "lobster_sigma", None)
    stats.append(_stat("LOBSTER Gaussian", ("%.2f" % sig) if sig is not None else "n/a", "eV, sigma"))
    gmode = {"auto": "optimised", "lobster": "from LOBSTER", "value": "from the input"}[run.gaussian_mode]
    stats.append(_stat("selectLOBSTER GAUSSIAN", "%+.3f" % run.control.gaussian_width, "eV, " + gmode))
    if run.mid_gap is not None:
        g = run.mid_gap
        stats.append(_stat("HOMO-LUMO gap", "%.2f" % g["gap"], "eV, middle of the gap"))
    if spill:
        stats.append(_stat("Charge spilling", "%.2f %%" % spill[0][1], "LOBSTER"))
    if getattr(run, "doe_data", None) is not None:
        stats.append(_stat("Band energy", "%.1f" % run.doe_data.attrs["band_energy"], "eV, integral of the DOE up to E_F"))
    if reaction is not None:
        en = reaction["energy"]
        stats.insert(0, _stat("Reaction energy", "%+.2f" % en["e_ev"],
                              "eV = %+.1f kcal.mol-1" % en["e_kcal"]))
    alerts = ""
    if run.mid_gap is not None:
        g = run.mid_gap
        alerts += _alerts(["Non-metallic system: the pDOS is integrated up to the middle of the gap (%+.2f eV from "
                           "the Fermi level of VASP). Use --ef-no-mid-gap to keep the VASP value." % g["shift"]], "info")
    for key, kind in (("warnings", "warn"), ("errors", "err")):
        alerts += _alerts(notes.get(key, []), kind)
    timings = pd.DataFrame([{"step": k.replace("_", " "), "time": v} for k, v in run.timings.items()])
    reaction_card = _reaction_energy_card(reaction, "t_summary_energy") if reaction is not None else ""
    summary = (
        alerts + "<div class='grid'>" + "".join(stats) + "</div>" + reaction_card
        + _card("LOBSTER run", _pre("\n".join(sl.lobster_settings_lines(run.lobster_dir)) or "No lobsterin or lobsterout found.", "p_settings"))
        + _card("Electron count", _pre(sl.format_electron_summary(run), "p_electrons"))
        + _gaussian_card(run)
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
        Col("valence", "Valence", "", "{:.2f}", "bo", group="Bonding"),
        Col("ox", "Ox. score", "", "{:+.2f}", "div", 3.0, group="Bonding"),
        Col("cn", "CN", "", "{:.0f}", group="Bonding"),
        Col("icohp_sum", "-ICOHP sum", "eV", "{:.1f}", "bo", group="Bonding"),
        Col("icohp_mean", "-ICOHP mean", "eV", "{:.1f}", "bo", group="Bonding"),
        Col("icohp_mean_kcal", "-ICOHP mean", "kcal.mol-1", "{:.1f}", "bo", group="Bonding"),
        Col("icobi_sum", "ICOBI sum", "bond order", "{:.2f}", "bo", group="Bond order"),
        Col("valence_far", "Far valence", "bond order", "{:.2f}", "bo", group="Bond order"),
    ]
    if atoms["d_center"].notna().any():
        acols += [Col("d_center", "Valence", "eV vs E_F", "{:+.2f}", group="d band center"),
                  Col("d_center_cond", "Conduction", "eV vs E_F", "{:+.2f}", group="d band center"),
                  Col("d_center_full", "Whole band", "eV vs E_F", "{:+.2f}", group="d band center"),
                  Col("d_electrons", "d electrons", "e", "{:.2f}", group="d band")]
    if reaction is not None:
        props = reaction["combined"]["properties"].set_index("atom")
        atoms["rx_from"] = [props["reactant"].get(a, "") or "-" for a in atoms["atom"]]
        for key, new, new_ref in (("q_pdos_smear", "rx_dq", "rx_q_ref"), ("q_mull", "rx_dqm", "rx_qm_ref"),
                                  ("magmom_smear", "rx_dmag", "rx_mag_ref"), ("d_center", "rx_ddc", "rx_dc_ref"),
                                  ("valence", "rx_dval", "rx_val_ref"), ("icohp_sum", "rx_dic", "rx_ic_ref"),
                                  ("icobi_sum", "rx_dcb", "rx_cb_ref")):
            atoms[new] = [props[f"{key}_d"].get(a, np.nan) for a in atoms["atom"]] if f"{key}_d" in props else np.nan
            atoms[new_ref] = [props[f"{key}_ref"].get(a, np.nan) for a in atoms["atom"]] if f"{key}_ref" in props else np.nan
        grp = "Difference with the reactant"
        acols += [Col("rx_from", "From", text=True, group=grp)]
        for new, new_ref, label, unit, fmt in (
                ("rx_dq", "rx_q_ref", "Charge", "e", "{:+.3f}"), ("rx_dqm", "rx_qm_ref", "Charge, LOBSTER", "e", "{:+.3f}"),
                ("rx_dmag", "rx_mag_ref", "Magnetic moment", "muB", "{:+.3f}"),
                ("rx_ddc", "rx_dc_ref", "d band center", "eV", "{:+.3f}"),
                ("rx_dval", "rx_val_ref", "Valence", "bond order", "{:+.3f}"),
                ("rx_dic", "rx_ic_ref", "-ICOHP sum", "eV", "{:+.2f}"),
                ("rx_dcb", "rx_cb_ref", "ICOBI sum", "bond order", "{:+.2f}")):
            if atoms[new].notna().any() and (new != "rx_dmag" or polarized):
                acols.append(Col(new, label, unit, fmt, "div", _vfloor(atoms, new), group=grp, ref=new_ref, tol=0.001))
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
        "the part of the valence carried by atoms not listed in the cohpGenerator lines."
        + (" The last columns give the difference product - reactant, on the reactant that holds the atom "
           "(see the Reaction tab); in bold blue or red when it exceeds 1 % of the reactant value." if reaction is not None else ""),
    )
    coverage = sl.bond_order_coverage_lines(atoms_table)
    extra = sl.oxidation_score_sum_lines(run, atoms_table) + sl.charge_anomaly_lines(run)
    atoms_html = _alerts(coverage, "warn" if len(coverage) > 1 else "info") + _alerts(extra, "warn") + atoms_html

    # -- bonds
    bcols = [
        Col("legend", "Set", text=True), Col("selection", "Selection", text=True),
        Col("n_pairs", "Pairs", "", "{:.0f}"),
        Col("icohp", "Total", "eV", "{:.2f}", "bo", group="-ICOHP"),
        Col("icohp_pair", "Per pair", "eV", "{:.2f}", "bo", group="-ICOHP"),
        Col("icohp_pair_kcal", "Per pair", "kcal.mol-1", "{:.1f}", "bo", group="-ICOHP"),
        Col("icobi", "Total", "bond order", "{:.2f}", "bo", group="ICOBI"),
        Col("icobi_pair", "Per pair", "bond order", "{:.2f}", "bo", group="ICOBI"),
        Col("ratio", "-ICOHP / ICOBI", "eV", "{:.2f}"),
    ]
    if run.compute_coop:
        bcols += [Col("icoop", "Total", "e", group="ICOOP"), Col("icoop_pair", "Per pair", "e", group="ICOOP")]
    if reaction is not None:
        sel = reaction["combined"]["selections"]
        if len(sel):
            by_k = sel.set_index("k")
            for key, src in (("rx_common", "common"), ("rx_dsum", "d_icohp"), ("rx_dcobi", "d_icobi"),
                             ("rx_formed", "formed"), ("rx_fsum", "icohp_formed"),
                             ("rx_broken", "broken"), ("rx_bsum", "icohp_broken")):
                bonds[key] = [by_k[src].get(int(k), np.nan) for k in bonds["set"]]
            grp = "Product - reactants"
            bcols += [Col("rx_common", "Common pairs", "", "{:.0f}", group=grp),
                      Col("rx_dsum", "Difference of -ICOHP", "eV", "{:+.3f}", "div", _vfloor(bonds, "rx_dsum"), group=grp),
                      Col("rx_dcobi", "Difference of ICOBI", "bond order", "{:+.3f}", "div", _vfloor(bonds, "rx_dcobi"), group=grp),
                      Col("rx_formed", "Formed pairs", "", "{:.0f}", group=grp),
                      Col("rx_fsum", "-ICOHP formed", "eV", "{:.3f}", group=grp),
                      Col("rx_broken", "Broken pairs", "", "{:.0f}", group=grp),
                      Col("rx_bsum", "-ICOHP broken", "eV", "{:.3f}", group=grp)]
    bonds_html = _card("Bond families", html_table(bonds, bcols, swatch="color", table_id="t_bonds"),
                       "One row per analysis set of the control file. Integrals up to the Fermi level, read from "
                       "ICOHPLIST and ICOBILIST.")
    pcols = [
        Col("legend", "Set", text=True), Col("atom1", "Atom 1", text=True), Col("atom2", "Atom 2", text=True),
        Col("distance", "Distance", "\u00c5", "{:.3f}"),
        Col("icohp", "-ICOHP", "eV", "{:.2f}", "bo"), Col("icobi", "ICOBI", "bond order", "{:.2f}", "bo"),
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
        Col("band_center_abs", "Band center F", "eV", "{:+.2f}", group="Valence band"),
        Col("band_center", "Band center F0", "eV vs E_F", "{:+.2f}", group="Valence band"),
        Col("band_width", "Band width", "eV^2", "{:.2f}", group="Valence band"),
        Col("band_center_c", "Band center F0", "eV vs E_F", "{:+.2f}", group="Conduction band"),
        Col("band_width_c", "Band width", "eV^2", "{:.2f}", group="Conduction band"),
        Col("electrons", "Valence electrons", "e", "{:.2f}", "seq"),
        Col("per_atom", "Per atom", "e", "{:.2f}"),
    ]
    if reaction is not None:
        bc = reaction["combined"]["bandcenters"]
        if len(bc):
            by_k = bc.set_index("k")
            plain = [(str(sp) in ("", "a+b")) for sp in pdos["spin"]]

            def pick(col: str) -> list:
                return [by_k[col].get(k, np.nan) if (ok and isinstance(k, (int, np.integer))) else np.nan
                        for k, ok in zip(pdos["set"], plain)]

            pdos["rx_ref"], pdos["rx_d"] = pick("reference"), pick("delta")
            pdos["rx_from"] = [by_k["reactant"].get(k, "") if (ok and isinstance(k, (int, np.integer))) else ""
                               for k, ok in zip(pdos["set"], plain)]
            dcols += [Col("rx_from", "From", text=True, group="Band center F0, product - reactant"),
                      Col("rx_ref", "Reactant", "eV vs E_F", "{:+.3f}", group="Band center F0, product - reactant"),
                      Col("rx_d", "Difference", "eV", "{:+.3f}", "div", _vfloor(pdos, "rx_d"),
                          group="Band center F0, product - reactant", ref="rx_ref", tol=0.001)]
    classes = [("spin spin_" + s) if (polarized and s in ("alpha", "beta")) else "" for s in pdos["spin"]]
    spin_menu = ("<div class='row'><label class='chk'><input type='checkbox' onchange=\"pdosSpin('alpha',this.checked)\"> "
                 "Show alpha</label><label class='chk'><input type='checkbox' onchange=\"pdosSpin('beta',this.checked)\"> "
                 "Show beta</label></div>") if polarized else ""
    pdos_html = _card("Projected densities of states",
                      spin_menu + html_table(pdos, dcols, swatch="color", row_classes=classes, table_id="t_pdos"),
                      "Band center F is the energy of the center of the band (the bc<n>F.dat files of the Jmol scripts); "
                      "F0 is the same energy counted from the Fermi level (bc<n>F-EF.dat). The valence band is the part of "
                      "the window below the Fermi level; the conduction band is the part above it, up to the upper "
                      "limit of the energy window of LOBSTER, so its center and width depend on that limit. The "
                      "valence electrons are integrated up to the Fermi level plus the smearing.")

    # -- fragments (shown under the atoms)
    if run.fragment_charges is not None:
        fr = run.fragment_charges
        fcols = [Col("set", "Set", text=True), Col("comment", "Definition", text=True),
                 Col("n_atoms", "Atoms", "", "{:.0f}"),
                 Col("n_electrons", "Electrons", "e", "{:.2f}", group="Up to E_F"),
                 Col("charge", "Charge", "e", "{:+.2f}", "div", 1.0, group="Up to E_F"),
                 Col("n_electrons_smearing", "Electrons", "e", "{:.2f}", group="Up to E_F + smearing"),
                 Col("charge_smearing", "Charge", "e", "{:+.2f}", "div", 1.0, group="Up to E_F + smearing"),
                 Col("n_electrons_lobster", "Electrons", "e", "{:.2f}", group="LOBSTER"),
                 Col("charge_lobster", "Charge", "e", "{:+.2f}", "div", 1.0, group="LOBSTER")]
        if polarized:
            fcols += [Col("magmom", "Up to E_F", "muB", "{:+.2f}", "div", group="Magnetic moment"),
                      Col("magmom_smearing", "With smearing", "muB", "{:+.2f}", "div", group="Magnetic moment")]
        pdos_html += _card("Fragments", html_table(fr.astype({"set": str}), fcols, table_id="t_frag"),
                           "Sums over the pDOS sets of each fragment defined in the control file (pdosadd lines). "
                           "Which limit is the closest to the populations of LOBSTER depends on the system: the smearing "
                           "recovers the tails of the levels near the Fermi level, and adds too much when the "
                           "density of states is high there.")

    # -- bonding between the fragments (shown under the bonds)
    fragment_bonds_html = ""
    if getattr(run, "fragment_bonds", None) is not None:
        fb = run.fragment_bonds.copy()
        fb["pair"] = [a if a == b else f"{a} - {b}" for a, b in zip(fb["a"], fb["b"])]
        fb["kind"] = ["intra" if a == b else "inter" for a, b in zip(fb["a"], fb["b"])]
        fbcols = [Col("pair", "Fragments", text=True), Col("kind", "Kind", text=True),
                  Col("n_pairs", "Pairs", "", "{:.0f}"),
                  Col("neg_icohp", "-ICOHP", "eV", "{:.3f}", "seq", group="Bonding"),
                  Col("icobi", "ICOBI", "bond order", "{:.3f}", "seq", group="Bonding")]
        fb_tot = {"pair": "Total", "n_pairs": "%d" % fb["n_pairs"].sum(), "neg_icohp": "%.3f" % fb["neg_icohp"].sum(),
                  "icobi": "%.3f" % fb["icobi"].sum()}
        fragment_bonds_html = _card(
            "Bonding between fragments", html_table(fb, fbcols, fb_tot, table_id="t_fragbonds"),
            "Sums over the pairs of the cohpGenerator lines, assigned to the fragments of the pdosadd lines that hold "
            "their atoms; a pair is counted once. -ICOHP is positive for a bonding contact. A fragment with itself is "
            "its internal bonding (intra); between two fragments it is inter. Atoms that are in no fragment form the fragment other. "
            "The Total sums the pairs of the cohpGenerator lines: the total ICOBI is the sum of the bond orders of these "
            "contacts only, not the number of bonds of the system.")

    # -- figure and Jmol
    if plot_code is None:
        plot_code = build_plot_code(run)
    figure_html = _figure_tab(_figure_svg(run, png=True), plot_code)
    if jmol_items is None:
        jmol_items = sl.write_jmol_script_files(run, run.lobster_dir)
    if reaction is not None:      # what happened in the product with respect to the reactants comes first
        jmol_items = list(reaction["jmol_items"]) + list(jmol_items)
    mo_items = list(mo_items or [])
    jmol_html = _jmol_tab(list(jmol_items) + mo_items)
    mo_html = ""
    if getattr(run, "mos", None) is not None or mo_error:
        mo_html = _mo_tab(run, mo_threshold, mo_error, mo_items)
    text_html = _card("Terminal report", _pre(text_report, "p_text", copy=True),
                      "The same text as the --t output, with the timings.")

    tabs = list(lead_tabs or []) + [
        ("summary", "Summary", summary), ("atoms", "Atoms", atoms_html), ("bonds", "Bonds", bonds_html + fragment_bonds_html + pairs_html),
        ("pdos", "pDOS", pdos_html), ("figure", "Figure", figure_html),
    ] + ([("mo", "MO", mo_html)] if mo_html else []) + [
        ("jmol", "Jmol", jmol_html), ("text", "Text report", text_html), ("help", "Help", _help_tab()),
        ("about", "About", _about_tab()),
    ] + list(extra_tabs or [])
    chips = [("%d atoms" % run.structure.n_atoms, ""), (formula, ""), ("spin polarized" if polarized else "closed shell", "")]
    if run.mid_gap is not None:
        chips.append(("mid-gap integration", "warn"))
    chips += list(extra_chips or [])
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
        df = build_mo_table(mos, ik, threshold=min_thr).sort_values("energy", ascending=False, kind="stable")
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
                + "<th class='n'>E / eV</th><th class='n'>Occupation</th><th class='n' title='MO norm: coefficients x overlap matrix x coefficients (1 when normalized)'>c<sup>T</sup>&middot;S&middot;c</th>"
                + ("<th class='t'>Show</th>" if jmol_items else "") + "<th class='t'>Main AO components</th></tr>")
        kx, ky, kz, w = mos.kpoints[ik]
        table = ("<div class='tablewrap' id='tw_mo%d'><table id='t_mo%d'><thead>%s</thead><tbody>%s</tbody></table></div>" % (ik, ik, head, "".join(rows))
                 + "<input class='filter' style='margin:10px 0 0' placeholder='Filter, e.g. O3 or 2p_z...' oninput=\"filterRows(this,'t_mo%d')\">" % ik)
        title = "k-point %d at (%.3f, %.3f, %.3f), weight %.2f" % (ik + 1, kx, ky, kz, w)
        cards.append("<div class='mok' id='mok_%d'%s>%s</div>" % (
            ik, "" if ik == 0 else " style='display:none'",
            _card(title, table, "Highest energy first, the most stable orbitals at the bottom. The dashed line is the Fermi level. Energies are the ones of VASP. Source of the eigenvalues: "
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
    return warn + "".join(cards) + summary + slider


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

    #: Source of the function that names the artists of a figure (``gid``) so that the page can hide a
    #: curve, its fill and its legend entry together. Run by the page builder and by the preview process.
    _TAG_SRC = (
        "import re\n"
        "def selectlobster_tag_figure(fig):\n"
        "    from matplotlib.lines import Line2D\n"
        "    from matplotlib.collections import PolyCollection\n"
        "    from matplotlib.patches import Patch\n"
        "    slug = lambda t: re.sub(r'[^0-9A-Za-z]+', '_', str(t)).strip('_') or 'x'\n"
        "    def unique_keys():\n"
        "        seen = {}\n"
        "        def key(label):\n"
        "            s = slug(label); n = seen.get(s, 0); seen[s] = n + 1\n"
        "            return s if n == 0 else '%s_%d' % (s, n + 1)\n"
        "        return key\n"
        "    counts = {}\n"
        "    def put(art, key, prefix='k_'):\n"
        "        n = counts.get((prefix, key), 0); counts[(prefix, key)] = n + 1\n"
        "        art.set_gid('%s%s__%d' % (prefix, key, n))\n"
        "    def children(ax):\n"
        "        kids = getattr(ax, '_children', None)\n"
        "        return list(kids) if kids is not None else list(ax.lines) + list(ax.collections) + list(ax.patches)\n"
        "    def is_curve(a):\n"
        "        return isinstance(a, Line2D) and len(a.get_xdata()) >= 3\n"
        "    def is_hline(a):\n"
        "        if not isinstance(a, Line2D):\n"
        "            return False\n"
        "        x, y = a.get_xdata(), a.get_ydata()\n"
        "        return len(y) == 2 and y[0] == y[1] and x[0] != x[1]\n"
        "    def named(a):\n"
        "        lab = a.get_label()\n"
        "        return lab and not lab.startswith('_')\n"
        "    def span_key(a):\n"
        "        try:\n"
        "            if hasattr(a, 'get_height'):\n"
        "                return (round(float(a.get_y()), 6), round(float(a.get_height()), 6))\n"
        "            ys = [float(p[1]) for p in a.get_xy()]\n"
        "            return (round(min(ys), 6), round(max(ys) - min(ys), 6))\n"
        "        except Exception:\n"
        "            return None\n"
        "    spans = {}\n"
        "    refs = []\n"
        "    for ax in fig.axes:\n"
        "        kids = [a for a in children(ax) if a.axes is ax]\n"
        "        curves = [a for a in kids if is_curve(a)]\n"
        "        if curves and all(named(a) for a in curves):\n"
        "            uk = unique_keys()\n"
        "            refs.append([uk(a.get_label()) for a in curves])\n"
        "    hlines = {}\n"
        "    for ax in fig.axes:\n"
        "        kids = [a for a in children(ax) if a.axes is ax]\n"
        "        curves = [a for a in kids if is_curve(a)]\n"
        "        same = [r for r in refs if len(r) == len(curves)]\n"
        "        ref_keys = same[0] if same else []\n"
        "        borrow = bool(curves) and not all(named(a) for a in curves) and bool(same)\n"
        "        uk = unique_keys()\n"
        "        for i, a in enumerate(kids):\n"
        "            if is_curve(a):\n"
        "                j = curves.index(a)\n"
        "                key = ref_keys[j] if borrow else (uk(a.get_label()) if named(a) else None)\n"
        "                if key is None:\n"
        "                    continue\n"
        "                put(a, key)\n"
        "                if i > 0 and isinstance(kids[i - 1], PolyCollection):\n"
        "                    put(kids[i - 1], key)\n"
        "                    if i > 1 and isinstance(kids[i - 2], PolyCollection):\n"
        "                        put(kids[i - 2], key)\n"
        "            elif is_hline(a) and named(a):\n"
        "                key = uk(a.get_label()); put(a, key); hlines[round(float(a.get_ydata()[0]), 6)] = key\n"
        "            elif isinstance(a, Patch) and named(a):\n"
        "                key = uk(a.get_label()); put(a, key); spans[span_key(a)] = key\n"
        "    for ax in fig.axes:\n"
        "        for a in children(ax):\n"
        "            if a.axes is ax and is_hline(a) and not named(a) and a.get_gid() is None:\n"
        "                key = hlines.get(round(float(a.get_ydata()[0]), 6))\n"
        "                if key:\n"
        "                    put(a, key)\n"
        "            elif a.axes is ax and isinstance(a, Patch) and not named(a) and a.get_gid() is None:\n"
        "                key = spans.get(span_key(a))\n"
        "                if key:\n"
        "                    put(a, key)\n"
        "        leg = ax.get_legend()\n"
        "        if leg is None:\n"
        "            continue\n"
        "        handles = getattr(leg, 'legend_handles', None) or getattr(leg, 'legendHandles', [])\n"
        "        uk = unique_keys()\n"
        "        for h, t in zip(handles, leg.get_texts()):\n"
        "            key = uk(t.get_text()); put(h, key, 'leg_'); put(t, key, 'leg_')\n"
    )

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
        "fig = plt.gcf()\n"
        "try:\n"
        "    selectlobster_tag_figure(fig)\n"
        "except Exception:\n"
        "    pass\n"
        "_save(fig, sys.argv[2], format='svg')\n"
    )

    def __init__(self, config: dict) -> None:
        self._cfg = dict(config)
        self._dir = Path(self._cfg.get("workdir", "."))
        self._lazy: dict = {}

    def split_heavy(self, html: str, limit: int = 1_000_000) -> str:
        """Take the biggest tabs out of a page that Qt WebEngine could not show.

        An html string above about 2 MB gives a blank window. The tabs removed here
        are sent by `get_tab` when the user opens them.
        """
        sections = {m.group(1): m for m in re.finditer(r"<section class='tab' id='tab_(\w+)'>(.*?)</section>",
                                                       html, flags=re.S)}
        size = len(html)
        for name in sorted(sections, key=lambda k: len(sections[k].group(2)), reverse=True):
            if size <= limit or name == "summary":
                break
            body = sections[name].group(2)
            self._lazy[name] = body
            size -= len(body)
            html = html.replace(sections[name].group(0),
                                "<section class='tab' id='tab_%s' data-lazy='1'>Loading...</section>" % name, 1)
        return html

    def get_tab(self, name: str) -> str:
        """Html of a tab taken out by `split_heavy`."""
        return self._lazy.get(re.sub(r"\W", "", str(name)), "")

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
    @staticmethod
    def _clean_svg(text: str) -> str:
        """The ``<svg>`` element only, with the coordinates rounded to two decimals (a lighter page)."""
        import re

        start = text.find("<svg")
        if start > 0:
            text = text[start:]
        return re.sub(r"(\d+\.\d{2})\d+", r"\1", text)

    def render_figure(self, code: str, dpi: int = 150) -> dict:
        """Run the plot code (without writing its SVG) and return the figure as SVG text.

        The curves, fills and legend entries carry ids (see ``_TAG_SRC``) so that the page can hide
        them with a click on the legend.
        """
        script = self._dir / ".selectlobster_preview.py"
        png = self._dir / ".selectlobster_preview.svg"
        try:
            script.write_text(code, encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-c", self._TAG_SRC + self._PREVIEW, str(script), str(png), str(int(dpi))],
                cwd=str(self._dir), env=self._python_env(MPLBACKEND="Agg"),
                capture_output=True, text=True, timeout=300,
            )
            if proc.returncode != 0 or not png.exists():
                return {"ok": False, "error": self._tail(proc.stderr)}
            return {"ok": True, "svg": self._clean_svg(png.read_text(encoding="utf-8", errors="replace"))}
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

    @classmethod
    def _with_hidden(cls, code: str, hidden: list | None) -> str:
        """The plot code with a block that hides the curves unselected in the window.

        The block names the hidden legend entries (``HIDDEN``), tags the artists like the window does
        and makes them invisible before the figure is written. It goes before the ``savefig`` of the
        SVG, or at the end when that line is not there any more. Without hidden entries the code is
        returned as it is.
        """
        import re

        keys = [str(k) for k in (hidden or []) if re.fullmatch(r"\w+", str(k))]
        if not keys:
            return code
        block = (
            "# --- curves hidden with the legend of the window (Select all / Unselect all) ---\n"
            "HIDDEN = %r\n" % (keys,)
            + cls._TAG_SRC
            + "import matplotlib.pyplot as _plt\n"
            "_fig = _plt.gcf()\n"
            "selectlobster_tag_figure(_fig)\n"
            "for _art in _fig.findobj():\n"
            "    _m = re.match(r'(?:k|leg)_(.+)__[0-9]+$', _art.get_gid() or '')\n"
            "    if _m and _m.group(1) in HIDDEN:\n"
            "        _art.set_visible(False)\n"
        )
        marker = 'fig.savefig(Path(__file__).with_suffix(".svg"))'
        if marker in code:
            return code.replace(marker, block + marker, 1)
        return (code.rstrip("\n") + "\n\n" + block
                + "import pathlib\n_fig.savefig(pathlib.Path(__file__).with_suffix('.svg'))\n")

    def save_figure(self, code: str, hidden: list | None = None) -> dict:
        """Write the plot code (the previous version goes to ``.bak``) and run it to write the SVG."""
        code = self._with_hidden(code, hidden)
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
                 "/Applications/Jmol*/Contents", str(home / "Applications" / "Jmol*" / "Contents"),
                 "C:/Program Files/Jmol*", "C:/Program Files (x86)/Jmol*", "C:/jmol*"]
        # a macOS application is a folder: the jar is in Contents/Resources (or Java)
        subfolders = ("", "Resources", "Resources/Java", "Java", "MacOS")
        for root in roots:
            for folder in glob.glob(root) if root else []:
                for sub in subfolders:
                    for jar in ("Jmol.jar", "jmol.jar"):
                        candidate = Path(folder) / sub / jar
                        if candidate.exists():
                            return from_path(str(candidate))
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
        chosen = None
        # The dialog of the desktop (kdialog, zenity) is tried first: the one of
        # pywebview can hang under Qt, especially on Wayland.
        for tool in (["kdialog", "--getopenfilename", str(Path.home()), "Jmol program (jmol jmol.sh jmol.bat Jmol.jar)|*"],
                     ["zenity", "--file-selection", "--title=Locate Jmol (jmol.sh, jmol.bat or Jmol.jar)"]):
            if shutil.which(tool[0]) is None:
                continue
            try:
                proc = subprocess.run(tool, capture_output=True, text=True, timeout=600)
            except (OSError, subprocess.TimeoutExpired):
                continue
            path = proc.stdout.strip()
            if proc.returncode == 0 and path:
                chosen = [path]
            elif proc.returncode in (1, 255):  # cancelled
                return self.jmol_status()
            if chosen:
                break
        if chosen is None:
            try:
                import webview

                dialog = webview.FileDialog.OPEN if hasattr(webview, "FileDialog") else webview.OPEN_DIALOG
                chosen = webview.windows[0].create_file_dialog(dialog)
            except Exception as exc:  # no dialog backend
                return {"found": False, "text": "The file dialog is not available: %s. Write the path of Jmol in "
                                                "~/.selectlobster_jmol or set SELECTLOBSTER_JMOL." % exc}
        if chosen:
            try:
                (Path.home() / ".selectlobster_jmol").write_text(str(chosen[0]) + "\n", encoding="utf-8")
            except OSError as exc:
                return {"found": False, "text": "The choice could not be saved: %s" % exc}
        return self.jmol_status()

    @staticmethod
    def _exit_when_closed(force: bool) -> None:
        """End the window process once the windows are gone.

        After ``destroy()`` from the API thread the Qt loop may keep running, and
        the terminal then stays busy. This runs in the window process only, so
        exiting there never touches selectlobster itself.
        """
        import os
        import threading

        import webview

        def check() -> None:
            if force or not webview.windows:
                os._exit(0)

        timer = threading.Timer(1.0, check)
        timer.daemon = True
        timer.start()

    def close_window(self) -> dict:
        """Close the window that has the focus (Ctrl+W); the last one ends the program."""
        import webview

        window = None
        try:
            window = webview.active_window()
        except Exception:
            pass
        targets = [window] if window is not None else list(webview.windows)
        for w in targets:
            w.destroy()
        self._exit_when_closed(force=False)
        return {"ok": True}

    def quit_all(self) -> dict:
        """Close every window and end the window process (Ctrl+Q)."""
        import webview

        for w in list(webview.windows):
            w.destroy()
        self._exit_when_closed(force=True)
        return {"ok": True}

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

    def load_diff_in_jmol(self, name: str) -> dict:
        """Start Jmol on one of the ``.spt`` scripts of the ``diff`` folder (Diff tab)."""
        if name not in self._cfg.get("diff_files", []):
            return {"ok": False, "error": "Unknown script: %s" % name}
        return self._start_jmol(name, self._cfg.get("diff_dir"))

    def _start_jmol(self, name: str, folder: "str | None" = None) -> dict:
        """Run Jmol on the script `name` of the LOBSTER folder (the part shared by the buttons).

        `folder` is another folder that holds the script, its structure and its data (``diff``)."""
        cmd, info = self._jmol_command()
        if cmd is None:
            return {"ok": False, "error": info}
        work = Path(folder) if folder else self._dir
        try:
            text = (work / name).read_text(encoding="utf-8")
            first = re.search(r'load\s*\(?\s*"([^"]+)"', text)  # the structure, relative to the LOBSTER folder
            structure = first.group(1) if first else None
            if structure is not None and not (work / structure).is_file():
                return {"ok": False, "error": "The structure file %s does not exist in %s. Jmol was not started."
                        % (structure, work)}
            log_path = Path(tempfile.mkdtemp(prefix="selectlobster_jmol_")) / "jmol.log"
            # Jmol is started in the LOBSTER folder, and the script keeps its relative file names.
            # The structure is also given on the command line, so that it is shown even if the script fails.
            # The script goes through -j (a command), not -s: a launcher that already has its own -s
            # (a startup script of the user) would otherwise ignore ours.
            args = cmd + (["./" + structure] if structure is not None else []) + ["-j", "script ./" + name]
            with open(log_path, "w") as log:
                proc = subprocess.Popen(args, cwd=str(work), stdin=subprocess.DEVNULL,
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
        "try:  # window size from SELECTLOBSTER_WINDOW, e.g. 1500x1200\n"
        "    win_w, win_h = (int(v) for v in os.environ.get('SELECTLOBSTER_WINDOW', '1500x1200').lower().split('x'))\n"
        "except ValueError:\n"
        "    win_w, win_h = 1500, 1200\n"
        "for i, w in enumerate(cfg['windows']):\n"
        "    api = WindowApi(cfg)\n"
        "    html = api.split_heavy(Path(w['path']).read_text(encoding='utf-8'))\n"
        "    webview.create_window(w['title'], html=html,\n"
        "                          js_api=api, width=win_w, height=win_h, min_size=(720, 480))\n"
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
        return head + ("\n\ncfg = json.load(open(sys.argv[1], encoding='utf-8'))\n"
                       "for w in cfg['windows']:\n"
                       "    webview.create_window(w['title'], url=w['path'], width=1500, height=1200)\n"
                       "webview.start()\n")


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
        # The messages go to a file, not to a pipe: the helper processes of Qt WebEngine
        # inherit stderr and can outlive the window, and a pipe would keep the terminal
        # busy until they are gone.
        err_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
        try:
            code = subprocess.run(cmd, stderr=err_file, env=env).returncode
        finally:
            try:
                os.unlink(cfg_path)
            except OSError:
                pass
        err_file.seek(0)
        proc = subprocess.CompletedProcess(cmd, code, stdout="", stderr=err_file.read())
        err_file.close()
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
