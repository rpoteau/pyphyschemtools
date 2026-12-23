# LOBSTER post-processing: selectlobster

```{image} selectlobster_logo.svg
:alt: selectLOBSTER logo
:width: 45%
```

**`select_lobster.py` module and `selectlobster` command**

`selectlobster` reads the output of [LOBSTER](https://schmeling.ac.rwth-aachen.de/cohp/) and turns it into the numbers and figures one actually needs: integrated COHP of chosen bonds, projected densities of states (pDOS) of chosen atoms and orbitals, band centers and widths, atomic charges, magnetic moments, and molecular orbitals that Jmol can display. It is the Python successor of the Fortran tool `selectLOBSTER`, with the same control file, and works both in a Jupyter notebook and from a terminal.

* [Installation](#installation)
* [Quick start](#quick-start)
* [1. Principle](#principle)
* [2. Input files](#input-files)
* [3. The control file](#control-file)
* [4. Command line](#command-line)
* [5. Output files](#outputs)
* [6. Recipes](#recipes)
* [7. Using selectlobster in a Jupyter notebook](#python-api)
* [8. Limitations](#limitations)
* [References](#references)
* [API reference](#api)

---

<a id="installation"></a>
## Installation

`selectlobster` is part of the Python package `pyphyschemtools`, so installing the package installs the command. The steps are the same on Linux, macOS and Windows, apart from the way a virtual environment is activated. Python 3.11 is the version used for the development; a recent Python 3 should do.

**1. Check that Python is there.** Open a terminal (Terminal on Linux and macOS, PowerShell on Windows) and type `python3 --version` (on Windows, `py --version`). If the command is not found, install Python from [python.org](https://www.python.org/downloads/) (on Windows, tick "Add python.exe to PATH" in the installer) or through your system package manager.

**2. Create a virtual environment.** It is a private folder with its own Python and its own packages, so that `pyphyschemtools` and its dependencies do not disturb anything else, and so that you can delete it and start again if something goes wrong. It is made once; the name `lobster` and the place are your choice.

| System | Create it (once) | Activate it (each new terminal) |
|---|---|---|
| Linux, macOS | `python3 -m venv ~/venvs/lobster` | `source ~/venvs/lobster/bin/activate` |
| Windows, PowerShell | `py -m venv $HOME\venvs\lobster` | `$HOME\venvs\lobster\Scripts\Activate.ps1` |
| Windows, cmd.exe | `py -m venv %USERPROFILE%\venvs\lobster` | `%USERPROFILE%\venvs\lobster\Scripts\activate.bat` |

Once the environment is active, the prompt starts with `(lobster)`. On Windows, if PowerShell refuses to run the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use cmd.exe. With conda or mamba, `conda create -n lobster python=3.11` then `conda activate lobster` does the same job.

**3. Install the package**, with the environment active:

```bash
python -m pip install --upgrade pip
python -m pip install pyphyschemtools
```

If `pyphyschemtools` is already installed in that environment, update it instead, which brings the latest `selectlobster`:

```bash
python -m pip install --upgrade pyphyschemtools
```

**4. Check it.**

```bash
selectlobster --help
```

The window of the report uses `pywebview`, which `pyphyschemtools` installs. On Windows and macOS it uses the web engine of the system and nothing more is needed. On Linux a backend is needed, for instance `python -m pip install "pywebview[qt]"`; see [section 4](#command-line) for the cases where the window does not open. On a machine without a screen, for instance a cluster seen through SSH, the report is printed in the terminal instead.

**5. Use it.** Each time, activate the environment, go to the folder of a LOBSTER calculation and type `selectlobster`, see the [Quick start](#quick-start). To leave the environment, type `deactivate`. To remove everything, delete the folder of the environment.

---

<a id="quick-start"></a>
## Quick start

Go to the folder that contains the LOBSTER output files, the structure file and a control file named `selectLOBSTER.in`, then run:

```bash
selectlobster
```

In a Jupyter notebook the same analysis is two lines, see [section 7](#python-api):

```python
from pyphyschemtools.select_lobster import main
main(["-d", "my_lobster_folder"])
```

A minimal `selectLOBSTER.in` asks for the 4d pDOS of the 13 ruthenium atoms of a cluster and for the Ru-Ru COHP:

```text
pdos from 1 to 13 OA 5 4d_xy 4d_x^2-y^2 4d_yz 4d_xz 4d_z^2 color #d62728 legend "Ru 4d"
cohpGenerator from 2.3 to 3.6 type Ru type Ru color #d62728 legend "Ru-Ru"
GAUSSIAN 0.1
Zeff Ru 14.0
```

The report is printed in the terminal. Add `-l` to also save it in a log file and `-p` to get interactive and publication-ready figures:

```bash
selectlobster -l -p
```

The figure `pdos_cohp.svg` of this run has the COHP of the selected bonds on the left and the pDOS on the right, on the same energy axis. This one comes from the control file below, in which the pDOS sets have no `color`: they take the colors of their elements (Ru teal, C grey, O red, H grey) from the Jmol table, see [3.7](#pdoscolors), while the COHP colors are chosen by the user, since a bond is not an element.

```{image} selectlobster_figure.png
:alt: COHP and pDOS of a ruthenium cluster with ethanoate and hydride
:width: 70%
:align: center
```

```text
PDOSCOLORS jmol translucency 50
pdos from 1 to 13 OA 5 4d_xy 4d_x^2-y^2 4d_yz 4d_xz 4d_z^2 legend "Ru 4d" plotC plotW
pdos from 14 to 15 OA 3 2p_x 2p_y 2p_z legend "C 2p"
pdos from 16 to 17 OA 3 2p_x 2p_y 2p_z legend "O 2p"
pdos list 1 21 OA 1 1s legend "H hydride"
GAUSSIAN auto
EMIN -16
EMAX 3
cohpGenerator from 2.3 to 3.6 type Ru type Ru color #d62728 legend "Ru-Ru"
cohpGenerator from 1.7 to 2.7 type Ru type O color #ff7f0e legend "Ru-O"
cohpGenerator from 0.9 to 1.4 type O type C color #2ca02c legend "C-O"
Zeff H 1.0
Zeff C 4.0
Zeff O 6.0
Zeff Ru 14.0
```

<div class="rqE">

`selectlobster` looks for `selectLOBSTER.in` first in the **current directory** and only then in the folder given with `-d`. A forgotten control file of another system in the current directory therefore takes precedence. Run it from the data folder, or pass the file explicitly with `-c`.

</div>

<a id="ai-guide"></a>
### Writing the control file with an AI assistant

A general-purpose assistant (Claude, ChatGPT, DeepSeek or another) can write `selectLOBSTER.in` for you. It writes a correct file only if it has the right material and if it asks you what you want to learn instead of guessing. Start the conversation by pasting this section and [section 3](#control-file), then give it the files below.

**What to give it.**

| File | Why the assistant needs it |
|---|---|
| `CONTCAR` | the elements and the numbering of the atoms: the control file counts the atoms from 1, in the order of this file |
| `lobsterin` and `lobsterout` | the basis functions, hence the orbitals that exist (`5s`, `4p_x`, `4d_xy`, `2p_z`...), and the Gaussian smearing |
| the first 40 lines of `ICOHPLIST.lobster` | the pairs and the distances that LOBSTER computed: a `cohpGenerator from r1 to r2` window can only select these pairs |
| `OUTCAR` | the valence electron count of each element (the `ZVAL` line, in the order of the species of the structure file), for the `Zeff` lines |
| `CoreSurfaceAtoms.dat` | only if you want `core` and `surface` selections |

**What you tell it.** The assistant cannot guess these choices, and a good one asks for them: which atoms or groups of atoms (a metal core, an adsorbate, a ligand), which bonds to analyse, which orbitals for each pDOS (the d orbitals of a metal, the 2p orbitals of the ligand atoms), whether the calculation is spin polarized, which energy window the figure needs (`EMIN`, `EMAX`), and whether the product of a reaction is to be compared with its reactants (it then also writes `lobster-reaction.in`, see [6.7](#recipe-reaction)).

**Rules to give it.** Paste these lines too, they prevent the usual mistakes:

```text
- Use only the directives of section 3.1 of the documentation: pdos, pdosadd, cohpGenerator, cohpBetween,
  GAUSSIAN, Zeff, EMIN, EMAX, PDOSCOLORS. Never invent a keyword; an unknown token is only a warning.
- One directive per line. Everything after "!" is a comment. Keywords are not case sensitive.
- Atoms are numbered from 1 as in CONTCAR. "from i to j" is a contiguous range, "list N i1 ... iN" gives N atoms.
- pdos: "OA n" is followed by exactly n orbital names that exist in lobsterin (4d_xy, 4d_x^2-y^2, 2p_x...).
- pdosadd i j k adds the sets i, j, k, numbered 1, 2, 3... in the order of the pdos lines; it comes after them.
- cohpGenerator: type A type B, with a distance window in angstrom that contains the bonds of ICOHPLIST.lobster
  and nothing else. One line per kind of bond, with a legend and a color that you choose.
- pDOS colors are those of the elements (PDOSCOLORS jmol) unless a set has its own "color"; COHP lines have no
  automatic color, give each one a color.
- Zeff: one line per element, the number of valence electrons of the pseudopotential (ZVAL of OUTCAR).
- Write no directive for what needs none: the band center, the width and the electron count are printed for
  every pDOS set; plotC and plotW only add curves to the figure.
- After writing the file, give the command that checks it: selectlobster --t
```

**Check what it wrote.** Run `selectlobster --t`: a misspelled keyword, an atom number outside the structure or an orbital that is not in the basis is reported with the line of the control file. Then read the table of the pDOS sets in the report: the number of atoms of each set must be the one you meant.

**Examples to show it.** The minimal file and the file of the figure above, the fragments of [3.4](#pdosadd) and the core and surface selections of [6.1](#recipe-np).

---

<a id="principle"></a>
## 1. Principle

### 1.1 What LOBSTER provides

A plane-wave calculation, here with VASP, gives delocalized wavefunctions. LOBSTER projects them onto a local basis of Slater-type orbitals, which restores chemical language: atom and orbital resolved densities of states, crystal orbital Hamilton populations (COHP), Mulliken and Löwdin charges. The method and its successive versions are described in references [2] to [6]. Applications to ruthenium and supported nanoparticles, from the group of the author of the tool, are given in reference [10(a-d)].

The projected COHP of an orbital pair $\mu\nu$ weights the density of states by the Hamiltonian matrix element,

$$\mathrm{pCOHP}_{\mu\nu}(E) = H_{\mu\nu} \sum_{j,\mathbf{k}} w_{\mathbf{k}}\, \mathrm{Re}\left(c^{*}_{\mu,j\mathbf{k}}\, c_{\nu,j\mathbf{k}}\right)\, \delta\left(\varepsilon_{j}(\mathbf{k}) - E\right)$$

where $c_{\mu,j\mathbf{k}}$ are the LCAO coefficients and $w_{\mathbf{k}}$ the k-point weights. LOBSTER writes the COHP so that negative values indicate bonding and positive values antibonding contributions, and the energy axis is shifted so that the Fermi level lies at 0 eV. The energy integral up to the Fermi level, ICOHP, is a measure of bond strength. The original COHP idea is due to Dronskowski and Blöchl [1].

### 1.2 How LOBSTER projects the plane waves

Everything that `selectlobster` reads starts with one step of LOBSTER: the projection of the Kohn-Sham states onto atomic orbitals. The method is described in references [3] and [4]; this section gives its principle.

**1. The states of the plane-wave code.** For each spin, k-point $\mathbf{k}$ and band $j$, VASP gives a PAW wavefunction $|\psi_{j\mathbf{k}}\rangle$ and its eigenvalue $\varepsilon_{j}(\mathbf{k})$. These states are Bloch functions spread over the whole cell, with no notion of atom or bond.

**2. A local basis.** LOBSTER builds, on each atom, a small set of Slater-type orbitals $\varphi_{\mu}$, for instance 5s and 4d for ruthenium, and from them the Bloch sums $|\varphi_{\mu}(\mathbf{k})\rangle = \sum_{\mathbf{T}} e^{i\mathbf{k}\cdot\mathbf{T}}\,|\varphi_{\mu}(\mathbf{T})\rangle$ over the translations $\mathbf{T}$ of the lattice. The basis is minimal: it is chosen with `basisFunctions` or recommended by LOBSTER from the valence configuration of the PAW dataset. The radial parts are not generic Slater functions. The sets offered by the `basisSet` keyword are `bunge`, `koga` and `pbeVaspFit2015`, the last one being the set of Koga et al. completed by functions that S. Maintz fitted to atomic VASP wavefunctions obtained with the PBE functional, so that the minimal basis reproduces the plane-wave states of the code as closely as possible [4]. A basis of your own can be given with `customSTOforAtom`. The Slater functions of different atoms overlap, so the basis is not orthogonal, with the overlap matrix $S_{\mu\nu}(\mathbf{k})$.

**3. The projection.** The coefficients are the overlaps of the local basis with the PAW states, evaluated with the PAW partial waves and projectors, so that the all-electron wavefunction is the one that is projected:

$$c_{\mu,j\mathbf{k}} = \langle \varphi_{\mu}(\mathbf{k}) | \psi_{j\mathbf{k}} \rangle$$

Each band becomes a linear combination of atomic orbitals, hence the name LCAO coefficients.

**4. The charge spilling.** A minimal basis cannot describe the whole of a plane-wave state. The part of the norm of $\psi_{j\mathbf{k}}$ that the basis does not capture is the spilling, and LOBSTER prints its average over the occupied bands as the absolute charge spilling. It is the first quality indicator of the projection: below 1 % the results are safe, and a large value calls for a better basis.

**5. Orthonormalization.** The projected bands are first re-orthonormalized, and the basis is then orthonormalized with the symmetric scheme of Löwdin, $\tilde{c} = S^{1/2}\,c$. This gives the three coefficient files `coefficientMatrices.lobster` for the raw projection, `coefficientMatricesLSO1.lobster` after the first step and `coefficientMatricesLSO2.lobster` after the second one. The Mulliken populations and the COOP use the non-orthogonal basis. The Löwdin populations, the COHP and the COBI use the orthonormal one, in which the weight of an orbital in a band is simply $|c|^{2}$.

**6. The Hamiltonian.** The Hamiltonian in the local basis is rebuilt from the projected bands, $H_{\mu\nu}(\mathbf{k}) = \sum_{j} c^{*}_{\mu,j\mathbf{k}}\,\varepsilon_{j}(\mathbf{k})\,c_{\nu,j\mathbf{k}}$. The equation system can be solved only if there are at least as many bands as basis functions, which is why `NBANDS` must be set in the VASP run.

**7. The analyses.** From the coefficients, the eigenvalues and $H$, LOBSTER writes the projected density of states, the COOP, the COHP, the COBI, the charges and populations, the valences and the oxidation scores. They are the files read by `selectlobster`.

What this requires from the VASP run: a static calculation that writes the `WAVECAR`, PAW datasets and not ultrasoft ones, the full k-mesh or the one reduced by time reversal only, and enough bands. What it implies for the results: they are those of a chosen basis, which the user has to check through the spilling and the plausibility of the charges.

### 1.3 What selectlobster adds

LOBSTER writes one profile per atom pair and per atom. Real systems, such as a nanoparticle with a ligand shell, contain hundreds of them. `selectlobster` does the bookkeeping:

* it **selects** the interactions by distance and by atom type, with optional core or surface filtering, and sums or averages them;
* it **integrates** the selected COHP and pDOS profiles up to the Fermi level;
* it computes the **band center** and **bandwidth** of any pDOS, per spin channel;
* it **adds** pDOS sets into fragments and counts electrons, charges and magnetic moments per fragment;
* it checks the **numerical convergence** of the energy grid;
* it exports **molecular orbitals** in a format Jmol reads.

### 1.4 Band center and bandwidth

For a pDOS $\rho(E)$ on an energy window $[E_1, E_2]$, the band center is the first moment and the bandwidth the second central moment,

$$\varepsilon_{c} = \frac{\int_{E_1}^{E_2} E\,\rho(E)\,\mathrm{d}E}{\int_{E_1}^{E_2} \rho(E)\,\mathrm{d}E}, \qquad W^{2} = \frac{\int_{E_1}^{E_2} \left(E-\varepsilon_{c}\right)^{2}\rho(E)\,\mathrm{d}E}{\int_{E_1}^{E_2} \rho(E)\,\mathrm{d}E}$$

The bandwidth is therefore printed in eV<sup>2</sup>. The d-band center of a transition metal surface is the descriptor of the d-band model of Hammer and Nørskov, which relates trends in adsorption energies to the position of the d band [7, 8, 9].

The report uses four kinds of values:

| Label | Meaning |
|---|---|
| `BandC_F`, `BandW_F0` | moments computed on the part of the profile up to the Fermi level, that is on the occupied states |
| `BandC_F0` | `BandC_F` with the Fermi level taken as the energy origin |
| `BandC_C0`, `BandW_C0` | the same moments on the conduction band, the empty states of the energy window, with the Fermi level as origin. The band starts at the integration level of the electron count (the Fermi level plus the `GAUSSIAN` offset, never below the Fermi level), so it is disjoint from the occupied states of `BandC_F0` and no state is counted in both. They depend on the upper limit of the window of LOBSTER, and are not printed when the window holds no state above the Fermi level |
| `Custom window` | moments on a window you choose with `SET_EMIN`, `SET_EMAX`, `INT` or `SEARCH4`, see [3.3](#pdos-windows) |

<div class="rqE">

**The choice of the window matters.** The occupied states alone give a center that is lower than the center of the whole d band, because the unoccupied part of the band is left out. In the Ru<sub>13</sub> example below the gap is 0.7 eV for alpha and 1.3 eV for beta. Section [6.2](#recipe-dband) shows how to find the upper limit from which the center is converged, and why it differs between spin channels.

</div>

---

<a id="input-files"></a>
## 2. Input files

| File | Content | Required for |
|---|---|---|
| `DOSCAR.lobster` | pDOS of every atom and orbital; its energy column is also the energy grid of every curve | `pdos`, `pdosadd` |
| `COHPCAR.lobster`, `ICOHPLIST.lobster` | pCOHP profiles and their integrals | `cohpGenerator` |
| `COOPCAR.lobster`, `ICOOPLIST.lobster` | pCOOP profiles and their integrals | option `--coop` |
| `CHARGE.lobster` | Mulliken and Löwdin charges | atomic population table |
| `DensityOfEnergy.lobster` | density of energy of the whole cell | optional, band energy and the DOE curves of the figure, see [6.14](#recipe-doe) |
| `CONTCAR` or `CONTCAR.xyz` | structure, VASP or plain xyz, detected automatically | all analyses |
| `CoreSurfaceAtoms.dat` | list of core and surface atoms | selectors `core` and `surface` |
| `selectLOBSTER.in` | control file | all analyses |

A native VASP structure file needs `pymatgen` or `ase`. The LOBSTER directory can also be given as a `.zip` archive, and the individual files may be gzip-compressed. `CoreSurfaceAtoms.dat` is picked up automatically when it sits in the LOBSTER directory.

For the molecular orbitals, `lobsterin` must contain `writeBasisFunctions`, `printLCAORealSpaceWavefunction` and `writeMatricesToFile`, and VASP's `EIGENVAL` must be present. If it is missing, the eigenvalues and occupations are read from `vasprun.xml` instead. See [6.5](#recipe-mo).

---

<a id="control-file"></a>
## 3. The control file

The control file is the same as for the Fortran tool. One directive per line, keywords are not case sensitive, and everything after a `!` is a comment. Unknown tokens are reported with a warning instead of being silently ignored.

### 3.1 Overview of the directives

| Directive | Purpose |
|---|---|
| `pdos` | pDOS of selected atoms and orbitals |
| `pdosadd` | sum of previously defined pDOS sets, to build a fragment |
| `cohpGenerator` or `cohpBetween` | selection and integration of COHP interactions |
| `GAUSSIAN auto` or `lobster` or `width` | Offset in eV above the integration limit, used for the populations `w. smearing`. `auto` (default when the directive is absent) optimises it so that the integrated pDOS holds the right number of electrons, see 6.13. `lobster` takes the Gaussian width of LOBSTER from `lobsterout` or `lobsterin`, and the program stops with an error when neither is found. A number sets the offset by hand |
| `Zeff symbol value` | number of valence electrons of an element, used to compute charges |
| `PDOSCOLORS palette [translucency t]` | default colors of the pDOS sets, by element, and default translucency of their filled areas, see [3.7](#pdoscolors) |
| `EMIN value`, `EMAX value` | energy range of the plots, in eV on the absolute scale of the report, not relative to the Fermi level. For instance `EMIN -20` hides the semi-core states far below the d band. It sets the energy axis of all the panels of the figure, in the SVG, the HTML and `plot_pdos_cohp.py`, and changes none of the integrals |

### 3.2 `pdos`

```text
pdos [(n)] from i to j  OA n orbital_1 ... orbital_n  [options]
pdos [(n)] list N i1 i2 ... iN  OA n orbital_1 ... orbital_n  [options]
pdos [(n)] surface | core  OA n orbital_1 ... orbital_n  [options]
```

The atoms are selected by an index range, by an explicit list, or by the `surface` and `core` keywords. `OA n` is followed by exactly n orbital names as LOBSTER writes them, for example `4d_xy 4d_x^2-y^2 4d_yz 4d_xz 4d_z^2`. The optional `(n)` label is the set number of the Fortran tool and is not used.

| Option | Effect |
|---|---|
| `color value`, `legend "text"` | style of the curve. Without `color`, the set takes the color of its element, see [3.7](#pdoscolors) |
| `alpha value` | opacity of the filled area, from 0 to 100 (default 50, or the value set by `translucency` in `PDOSCOLORS`) |
| `BC` | accepted for compatibility with the Fortran control files; it changes nothing, because the band center, the width and the electron count are printed for every pDOS set, with or without it (`PLOTC` and `PLOTW` only add the curves to the figure) |
| `plotC`, `plotW` | write the per-atom band center, respectively bandwidth, files used by the Jmol color scripts, and draw the band center as a dashed line, respectively the bandwidth as a shaded band (plus or minus one standard deviation), in the figure. The conduction band is drawn too, with a dotted line and a lighter band |
| `SET_EMIN value`, `SET_EMAX value` | window of the custom band center, see below |
| `INT lower upper` | same, with `EF`, `EMIN` or `EMAX` accepted as values |
| `SEARCH4 n` | upper limit chosen automatically, see below |

<a id="pdos-windows"></a>
### 3.3 Windows for the band center

By default `BandC_F` is computed up to the Fermi level. A set can carry its own window.

* `SET_EMIN` and `SET_EMAX` give the limits in eV, on the same absolute scale as the energies of the report.
* `INT lower upper` gives the limits too, and accepts `EF`, `EMIN` and `EMAX` as symbolic values.
* `SEARCH4 n` sets the upper limit at the energy where the cumulative DOS, counted from the bottom of the window, reaches n states per atom. For a complete d band, `SEARCH4 5.0` is the natural choice, since it does not depend on the system.

As in the Fortran tool, the tokens of a line are applied from left to right and the last one wins. A `SET_EMAX` written after an `INT` replaces the upper limit of that `INT`, and an `INT` replaces any `SET_*` that precedes it.

<a id="pdosadd"></a>
### 3.4 `pdosadd`

```text
pdosadd 1 2 3 color #d62728 legend "Ru13" alpha 30
```

adds the pDOS sets 1, 2 and 3 into one fragment. The report gives for each fragment the electron count, the charge and, for spin-polarized runs, the magnetic moment. When `CHARGE.lobster` is present, the charges are cross-checked against LOBSTER's own Mulliken charges.

The fragments of the `pdosadd` lines are also used for the bonding. The report then has a table `Bonding between fragments`: every pair of atoms of the `cohpGenerator` lines goes to the two fragments that hold its atoms (the atoms that are in no fragment form `other`), and the number of pairs, the -ICOHP in eV and the ICOBI are summed for every couple of fragments; a fragment with itself is its internal bonding (intra), two different fragments give the bonding between them (inter). The Total row sums the pairs, the -ICOHP and the ICOBI of the listed contacts. A pair that two lines select is counted once. The table is in the terminal report and in the Bonds tab. With the fragments `Ru13`, `Ethanoate` and `H*` of an adsorbed acid it gives the bonding of the ethanoate and of the hydrogen with the surface, and the bonding inside the ethanoate.

### 3.5 `cohpGenerator`

```text
cohpGenerator from r1 to r2 type A [core|surface] type B [core|surface]
              [bridging n | boundto El n R]
              [average|noaverage] color value legend "text"
```

All interactions between atoms of type A and type B whose distance lies between r1 and r2, in angstrom, are selected. The two types can be the same.

* Profiles are **not averaged by default**. They are summed over the selected pairs. Add `average` to divide by the number of pairs. `noaverage` is still accepted for compatibility.
* `core` and `surface` restrict an atom type to the corresponding atoms of `CoreSurfaceAtoms.dat`.
* `bridging n` keeps the pairs whose atom of type B has exactly n neighbors of type A within r2. The value n = 1 selects terminal atoms, n = 2 the &mu;<sub>2</sub> bridges, n = 3 the &mu;<sub>3</sub> bridges. See [3.6](#hapticity).
* `boundto El n R` keeps the pairs whose atom of type B has exactly n neighbors of element El within R, and whose atom of type A has none. See [3.6](#hapticity).

For each directive the report gives the ICOHP integrated by `selectlobster` from the profile, labeled `calc`, and the analytic value written by LOBSTER, labeled `read`. The difference between them is a convergence indicator, see [6.4](#recipe-convergence).

<div class="rqE">

COOP is only read and integrated with `--coop`. COHP is the only quantity that is ever plotted.

</div>

<a id="hapticity"></a>
### 3.6 Selecting by hapticity and by environment

A distance window cannot tell a terminal hydride from a bridging one, or a ligand oxygen from an oxide oxygen. Two optional keywords of `cohpGenerator` add a filter on the environment of the atom of the second type. They are mutually exclusive.

```text
cohpGenerator from 1.5 to 2.5 type Ru type H bridging 3
cohpGenerator from 1.7 to 2.7 type Ru type O boundto C 1 1.5
```

* **`bridging n`.** For each atom of the second type, here H, the neighbors of the first type, here Ru, are counted within the upper limit r2 of the window. The pair is kept if this count is exactly n. The first example selects the Ru-H interactions of the &mu;<sub>3</sub> hydrides. Terminal hydrides are `bridging 1`.
* **`boundto El n R`.** The pair is kept if the atom of the second type has exactly n neighbors of element El within R, and if the atom of the first type has no neighbor of element El within R. The second example selects the Ru-O interactions of oxygens bonded to one carbon, which are the carboxylate oxygens, and excludes oxide and hydroxide oxygens.

The neighbors are counted from the Euclidean distances in the structure file, not from the LOBSTER pair list. The periodic images are not considered, which is correct for an isolated nanoparticle and not for a solid. The report prints the selection next to the number of pairs, so an empty selection (0 pairs) is visible at once. It usually means that the cutoff or n is not appropriate, and the counts can be checked in a notebook:

```python
from pyphyschemtools.select_lobster import AtomStructure

st = AtomStructure.from_file("CONTCAR")
n_ru = st.neighbor_counts("H", "Ru", 2.1)       # Ru neighbors of each H, within 2.1 A
hydrides = {i + 1: int(n) for i, n in enumerate(n_ru) if st.symbols[i] == "H"}
```

`neighbor_counts(center, neighbor, r_max)` returns one integer per atom, zero for the atoms that are not of element `center`. Such counts, together with the ICOHP of each selection, are natural geometric descriptors to place next to electronic ones when building a machine-learning model.

<a id="pdoscolors"></a>
### 3.7 Colors of the pDOS sets: `PDOSCOLORS`

```text
PDOSCOLORS [jmol | rasmol | avogadro | default] [translucency t]
```

A pDOS set that has no `color` takes the color of its element, as in a molecular viewer, so that the Ru 4d curve has the color of the Ru atoms in Jmol. The default palette is `jmol`; without the directive, the colors are those of Jmol.

| Palette | Source |
|---|---|
| `jmol` | the element colors of Jmol (CPK, as in `PAL.argbsCpk` of the Jmol source, elements 1 to 109) |
| `rasmol` | the colors of RasMol as listed in Jmol, stronger colors and a light grey carbon; the elements that RasMol does not define (the transition metals among them) take their Jmol color |
| `avogadro` | the colors of Avogadro 2 (`avogadrolibs`), which are the Jmol ones with a few changes for contrast (H, C, N, F) |
| `default` | the color cycle of matplotlib, as before this directive existed |

The rules are the same for every palette.

* A set whose atoms are all of one element takes the color of that element. A set with several elements (a fragment of `pdosadd` with a metal and a ligand, for example) takes a color of the matplotlib cycle.
* The sets are given their colors in the order of the control file, and each color must be easy to tell from all the colors already given (a distance of 20 in CIELAB, the scale on which two colors are clearly different). The first set of an element has its color, the next ones a darker and a lighter shade of it, and when the shades are not enough (Ru 5s, Ru 4p, Ru 4d, then Ru core and Ru surface) the hue is turned by steps of 40 degrees, keeping the family of the element. The same test separates two elements whose colors are close, such as C and H, both grey in the Jmol table: the later one is shaded or tinted. A set that you want in a precise color takes `color`.
* A color that is too pale to be seen on a white page (hydrogen is white in the Jmol table) is darkened.
* A set with its own `color` keeps it, and does not count as a set of its element.
* `translucency t` is a percentage from 0 (opaque) to 100 (invisible). The filled area of every set that has no `alpha` of its own has the opacity 100 - t, so `translucency 60` gives an opacity of 40 %. A set with `alpha` keeps its value. Without `translucency`, the opacity is 50 %.

The COHP and COBI curves are not colored by element, since a bond belongs to two elements: their colors are the `color` of each `cohpGenerator` line, or the matplotlib cycle.

---

<a id="command-line"></a>
## 4. Command line

```text
selectlobster [-d DIR] [-c CONTROL] [-s STRUCTURE] [--core-surface FILE]
              [-l [LOG]] [--t] [--window] [--browser] [-p] [--coop] [--dband-scan] [--convergence]
              [--mo] [--no-mo] [--pmo] [--tmo THRESHOLD] [--mo-file NAME]
              [--diff REACTIONS | REF SYSTEM [SYSTEM ...]] [--reactions FILE]
              [-r [REACTION_FILE]] [--product NAME]
```

| Option | Effect |
|---|---|
| `-d`, `--lobster-dir` | folder or `.zip` archive with the LOBSTER files, default: current directory. When `-d` is not given, a screen is available and the current directory holds no calculation (no `CONTCAR` and `COHPCAR.lobster`), a dialog asks for the folder (tkinter, else zenity or kdialog); a folder without a calculation is refused and the dialog opens again, and Cancel ends the program |
| `-c`, `--control` | control file, default `selectLOBSTER.in` |
| `-s`, `--structure` | structure file, default `CONTCAR` |
| `--core-surface` | core and surface file, default `CoreSurfaceAtoms.dat` when present |
| `-l`, `--log` | also write the report in a log file; with `--diff`, `diff/diff.log` |
| `--t`, `--terminal` | print the report in the terminal, as in the previous versions. This is also what happens when no screen is available or `select_lobster_gui.py` is missing, see [4.1](#window) |
| `--window` | open the window even from a Jupyter notebook, where the terminal report is the default |
| `--browser` | open the pages in the web browser instead of a native window |
| `-p`, `--plots` | write an interactive HTML plot, a combined SVG figure and the editable Python script that draws it |
| `--coop` | read and integrate COOP too |
| `--dband-scan` | band center of every pDOS set as a function of the upper limit, per spin, see [6.2](#recipe-dband) |
| `--convergence` | numerical diagnostics of the energy grid, see [6.4](#recipe-convergence) |
| `--atom-table` | prints the per-atom descriptor table, see 6.8 |
| `--print-wo-smearing` | adds the results computed without the smearing window to the Atomic Descriptors, Fragment Analysis and Magnetic Moment tables and to the integrated pDOS |
| `--gaussian auto\|lobster\|WIDTH` | integration offset of the populations `w. smearing`, overrides the `GAUSSIAN` directive, see 6.13 |
| `--ef-no-mid-gap` | integrates the pDOS up to the Fermi level of VASP, even for a molecule or an insulator, see 6.9 |
| `--mo`, `--no-mo`, `--pmo`, `--tmo`, `--mo-file` | molecular orbitals, see [6.5](#recipe-mo). They are analysed by default when `basisFunctions.lobster`, the coefficient matrices and `EIGENVAL` (or `vasprun.xml`) are in the folder; `--no-mo` switches this off |
| `--outdir NAME` | subfolder of the LOBSTER folder that receives everything `selectlobster` writes (descriptors, Jmol scripts, `CONTCAR.xyz` and `.cif`, figures, report); default `descriptors-gui`, use `.` for the LOBSTER folder itself |
| `--diff`, `--reactions` | compare systems with a reference, see [6.6](#recipe-diff) |
| `-r`, `--reaction [FILE]` | analyse the product of a reaction against its reactants, default file `lobster-reaction.in`, see [6.7](#recipe-reaction) |
| `--product NAME` | with `-r`, only the reactions that give the species NAME |

The window opens at 1500 x 1200 pixels. Another size is set with the environment variable `SELECTLOBSTER_WINDOW`, for example `SELECTLOBSTER_WINDOW=1500x1000 selectlobster ...`. On a Full HD screen (1920 x 1080) the usable height is about 1000 pixels once the title bar and the task bar are removed.

<a id="window"></a>
### 4.1 The report window

By default the report opens in a window, as styled tables, and not in the terminal. The module `select_lobster_gui.py` builds it from the results of the run; nothing is recomputed, and the numbers are those of the terminal report.

| Tab | Content |
|---|---|
| Summary | atoms, electrons, Fermi level, spin, gap and charge spilling, warnings, the LOBSTER settings, the electron count and the timings |
| Atoms | populations, charges, magnetic moments (total and by s, p, d), valence, oxidation score, coordination, -ICOHP, ICOBI and far valence, with colors for the charges and bars for the bond orders; the fragments are in a second table under it |
| Bonds | one row per analysis set (-ICOHP and ICOBI, total and per pair, -ICOHP / ICOBI), then the list of every pair with its distance, -ICOHP and ICOBI, with a filter box |
| pDOS | band center, band width and electrons of each set, per spin. The band center is given twice: F, the energy of the center (the `bc<n>F.dat` files of the Jmol scripts), and F0, the same energy counted from the Fermi level (`bc<n>F-EF.dat`) |
| Figure | the pDOS, COHP and COBI figure, with the energy limits, the code and the save button, see below |
| MO | with the molecular orbitals: a k-point selector, the table of the orbitals and a Jmol button on each row, see below |
| Jmol | one card per script (Mulliken charges, Loewdin charges, band centers of each set with `PLOTC`, oxidation scores, valences, the ICOHP of bonds and atoms, and the Molden file of each k-point), each with its own Copy and Load in Jmol buttons, see below |
| Text report | the terminal report |
| Help | this documentation, with a table of contents and a keyword search |

![The pDOS tab of the report window](selectlobster_window_pdos.png)

The pDOS tab: one row per set, with the color of its curve, the band center, the width and the electrons of the valence band and of the conduction band, then the fragments.

![The Atoms tab of the report window](selectlobster_window_atoms.png)

The Atoms tab: populations, charges, magnetic moments, valence, oxidation score and coordination of each atom, colored by value.

![The Bonds tab of the report window](selectlobster_window_bonds.png)

The Bonds tab: one row per analysis set with the -ICOHP and ICOBI of the pairs, then the list of the pairs.

**Help tab and online documentation.** The Help tab shows this document (`SelectLobster.md`, installed with the package) in the style of the online documentation, with a table of contents and a search box: the words are looked for without regard to case or accents, the sections that contain all of them come first, and the matches are highlighted in the extracts. The code blocks have a Copy button. The button Online documentation, at the top right of the window, opens the page of the documentation on ReadTheDocs in the web browser. Formulas are rendered in the Help tab by a built-in converter (fractions, scripts, Greek letters, sums and integrals, `\mathrm`, `\mathbf`, `\left ... \right`), with no network access; a command it does not know is written with its name. The file is looked for next to the module, then in `docs/source/theoryDocs` of a source checkout; if it is not found, the tab only gives the link.

**Figure tab.** The two fields set the energy limits (`EMIN` and `EMAX`, in eV, empty for the whole range); Update figure redraws the figure with them, and the horizontal scale of each panel is recomputed on the curves inside the window. A click on an entry of the legend hides the matching curve, with its fill, in all the panels, and greys the entry; a second click shows it again. It works for the pDOS and the COHP/COBI profiles, the band centers, the bandwidths and the Fermi level. The choice is kept when the figure is redrawn. One toggle button, Unselect all when something is visible and Select all otherwise, acts on every entry. Four more buttons act on a group of entries, each one hiding the whole group when part of it is visible and showing it when it is hidden: Valence band centers and Conduction band centers (the dashed and dotted lines of the sets with `plotC`, not the shaded bandwidths), Atoms per type (the pDOS sets that are not fragments, that is every `pdos` line) and Fragments (the `pdosadd` lines). A filled button means that its whole group is visible, and a button with no matching entry is greyed. The Figure tab comes right after the Summary tab, since the figure sums up the run. Save .py and .svg writes the curves that are hidden into the script, as a `HIDDEN` list with a short block that makes them invisible before the SVG is written, so the saved SVG and a later run of the script show the same selection. Show code displays the plotting script (the one `--plots` writes, plain matplotlib on `pdos.csv` and `cohp_coop.csv`). It can be edited by hand: Update figure runs the code as it is, and the two fields follow the `E_MIN` and `E_MAX` lines. Under the toolbar, a colour panel lists each pDOS and each COHP/COBI profile with a colour picker (the native colour wheel of the system) and a slider for the opacity of its fill; each change rewrites the matching line of the code and redraws the figure, and COBI takes the colours of COHP. The fills of the pDOS, COHP and COBI are fainter above the Fermi level, where the states are empty: they keep 35 % of their opacity there (`ABOVE_EF_ALPHA` in the code, 1.0 for the same opacity everywhere). The Fermi level is a 2 pt line (`FERMI_LW` in the code), and the legend names the dashed band-centre lines and the shaded bandwidths of each set, with its `LEGEND` text, or `pdos #k` when there is none. Save .py and .svg writes `plot_pdos_cohp.py` and `plot_pdos_cohp.svg` in the LOBSTER directory; a previous `plot_pdos_cohp.py` with other content is kept as `plot_pdos_cohp.py.bak`. These buttons need the native window, because the code is run by Python; in a web browser the figure and the code are shown but cannot be updated.

**Keyboard.** In the native window, Ctrl+W closes the window that has the focus and Ctrl+Q closes all of them (Cmd on macOS). In a browser, use the shortcuts of the browser.

**Jmol tab.** Each script is also written as `jmol_<name>.spt` in the LOBSTER directory (`jmol_charges_mulliken.spt`, `jmol_charges_loewdin.spt`, `jmol_bandcenter_set<k>.spt`, `jmol_oxidation_score.spt`, `jmol_valence.spt`, `jmol_icohp_bonds.spt`); it loads `CONTCAR.xyz` (or `CONTCAR.cif`) and colors the atoms from the `.dat` files, so `jmol -s jmol_charges_mulliken.spt` run in that directory does the same as the Load in Jmol button. The tab says whether Jmol is known: `SELECTLOBSTER_JMOL` (the command, for instance `java -jar /path/Jmol.jar`), else the program chosen with Locate Jmol (its path is kept in `~/.selectlobster_jmol`), else `jmol`, `jmol.sh` or `jmol.bat` in the `PATH`, else a `Jmol.jar` in the usual folders (`JMOL_HOME`, `/usr/share/jmol`, `~/jmol*`, `~/Downloads/jmol*`, `C:/Program Files/Jmol*`). A `.jar` is started with `java -jar`. Jmol is a Java program: on Debian or Ubuntu `sudo apt install jmol` is enough; on Windows or macOS, unzip the binary archive of jmol.sourceforge.net anywhere, make sure Java is installed, press Locate Jmol and choose `jmol.bat`, `jmol.sh` or `Jmol.jar`.

The oxidation-score and valence scripts need `OxidationScores.lobster` and `Valences.lobster`, and color the atoms like the charges (data in `OXSCORE.dat` and `VALENCE.dat`). The script `jmol_icohp_bonds.spt` needs `ICOHPLIST.lobster`. It replaces the bonds of Jmol by the pairs of that file, and gives each pair its own color, from very pale green (weak bond) to dark green (strong bond) as -ICOHP / eV grows (the range is printed in the script and written in the Jmol window with `echo`). Red and blue are kept for the charges, which follow the usual convention: red for negative and blue for positive. The atoms are colored by the sum of the -ICOHP of their bonds (`ICOHPATOMS.dat`). Each bond is colored with commands of this form, which rely on `set bondmode AND` so that only the bond between the two selected atoms is affected:

```
connect {atomno=1} {atomno=2} single; select atomno=1,atomno=2; color bonds [x6D6DFF];
```

The pairs that go through a periodic boundary are not drawn (their distance in the cell does not match the one of the list), which is exact for clusters and molecules in a box, and a limitation for periodic solids.

When the files of the molecular orbitals are present (or with `--mo`), the report has an MO tab, to the right of Figure: energy, occupation, norm and the largest AO components of each orbital, from the highest energy to the most stable one, which is at the bottom where the table opens. Under the table, a box filters the rows, for instance with `O3` or `2p_z`, the number of orbitals is given, a selector appears when there are several k-points, and a slider hides the components below a threshold. The Jmol button at the end of each row of the table starts Jmol on the Molden file and shows that orbital (it writes `jmol_mo_selected.spt` in the LOBSTER folder, with `mo N;` then `mo fill nomesh translucent 0.4`: filled lobes, no mesh, 40 % translucent). The Jmol tab lists a few basic commands (`label off`, `mo cutoff 0.02`, `background white`, ...) and has the script `jmol_mo_k001.spt` of each k-point, which only loads `MOs_K-001.mlf`, with its Load in Jmol button; in the Jmol console, `mo 25`, `mo fill nomesh translucent 0.4`, `mo HOMO`, `mo LUMO` or `mo cutoff 0.02` show an orbital.

The window uses `pywebview` (`pip install pywebview`; on Linux add a backend, for instance `pip install "pywebview[qt]"`). It is opened by a separate process, so a crash of Qt or GTK sends the page to the web browser instead of stopping selectlobster. Without pywebview, or with `--browser`, the page opens in the web browser. Under a Wayland session, `selectlobster` sets `QT_QPA_PLATFORM=wayland;xcb` for the window process unless you have set the variable yourself. If Qt still crashes on Linux, try `QT_QPA_PLATFORM=xcb` before the command. Without a screen, for instance over SSH, the report is printed. In every case the page is written in the LOBSTER directory, as `selectlobster_report.html`, and can be opened later or sent to a colleague. The tables are also available as DataFrames: `build_atoms_table`, `build_bonds_table`, `build_pairs_table`, `build_pdos_table` and `build_mo_table` in `select_lobster_gui`.

---

<a id="outputs"></a>
## 5. Output files

All files are written in the LOBSTER directory.

| File | Content |
|---|---|
| `pdos.csv` | one energy column, then one column per pDOS set and spin |
| `cohp_coop.csv` | one energy column, then one column per COHP set (and the columns `doe` and `idoe` when `DensityOfEnergy.lobster` is present) |
| `charges.dat`, `fragment_charges.dat` | atomic and fragment populations, charges and magnetic moments |
| `atom_descriptors.csv` | one row per atom, descriptors for machine learning, see 6.8 |
| `CHARGESM.dat`, `CHARGESL.dat` | per-atom Mulliken and Loewdin charges read from `CHARGE.lobster`, one value per line, to color a structure in Jmol (written only if `CHARGE.lobster` is present) |
| `charges-LOBSTER.dat`, `bcNNNF.dat`, `bcNNNF-EF.dat` | per-atom charges from the pDOS integration and per-atom band centers, to color a structure in Jmol |
| `pdos_cohp.html`, `pdos_cohp.svg`, `plot_pdos_cohp.py` | with `-p` |
| `MOs_K-001.mlf`, `jmol_mo_k001.spt` | with the molecular orbitals, the Molden file for Jmol and the Jmol script that loads it |
| `selectlobster_report.html` | the page of the report window, see [4.1](#window) |
| `OXSCORE.dat`, `VALENCE.dat`, `ICOHPATOMS.dat` | per-atom oxidation score, valence and sum of -ICOHP, one value per line, for the Jmol scripts (written when the corresponding files are present) |
| `jmol_*.spt` | one Jmol script per coloring (charges, band centers, oxidation scores, valences, ICOHP of bonds and atoms), see [4.1](#window) |
| `plot_pdos_cohp.py`, `plot_pdos_cohp.svg` | written by the Save button of the Figure tab |

The report ends with a recall of the Jmol commands that use the `.dat` files. The Python script written with `-p` reads the two CSV files, so a figure can be restyled without rerunning the analysis. Axes follow the convention quantity / unit, for example $E - E_\mathrm{F}$ / eV.

---

<a id="recipes"></a>
## 6. Recipes

<a id="recipe-np"></a>
### 6.1 Bonds in a ligand-protected nanoparticle

The following example comes from a Ru<sub>13</sub> cluster carrying a dissociated ethanoate and a hydride. Metal-metal bonds are split by position, which shows how the core and the surface contribute.

```text
cohpGenerator from 2.3 to 3.6 type Ru type Ru color #d62728 legend "Ru-Ru"
cohpGenerator from 2.3 to 3.6 type Ru core type Ru surface color #8c564b legend "Ru(core)-Ru(surf)"
cohpGenerator from 2.3 to 3.6 type Ru surface type Ru surface color #e377c2 legend "Ru(surf)-Ru(surf)"
cohpGenerator from 1.7 to 2.7 type Ru type O color #ff7f0e legend "Ru-O"
cohpGenerator from 1.5 to 2.5 type Ru type H color #9467bd legend "Ru-H"
```

To separate the hydride from the ethanoate oxygens, or a bridging hydride from a terminal one, see [3.6](#hapticity).

Choose the distance limits from the gaps of the pair distribution, not from a bond table. A selection that is too wide mixes bonded and non-bonded contacts and dilutes the ICOHP.

<a id="recipe-dband"></a>
### 6.2 Convergence of the d-band center

The center of the d band depends on the upper limit of the integration window. This can be scanned with a single option, instead of writing one `pdos` line per limit:

```bash
selectlobster --dband-scan
```

For each pDOS set and each spin, the scan gives the band center and the number of states per atom for upper limits of 0 to 5 eV above the Fermi level, and reports from which limit the center stays within 0.01 eV of its final value.

On the Ru<sub>13</sub> cluster, with a lower limit of -20 eV, the 4d band of the 13 ruthenium atoms gives:

| Upper limit, $E - E_\mathrm{F}$ / eV | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| $\varepsilon_c$ alpha / eV | -6.30 | -5.84 | -5.70 | -5.68 | -5.61 | -5.61 |
| $\varepsilon_c$ beta / eV | -6.34 | -5.57 | -5.19 | -5.15 | -5.10 | -5.09 |
| d states per atom, alpha | 3.99 | 4.69 | 4.91 | 4.93 | 5.00 | 5.00 |
| d states per atom, beta | 3.20 | 4.28 | 4.89 | 4.94 | 4.98 | 5.00 |

Three points deserve attention.

1. **Stopping at the Fermi level is not enough.** The center then describes the occupied states only. It lies 0.7 eV below the center of the full band for alpha and 1.3 eV below for beta.
2. **The band is complete when it holds five states per atom.** Here this happens about 4 eV above the Fermi level for alpha, and a little higher for beta. The last antibonding states between 3 and 4 eV still move the center by 0.07 eV. `SEARCH4 5.0` expresses this criterion without having to know the energy.
3. **The two spin channels differ.** The occupied parts have almost the same center, but the full bands are separated by an exchange splitting of about 0.5 eV, beta lying above alpha. The report prints this difference on a `beta - alpha` line. The splitting is nearly independent of the upper limit beyond 2 eV, whereas the individual centers are not.

<div class="rqE">

For a magnetic system, quote the center of each spin channel and their difference rather than a spin-averaged value. The d-band model was built for extended surfaces. For a nanoparticle of a dozen atoms, the correlation of the center with the adsorption energy has to be tested on a series of structures, not assumed.

</div>

### 6.3 Spin-polarized calculations

For two-spin runs, every quantity of the pDOS report is given for alpha, for beta and for their sum (`a+b`). The band center and the width of the sum are those of the alpha + beta DOS, weighted by the populations of the two spins, and not the mean of the two band centers. The sum is the quantity to use to discuss the chemical bond, and it is the one drawn in the plots and used for the Jmol band-center scripts. The `alpha - beta` line gives the difference of the band centers of the two spins, an exchange splitting. It is the same for `BandC_F` and `BandC_F0`, because the Fermi level is common to both spins. The beta DOS is stored with a negative sign in `pdos.csv`, as in the plots. The atomic population table includes the magnetic moment per atom, and the fragment table the magnetic moment per fragment.

<a id="recipe-convergence"></a>
### 6.4 Numerical convergence

Every run starts with a block `LOBSTER settings` that recalls the parameters of the LOBSTER calculation, read from `lobsterin` and `lobsterout`: version and threads, basis set and basis functions, energy window and step, smearing, number of decimals, the bonds of the `cohpGenerator` lines, the other active keywords, the spilling and the wall time. The block is skipped if the two files are not in the folder.

```bash
selectlobster --convergence
```

The report lists the energy window actually used by LOBSTER, the energy step, the Gaussian smearing read from `lobsterout` or `lobsterin`, the ratio of the two, the number of decimals, the number of electrons that lie below the window, and for each COHP directive the gap between the recomputed and the analytic ICOHP. It then prints warnings.

Since LOBSTER 5.0 the integrals of `ICOHPLIST.lobster` are analytic, so they do not depend on the step. The integrals of `selectlobster` are recomputed from the profiles and do depend on it, and so do band centers and bandwidths. Their gap to the analytic value measures how much the discretization and the window affect your numbers.

A protocol to test the sensitivity of a system, for example for a first series of calculations:

1. Set `gaussianSmearingWidth` to 0.1 in `lobsterin`. The integration offset of selectLOBSTER (`GAUSSIAN`) is a separate quantity, optimised by default, see 6.13. A numeric `GAUSSIAN` that differs from the width of LOBSTER triggers a warning.
2. Set `useDecimalPlaces` to 7.
3. Choose `COHPstartEnergy` deep enough to contain all the electrons of the basis, and `COHPendEnergy` a few eV above the Fermi level.
4. Run LOBSTER with an increasing number of points, `COHPsteps`, for example 2800, 7000 and 14000 for a 75 eV window.
5. Run `selectlobster --convergence` on each and stop when the gap between `calc` and `read` is below about 0.05 %.

The criterion of one third between the step and the Gaussian width is an empirical rule of thumb used by the report for its warnings. It is not a criterion given by LOBSTER.

The keyword `DensityOfEnergy` is optional. `selectlobster` reads `DensityOfEnergy.lobster` when it exists, for the band energy and for the DOE curves of the figure (see [6.14](#recipe-doe)), but nothing else depends on it. The calculation takes extra time, and removing it shortens the run slightly, as the comparison of two otherwise identical runs with `--diff` shows (see [6.6](#recipe-diff)), so leave it out unless you need it.

<a id="recipe-mo"></a>
### 6.5 Molecular orbitals in Jmol

For a finite system computed in a box at a single k-point, such as a nanoparticle, the LCAO coefficients of LOBSTER describe true molecular orbitals.

```bash
selectlobster --mo
```

The command reads the basis functions, the coefficient matrices and the eigenvalues, writes `MOs_K-001.mlf`, and prints for each orbital the energy, the occupation and the atomic orbitals whose coefficient modulus exceeds a threshold. The occupied and empty orbitals are separated by a marker at the Fermi level.

| Option | Effect |
|---|---|
| `--pmo` | print the coefficient values too |
| `--tmo threshold` | threshold on the coefficient modulus, default 0.20 |
| `--mo-file name` | coefficient file, default `coefficientMatricesLSO1.lobster` |

In Jmol:

```text
load "MOs_K-001.mlf" filter "nosort"
mo 109
```

The report lists, for each spin, the energy, the occupation and four numbers.

| Column | Meaning |
|---|---|
| `Re`, `Im` | inverse norms of the real and of the imaginary part of the coefficients. They only reflect the arbitrary phase that LOBSTER gives to each band. |
| `Norm` | inverse norm of the real vector rebuilt from the moduli, that is 1 / &radic;(&Sigma; c<sup>2</sup>). This is the norm **if the basis functions were orthonormal**. |
| `c.S.c` | true norm of the orbital, which takes the overlap matrix S of the basis functions into account. It is computed with `overlapMatrices.lobster` when this file is present. |

The Slater functions of LOBSTER overlap, so the second norm is the physical one. The two columns do not agree, and each is 1 for a different coefficient file:

| File | `Norm` | `c.S.c` | Use |
|---|---|---|---|
| `coefficientMatricesLSO1.lobster` (default) | between 0.44 and 1.33 on the Ru<sub>13</sub> test | 1 for every orbital | orbitals drawn on the Slater functions, as in Jmol |
| `coefficientMatricesLSO2.lobster` | 1 for every orbital | between 0.2 and 3.4 | not for drawing; its squared coefficients sum to 1, as in an orthonormal basis |

Each file also serves one kind of population analysis, not both. The check below sums, over the occupied orbitals of both spins, the population of each basis function and compares it with `GROSSPOP.lobster`, on the Ru<sub>13</sub> test.

| Coefficient file | Mulliken population, c (S c) | L&ouml;wdin population, c<sup>2</sup> |
|---|---|---|
| `coefficientMatricesLSO1.lobster` | agrees with LOBSTER, largest deviation 0.005 electron | does not agree, deviation up to 0.44 electron |
| `coefficientMatricesLSO2.lobster` | does not agree, deviation up to 1.17 electrons | agrees with LOBSTER, largest deviation 0.005 electron |

The Mulliken population needs the overlap matrix, since the basis functions are not orthogonal. The L&ouml;wdin population is simply the squared coefficient in the orthonormalized basis. The agreement of `LSO2` with the L&ouml;wdin populations of LOBSTER shows that this file is expressed in such a basis, which the LOBSTER guide does not state.

<div class="rqE">

The density integral that Jmol prints for an orbital (`Integrated density`) is the numerical value of the true norm c.S.c, because Jmol evaluates the function on a grid and does not normalize it. A coefficient file whose `c.S.c` is not 1 gives orbitals that do not integrate to 1, and the lobes are then misleading. `selectlobster` prints a warning at the end of the table when `c.S.c` differs from 1 by more than 0.01 for at least one orbital, and a note when `overlapMatrices.lobster` is missing and the check cannot be done. Add `writeMatricesToFile` to the `lobsterin` file to get it.

</div>

The file written for Jmol contains Slater-type orbitals with the exponents converted from angstrom<sup>-1</sup> to bohr<sup>-1</sup> and with contracted primitives. The overlap matrix of these functions, integrated numerically, reproduces the matrix of LOBSTER to four decimals. The density integral that Jmol prints for an orbital is the numerical value of the same norm, so it is close to 1 for the default file. The sign and orientation of the d lobes should be checked visually on the first use.

<a id="recipe-diff"></a>
### 6.6 Comparing systems with a reference

```bash
selectlobster --diff reactions.in -s CONTCAR.xyz
```

The `reactions.in` file lists the systems and, for each one, the reaction that forms it from a substrate. The substrate is the first term of the reaction, and its folder is the reference of that system. All differences are system minus reference. A system folder is a complete calculation, with the LOBSTER files and the OUTCAR. Only the control file of the reference is used, for all the systems: it is looked for in the reference folder first, then in the current directory. A `selectLOBSTER.in` in the folder of a system is neither read nor changed, so it can be specific to that calculation without any effect on the comparison. A fragment whose atoms have no counterpart in a reference, such as the adsorbate in a bare cluster, shows `nan` for that reference. The `pdosadd` sets define the fragments, and the pDOS sets with `plotC` give the band centers. The sets are resolved with the numbering of the system and carried to the reference through the atom map, so that the same control file serves for all the references.

**Before anything is written**, each calculation is checked: `lobsterout` must end with its `finished in` line, and `COHPCAR.lobster`, `ICOHPLIST.lobster`, `DOSCAR.lobster` and the structure file must exist. If one is missing, the problems are listed, the folder `diff` is not created and the exit code is 1. The comparison is meant for calculations on identical systems, whose LOBSTER options differ (energy step, number of decimals, `DensityOfEnergy`, basis, smearing, and so on), and it is also used for reactions, where the atoms are matched with an `atommap.dat`. The folders that are read are never modified.

**The window.** With a screen, the report of the reference opens as usual, with all its tabs, and an extra first tab, **Diff**, shows the differences, system minus reference. The first folder is the reference, so it is not compared with itself. With several systems, a row of buttons chooses the one that is shown, and an overview table gives for each system the largest difference of each family of properties. For each system the tab holds:

* the keywords of `lobsterin` that differ;
* the settings and the global results of the two runs (Fermi level, energy step, number of points, decimals, Gaussian width of LOBSTER, GAUSSIAN offset of selectLOBSTER, mid-gap shift, integrated electrons, spilling);
* the times: wall, user and system time of LOBSTER, from `lobsterout`, and the steps of selectLOBSTER;
* the sizes in MB of all the `.lobster` files, in total and one by one;
* one table by family of properties, with one row per atom, the value in the reference and the difference: all the charges (Mulliken and Loewdin of LOBSTER, pDOS with and without smearing), all the magnetic moments (total, s, p and d), all the band centers (d band center of every transition-metal atom and the sets with `plotC`), and the bonding quantities (valence, oxidation score, contacts, $-\mathrm{ICOHP}$ sum and mean, ICOBI sum and mean, far valence);
* the fragments, the band centers of the sets, the contact families and the list of the contacts, with $-\mathrm{ICOHP}$ and ICOBI in both calculations and their difference;
* the Jmol scripts of the differences, with a Load in Jmol button.

The tab is the last one, with a title in orange. A difference in bold bright blue (positive) or bright red (negative) is more than 1 % of the reference value and at least 0.001 in absolute value, in every difference column that has a reference value. The color scale of a difference column goes to its largest absolute value, but at least to 0.01, so that rounding noise stays pale. Each system is analysed separately, so `GAUSSIAN auto` finds the offset of each calculation; the Settings table shows the two values. Use `--t` to get the report in the terminal only, as in a notebook or without a screen. The terminal report shows the same settings, times, sizes and keywords, and for each property the largest difference and the number of atoms above 1 %. The full tables are in the CSV files. Add `-l` to also save the text, without colours, in `diff/diff.log` (`-l NAME.log` chooses another name).

Without a reactions file, `selectlobster --diff Ref/ Hybrid/ Bstar/ -s CONTCAR.xyz` compares the folders that follow the first one with the first one. The file `reactions.in` of the current directory, or the one given with `--reactions`, then only adds the adsorption energies.

**Matching the atoms.** By default the atoms are matched by number, and the atoms of the system beyond the size of the reference have no counterpart. To change this, put an `atommap.dat` file in the folder of the system. It has two columns, the atoms of the system and those of the reference, as numbers or as ranges of the same length that are matched in order. A `-` marks atoms without counterpart.

```text
1-13    1-13     ! metal cluster, identical numbering
3       4        ! two atoms exchanged
4       3
20-26   20-26    ! part of the adsorbate that is common to both systems
14-19   -        ! substituent that exists only in this system
```

A system atom that is not listed is matched with the reference atom of the same number. If that number is already used by another line, the program stops and asks for an explicit line. It also stops if two matched atoms are of different elements. The matching is printed before the results.

**A system with two references.** To follow a dissociative adsorption, compare the system with the bare cluster and with the isolated molecule. The two reactions below have the same energy, but not the same substrate, so that the folder `Ads` is compared first with `Ru13` and then with `Acid`. For the second one, `atommap_Acid.dat` gives the correspondence between the adsorbate atoms and the molecule.

```text
Ads    Ru13 + Acid
Ads    Acid + Ru13
```

```text
1-13    -            ! metal atoms, not in the molecule
14-21   1-8          ! adsorbate atoms in the order of the molecule
```

**What is compared.**

| Block | Content |
|---|---|
| Fragments | sum over the matched atoms of the Mulliken, Loewdin and pDOS charges and of the magnetic moment |
| Band centers | mean band center relative to $E_\mathrm{F}$ over the matched atoms of each `plotC` set, for the valence and for the conduction band |
| Contacts | for each `cohpGenerator` line, the change of the summed $-\mathrm{ICOHP}$ over the contacts present in both systems, then the contacts that only exist in the system and those that only exist in the reference |

A contact is identified by its two matched atoms and its rank by distance among the contacts between the same two atoms. Contacts with an unmatched atom count as new. The energies are taken relative to the Fermi level of each calculation, so a change of a band center includes the shift of the Fermi level.

**Files**, all written in the subfolder `diff` of the current directory, with the name of the system folder as label:

| File | Content |
|---|---|
| `diff_<label>_atoms.dat` | per atom of the system: its number in the system and in the reference, and the differences |
| `diff_<label>_pairs.dat` | per contact, the distances, the $-\mathrm{ICOHP}$ in both systems and the difference |
| `dCHARGESM_<label>.dat`, `dCHARGESL_<label>.dat`, `dMAGMOM_<label>.dat`, `dBCnnn_<label>.dat` | one value per atom of the system, in its own order, for Jmol; atoms without counterpart get 0 |
| `diff_<label>_properties.csv` | per atom of the system, for every property, the reference value (`_ref`), the system value (`_sys`) and the difference (`_d`) |
| `diff_<label>_settings.csv`, `_times.csv`, `_files.csv`, `_lobsterin.csv` | settings, times, file sizes and changed keywords |
| `diff_<label>_fragments.csv`, `_bandcenters.csv`, `_selections.csv`, `_pairs.csv` | fragments, band centers of the sets, contact families and contacts, with $-\mathrm{ICOHP}$ and ICOBI |
| `<label>.xyz`, `jmol_d*_<label>.spt` | structure of the system and the Jmol scripts of the differences, to run from the folder `diff` |
| `diff_summary.csv` | one row per comparison, with the reference, the fragment, band center and contact differences, and the energy if available |

The report ends with the Jmol commands, with a range symmetric around zero. Different ranges give different color scales, so use the same range if you want to compare two maps.

**The `reactions.in` file.** The lines with two words declare an isolated species with an OUTCAR path or an energy in eV, the other lines are reactions. Comments start with `!` or `#`. Paths are relative to the folder of the file.

```text
! species: OUTCAR path or energy / eV
Ref     Ref/OUTCAR       ! bare cluster
Astar   Astar/OUTCAR
A       A/OUTCAR
B       B/OUTCAR

! system folder   reaction
Hybrid            Ref + 4 A + 2 B
Astar             Ref + A
Bstar             Ref + B
Bstar             Astar + B - A     ! A* -> B*
```

The first word of a reaction line is the name of the system folder. The first term of the reaction is the substrate and has coefficient 1. The other terms are separated by `+`, or by ` - ` with blanks on both sides for a species that is released. A coefficient can be written `4A`, `4 A`, `4*A`, `0.5 H2` or omitted for 1. A folder that appears in several lines is compared with each substrate in turn, and its files then carry the suffix `_vs_<reference>`. For a substrate that is only an energy in eV, only the energy is computed, without the comparison of the electronic structure.

The report gives $E = E_\mathrm{system} - \sum_i \nu_i E_i$, the sum running over all the terms with their sign, in total and per ligand, that is divided by the sum of the positive coefficients after the first term. For `Ref + 4 A + 2 B` the number of ligands is 6, and for `Astar + B - A` it is 1. The result is given in kcal.mol-1, converted from eV with `scipy.constants`, using the thermochemical calorie, so that 1 eV is 23.06 kcal.mol-1. A negative value means a favorable process. The energy is the last `energy(sigma->0)` of each OUTCAR. The program warns if `ENCUT` or `GGA` differ among the OUTCARs involved. The result is an electronic energy, without zero-point or entropy corrections, and it is only meaningful if all calculations use the same settings.

**Atom map.** For a system compared with several references, `atommap_<reference>.dat` is read before `atommap.dat`, with `<reference>` the name of the reference folder.

Before comparing, check that the systems use the same basis, smearing, energy step and spin polarization as the reference. The program warns when the energy grid or the spin treatment differ.

---

<a id="recipe-reaction"></a>
### 6.7 Analysing a reaction: product against its reactants

`selectlobster -r` analyses the product of a reaction in full and compares each of its atoms with the reactant that holds it. Everything is written in a subfolder `reaction` of the folder that contains the reaction file; the LOBSTER folders that are read are never modified.

**The reaction file** `lobster-reaction.in` (default name, comments start with `!` or `#`) first declares the species, then gives the reactions:

```text
Ru13  LOBSTER-Ru13        ! name, then the LOBSTER folder
Acid  LOBSTER-Acid
Ads   LOBSTER-Ads
Ru13 + Acid -> Ads

map Ru13  1-13   ; 1-13     ! atoms 1 to 13 of Ads are atoms 1 to 13 of Ru13
map Acid  14-21  ; 1-8      ! atoms 14 to 21 of Ads are atoms 1 to 8 of Acid
```

A species may carry a display name between double quotes after its folder, for example `Ads  LOBSTER-Ads  "Ethanoate* + H*"`: the equation is then shown as `Ru13 + Acid -> Ethanoate* + H*` in the window and in the files, while the short name `Ads` is still the one of the reaction line, of the `map` lines and of the output files. A species is a LOBSTER folder (symbolic links are fine; the `OUTCAR` is read in it); an energy given alone is refused, since the analysis needs the calculation. The first product is analysed and every reactant is compared with it. Stoichiometric coefficients are written before the name (`Ru13 + 2 Acid -> Ads + H2`). The energy is the sigma to 0 energy of the last ionic step of the `OUTCAR`; a warning is printed when `ENCUT` or the functional differ between the species.

Optional lines set how far apart the atoms of a broken contact may be in the product for it to be drawn in the Jmol scripts of the bonds. A contact that was broken usually has its atoms far apart in the product, and a long line across the structure would mean nothing, so there is one limit per kind of contact (distances in angstrom, a positive number each):

```text
broken_distance_covalent      2.0    ! between two of H, B, C, N, O, F
broken_distance_metalloid     2.8    ! a pair with a metalloid or a heavier nonmetal (Si, P, S, Cl, Ge, As, Se, Br, Sb, Te, I)
broken_distance_metal_ligand  3.0    ! a metal with a nonmetal, a metalloid or H (Ru-O, Ru-H, Ru-C)
broken_distance_metal         3.5    ! two metal atoms (Ru-Ru)
```

Without them the values above are used. They are about the covalent radii: C-C is 1.54, C-O 1.43, O-H 0.97, Si-Si 2.35, I-I 2.67, Ru-O 2.1 and Ru-Ru 2.7 angstrom in a typical compound, and each limit leaves room for a bond that stretched without being drawn too long.

**The files next to it.**

- `selectLOBSTER.in`: the control file, numbered as the product. The fragments of the charge transfer are the `pdosadd` sets, for example `Ru13`, `Ethanoate` and `H*` (`pdos (7) list 1 21 OA 1 1s legend "H*"`). The control file of the reactants is not used: the same selections are translated to each reactant.
- the atom map of each reactant: the lines `map <species> <atoms of the product> ; <atoms of the reactant>` of the reaction file, with `-` for no counterpart and ranges allowed, as in the example above. The atoms may be written as a list, `1-12,14`, when the numbers have gaps. A `;` or a `|` between the two columns is recommended: blanks inside a column are then ignored, so `1-12, 14 ; 1-13` is read correctly, while without it a forgotten blank would cut a column in two. An atom of the product that a map does not list has no counterpart in that reactant, so the maps are simply the two halves of a one-to-one list. A file `atommap_<species>.dat` next to the reaction file, with the same two columns, does the same and is used when the reaction file has no `map` line for the species. The maps that are used are copied in the folder `reaction`. For a species without any map, the atoms are matched one to one in the order of the structure, which is correct only when the numbering is identical, and an error is given when the elements differ.
- `CoreSurfaceAtoms.dat` (optional): core and surface atoms of the product. A reactant without its own file uses the one of the product translated by the atom map.

**What is computed.** The reaction energy in eV and kcal.mol-1, and for every atom of the product the difference with its reactant for the Mulliken, Loewdin and pDOS charges, the magnetic moment, the d band center, the valence and the sums of -ICOHP and ICOBI. For every `pdosadd` fragment the sum of these differences (the row `All matched atoms` checks that the charge is conserved), and for every `cohpGenerator` line the common contacts (difference), the contacts formed (present in the product, in no reactant) and broken (lost in a reactant).

**The window.** The tab `Reaction` comes first: energy balance (species with their display name, folders written relative to the reaction file, `./LOBSTER-Ads`), an integration diagnostic, charge transfer by fragment, band centers of the pDOS sets, bonds strengthened or weakened by fragment, bonds formed and broken, contact list and the Jmol scripts of the differences. The charges and magnetic moments are those of the pDOS with the smearing offset (`GAUSSIAN auto` by default), and of LOBSTER; the integration up to the Fermi level alone is not used in the reaction tables. The integration diagnostic gives, for the product and for each reactant, the mode and the value of the offset, the integrated electrons against the electrons of VASP, the mean absolute difference between the pDOS populations and the Mulliken populations of LOBSTER, the charge spilling and a status that is `ok` or says what to check (offset without plateau, more than 1 % of electrons away from VASP, spilling above 1.5 %). The scan of the offset of each calculation is in its own Summary. The two columns of the spilling and of the MAE describe the quality of the projection: with `GAUSSIAN auto` the integrated electrons equal those of VASP by construction, so the deviation is near zero whatever the projection, and the charge spilling (the part of the charge that the LOBSTER basis does not capture) is not an error on the electron count. The fragments are the `pdosadd` lines of the product. When the product has none, the fragments are the reactants: each atom of the product goes to the reactant whose atom map reaches it, and the atoms that no map reaches form `other`; a note says so. Before the tables by fragment, notes tell when a `pdosadd` fragment holds no atom, when two fragments share an atom (the first one keeps it) and how many atoms are in no fragment (they form `other`). The table of the bonds by fragment answers the question whether the bonds are stronger or weaker, inside (`intra`) each fragment (for example the Ru13 and the H3C-COO part) and between fragments (`inter`): each contact is given to the fragments that hold its two atoms, a bond that exists in a reactant and in the product is stronger (weaker) when -ICOHP grows (drops) by more than 0.01 eV, and the table gives the numbers of stronger, weaker and unchanged bonds, the sums of the differences of -ICOHP and ICOBI, the formed and broken contacts, the net balance of -ICOHP and the net balance of ICOBI (the sum of the differences, plus the formed contacts, minus the broken ones) and a trend. The ICOBI total has a meaning as a total bond order of the listed contacts only (the sum over the pairs of the cohpGenerator lines, each pair once); it is not conserved in a reaction and it depends on which contacts the lines select. A dash means that there is nothing to compare, for example between two fragments that are separate in the reactants. The last row, Total, sums every column: its net balance is the change of the sum of -ICOHP over all the contacts. The table of the band centers also gives, for each set, the electrons per atom of its orbitals (integrated up to the Fermi level plus the smearing offset, as the line `Int.(>EF+smearing)` of the report), in the reactant, in the product and the difference. The table `Bonds formed and broken, by type of bond` has one row per cohpGenerator line, with the formed and broken pairs, a net balance and a Total row (a contact that two lines select counts in both rows there). A contact that two cohpGenerator lines select is counted once in the table by fragment, and the broken contacts of a reactant are translated into the numbers of the product by the atom map (those with an atom that has no counterpart fall in the row `no counterpart`). In the tab Jmol, the first script shows what happened in the product: the common bonds coloured by the change of -ICOHP (blue stronger, orange weaker, grey unchanged; the larger the change, the darker the shade, darkest at the largest change, whose value is written under the picture), with the formed contacts drawn over them in green and the broken ones in black (this one script replaces the former script of the formed and broken bonds); a second script, `jmol_bondorder_<name>.spt`, does the same for the change of ICOBI, the shades growing with the change of the bond order (written when the contacts have ICOBI values); all the atoms and bonds have the standard size of Jmol, so that the picture stays readable in 3D and only the color carries the property (a dark blue or orange bond is a bond whose -ICOHP changed a lot, a grey one is unchanged); the formed and broken contacts are not drawn when their atoms are too far apart in the product, since a long line across the structure means nothing (an O-H bond whose hydrogen went to the surface, for example); the limit depends on the kind of contact, 2.0 A between two of H, B, C, N, O and F, 2.8 A when a metalloid or a heavier nonmetal is involved, 3.0 A between a metal and a nonmetal and 3.5 A between two metals, and the lines `broken_distance_covalent`, `broken_distance_metalloid`, `broken_distance_metal_ligand` and `broken_distance_metal` of the reaction file change them, and the differences of the Mulliken and Loewdin charges, of the magnetic moment, of the oxidation score and of the band centers. The other tabs are those of the product, with the columns `Difference with the reactant` added in Atoms, pDOS and Bonds, and the energy of the reaction in Summary. A difference is in bold blue (positive) or bold red (negative) when it exceeds 1 % of the value in the reactant. With `--t`, the same tables are printed in the terminal; `-l` writes `reaction/reaction.log`.

![Two Jmol scripts of the product of a reaction: oxidation scores (left) and change of ICOBI (right)](selectlobster_jmol_reaction.png)

Two Jmol scripts on the product of a reaction (a ruthenium cluster with an adsorbed ethanoate and a hydride). The title bar of each window names the script: `jmol_oxidation_score.spt` on the left colors each atom by its oxidation score and writes the value on it, and `jmol_bondorder_<name>.spt` on the right colors the bonds by the change of ICOBI between the reactants and the product. On the right, blue bonds are strengthened, orange ones weakened and grey ones unchanged, the darker the bond the larger the change, and the green bonds are formed in the product. Atoms and bonds keep the standard size of Jmol, so that only the color carries the property.

**Files written** in `reaction`: `reaction_summary.csv`, `reaction_<product>_properties.csv`, `_fragments.csv`, `_bandcenters.csv`, `_selections.csv`, `_pairs.csv`, `_fragment_bonds.csv`, `_energy.csv`, `_descriptors.csv`, the maps `dCHARGESM_`, `dCHARGESL_`, `dMAGMOM_` and `dBC<n>_<product>.dat`, `<product>.xyz`, the `jmol_*.spt` scripts, and one set of `diff_<product>_vs_<reactant>_*` files per reactant. `reaction_<product>_descriptors.csv` is the per-atom table of [6.8](#python-api) plus `E_rxn / eV`, `E_rxn / kcal.mol-1`, `reactant` and the `d_*` differences: the energy of the reaction is a descriptor of every atom, for machine learning.

With several reactions in the file, the tab shows a selector; `--product NAME` keeps one.

<a id="python-api"></a>
### 6.8 Per-atom descriptors for machine learning

The Atomic Population table of the report already shows part of it: the populations and charges with the smearing window, the charge of LOBSTER, the valence, the oxidation score, the number of contacts and the sum and the mean of their -ICOHP in eV, the mean also in kcal.mol-1, the sum of their ICOBI, which is the sum of the bond orders of the atom, and the far valence `Vfar`, with a `-` for a missing value. The strongest and the weakest contact are only in the file.

Each run writes `atom_descriptors.csv`, with one row per atom, and `--atom-table` also prints it. The columns are the element, the role (`core` or `surface` when a `CoreSurfaceAtoms.dat` is given), the Mulliken and Löwdin charges, the magnetic moment, the total valence of `Valences.lobster`, the oxidation score of `OxidationScores.lobster`, and the statistics of the contacts of the atom in `ICOHPLIST.lobster` (number, sum, mean, strongest and weakest -ICOHP), and the sum, the mean and the largest ICOBI of its contacts in `ICOBILIST.lobster` (`icobi_sum`, `icobi_mean`, `icobi_max`), and `valence_far`, the valence minus the sum of the ICOBI. Quantities have their unit in the header, as in `q_mulliken / e`.

The columns `d_center / eV` (valence, up to E_F), `d_center_cond / eV` (empty states) and `d_center_full / eV` (the whole d projection of the LOBSTER window, the first moment of the whole d band as in the usual d band center; with a minimal basis the d weight of the window is complete, so it does not depend on the upper limit), and `d_electrons`, are filled for the atoms of the transition metals only, since a d band is not defined for the other elements, and are left empty for them. The center uses the same window as the BandC_F of the report and is given relative to the Fermi level.

A few points to keep in mind:

- the contacts are the ones of the `cohpGenerator` lines, and a bond is counted in full for each of its two atoms;
- the magnetic moment is alpha minus beta, as the magnetization of VASP, so the sum over all the atoms is comparable to the value of the `OUTCAR`;
- the ICOBI of a contact is the bond order of the pair, summed over the spins; the valence of LOBSTER is the sum of the ICOBI of the atom with all the other atoms (Reitz et al., Chem. Sci. 2026), so the far valence, which is the valence minus the sum over the contacts of the `cohpGenerator` lines, is the bond order with the atoms that these lines do not list, for instance the second neighbours; it is zero when all the neighbours are listed, as for the central atom of a cluster, and a wider distance range of the lines makes the sum of the ICOBI converge to the valence, which is also a check of the files;
- the valence and the oxidation score are formal quantities, and the oxidation score is not a charge transfer, which is given by the charges.

```python
from pyphyschemtools.select_lobster import atom_descriptor_table

table = atom_descriptor_table(Ru13L)
```

### 6.9 Integration limit for a molecule or an insulator

VASP places the Fermi level of a molecule or of an insulator anywhere in the HOMO-LUMO gap, in practice a few tenths of an eV above the HOMO. A HOMO peak broadened by the Gaussian smearing of LOBSTER is then cut when the pDOS is integrated up to this level, and the populations do not add up to the number of electrons. For the isolated ethanoic acid, with a smearing of 0.1 eV and a HOMO 0.10 eV below the Fermi level, the total is 23.8 electrons instead of 24 and the populations of the oxygen atoms differ from the ones of LOBSTER by 0.1 to 0.15 electron.

By default, `selectlobster` reads the bands and the occupations of the last step of the `OUTCAR`. If no occupation is fractional and the gap is at least 0.5 eV, it integrates the pDOS up to the middle of the gap. A message in red at the start of the report gives the HOMO, the LUMO, the gap and the shift. The populations of the isolated acid then agree with the Mulliken populations of LOBSTER, and the total is 24.0 electrons.

The shift concerns the integration of the pDOS only, that is the populations, the charges, the fragments, the electron counts, the band centers of the occupied window and the d electrons of the atom table. The COHP integration, which is compared with `ICOHPLIST.lobster`, and all the energy references keep the Fermi level of VASP. The option `--ef-no-mid-gap` restores the previous behaviour. A metal, a system with fractional occupations and an open-shell system whose LUMO lies below the HOMO are never shifted.

The electron summary then reads `EF + midgap only` and `EF + midgap + smearing`. The percentage after `%spilling` is the integrated number of electrons minus the electron count of VASP, over that count, and the absolute charge spilling of LOBSTER is recalled below. The two are different quantities: the first measures what is lost by the integration limit, the second what the projection onto the local basis does not describe in the occupied bands.


### 6.10 Charge anomaly check

After the population table, the total charge obtained from the pDOS integration (column `w. smearing`) is compared with the sum of the Mulliken charges of LOBSTER. When the two differ by more than 0.05 `e`, a red message reports an anomaly. The second line of the message depends on the origin of the `GAUSSIAN` width:

- If `GAUSSIAN` is `auto` (the default), the offset was optimised from the electron count. A remaining difference is then probably a spilling or projection effect, not the integration limit.
- If `GAUSSIAN lobster` is used, the width is read from LOBSTER and the two charges are expected to agree. The message then suggests defining another value of `GAUSSIAN` in the control file.
- If `GAUSSIAN` is a number equal to the smearing of LOBSTER, the charges are also expected to agree, and the suggestion is the same.
- If `GAUSSIAN` is a number that differs from the smearing of LOBSTER, the difference is probably due to this choice. The message then suggests removing the directive, so that the offset is optimised.

### 6.11 Sum of the oxidation scores

The sum of the `ox` column is printed at the bottom of the Atomic Descriptors table, on the totals row, like the sums of the charges. The ab initio oxidation scores redistribute the electrons of the system, so their sum must equal the total charge of the system, 0 for a neutral one. When it differs by more than 0.05 `e` from the sum of the Mulliken charges of LOBSTER, a red message reports the anomaly.

The oxidation score of an atom depends on the differences between the density-matrix populations of the orbitals it is bonded to, amplified by an error function (parameter `a = 10`). In a metal cluster made of a single element, small differences of population between inequivalent atoms can therefore give scores that differ by several tenths of an electron, while the Mulliken charges differ by a few hundredths. In such systems the score is a sensitive indicator of the bonding environment rather than a real oxidation state, and it is better used for heteronuclear bonds. The definition is given by L. S. Reitz, P. C. Mueller and R. Dronskowski, Chem. Sci. 2026, 17, 20431-20445.

### 6.12 Valence, bond orders and far valence

The valence of an atom comes from `Valences.lobster`, written by LOBSTER 6. Following Reitz, Müller and Dronskowski (*Chem. Sci.* **2026**, *17*, 20431-20445), it is the sum of the bond orders of the atom with all the other atoms, the generalization to solids of the Wiberg bond index. The bond order of a pair is its integrated COBI at the Fermi level, the ICOBI of `ICOBILIST.lobster`, which `selectlobster` sums over the spins. The orbital valences of the file are summed over the orbitals and the spins to give the `valence` column.

The `ICOBIs` column is the sum of the ICOBI of the contacts of the atom, that is of the pairs of the `cohpGenerator` lines of the `lobsterin`. The valence counts all the atoms, so the `Vfar` column, which is the valence minus `ICOBIs`, is the bond order with the atoms that these lines do not list, such as the second neighbours. In the Ru13 cluster, the central atom has no far valence, since its 12 neighbours are all the other atoms, whereas the surface atoms have about 1.3, shared among the six atoms that are not their neighbours. In a metal these distant bonds are not negligible, and the far valence measures how much the bonding of an atom is delocalized.

Two lines of the report use the same quantities for groups of bonds. In the COHP analyses, each `cohpGenerator` line is a family of bonds, such as the Ru-Ru, core-surface or C-O pairs, and the line `Integrated COBI (read)` gives the sum of the bond orders of its pairs, the mean per pair and the ratio -ICOHP/ICOBI, which is the energy per unit of bond order. The families are the ones of the control file, so they are chosen as for the COHP, with no new directive. Under the Atomic Descriptors table, the line `Bond order of the listed contacts` compares the sum of the ICOBIs with the sum of the valences, which both count every pair twice, so the ratio is the share of the total bond order that the listed pairs carry. It is shown in yellow under 90 %, since the remaining pairs are then not in the `cohpGenerator` lines. For the Ru13 cluster, 42 pairs of the 78 are listed and they carry 73 % of the total bond order.

Three consequences for the use of the columns:

- `ICOBIs` is the part of the bonding that the chosen contacts carry, and it depends on the `cohpGenerator` lines;
- the `valence` does not depend on them, since LOBSTER sums over all the pairs;
- with a distance range wide enough to include all the atoms, `ICOBIs` converges to the `valence` and `Vfar` to zero, which also checks the files.

The energy-resolved bond order is also drawn. When `COBICAR.lobster` is present and has the same pairs, spins and energy grid as `COHPCAR.lobster`, the figure `pdos_cohp.svg` has a COBI panel to the right of the COHP panel. It has the same width, the same colours and the same opacities as the COHP panel, since it describes the same families, and it shares the energy axis. COBI is positive for a bonding level and negative for an antibonding one, so the sign is the one of -COHP. Its unit is eV$^{-1}$, like a density of states, and its integral up to the Fermi level is the ICOBI of the family. The script `plot_pdos_cohp.py` and the file `cohp_coop.csv` carry the same curves, in the columns `cobi_<k>`. Without `COBICAR.lobster`, the figure is the one with two panels, unchanged. In a notebook, `plot_pdos_cohp_figure(..., show_cobi=False)` keeps the two panels.

### 6.13 Optimised integration offset (`GAUSSIAN auto`)

The populations `w. smearing` integrate the pDOS up to the integration limit (the Fermi level of VASP, or the middle of the gap) plus an offset x. This offset is not the Gaussian width of LOBSTER. The first page of the window and the report show both numbers: the width of LOBSTER and the offset of selectLOBSTER.

By default the offset is optimised for each system. The number of electrons in the integrated pDOS of all the atoms is computed for x between -0.3 and +0.5 eV, and x is taken where it equals the sum of the valence charges (`ZEFF`). When the curve is flat around the target, which happens for a gap that was not detected as such, the middle of the plateau is taken.

The result is checked against LOBSTER. The mean absolute error of the atomic charges against the Mulliken charges of `CHARGE.lobster` is printed at the optimum, at x = 0 and at x equal to the width of LOBSTER, and the first page lists the scan. The two criteria are independent: the first one uses only the electron count, the second one compares the distribution over the atoms. The integral is taken up to the exact energy, including the fraction of the last energy step below the limit. It therefore does not depend on the energy step of LOBSTER. Before this correction, a limit that fell just below a grid point lost up to one step of the density of states, 0.05 electron for a step of 0.010 eV and 0.13 electron for 0.025 eV, and the optimum offset was then simply the energy step.

On the systems tested (bare Ru13, and Ru13 with ethanoate and hydride, for steps of 0.010 and 0.025 eV and smearings of 0.1 and 0.2 eV) both criteria give the same optimum. For the adsorbate it is 0.005 to 0.008 eV whatever the step and the smearing, so the integration up to the Fermi level is already the right one. For bare Ru13 it is 0.09 eV, close to the width of LOBSTER. The optimum is therefore not a function of the width of LOBSTER: it depends on the density of states around the Fermi level. A likely cause, not verified, is that the Fermi level of VASP is found with its own small smearing (`SIGMA` in the `OUTCAR`), whereas the pDOS is broadened by LOBSTER, and that the two Fermi levels differ more when the density of states is low and asymmetric around the Fermi level. This is why `GAUSSIAN lobster` or a fixed number can leave a charge error of several tenths of an electron when the density of states is high.

The pDOS integrated in this way matches the Mulliken charges of LOBSTER, not the Loewdin ones, which stay 0.06 to 0.09 electron away whatever the offset.

<a id="recipe-doe"></a>
### 6.14 Density of energy and band energy

The density of energy (DOE) of Küpers et al. [11] is a generalized COHP. The COHP of a pair of atoms A and B sums the products of the density-of-states matrix $P_{\mu\nu}$ and the Hamiltonian matrix $H_{\mu\nu}$ over the orbitals $\mu$ of A and $\nu$ of B. The DOE keeps all the terms, the interatomic ones (A $\neq$ B) and the on-site ones (A = B):

$$
\mathrm{DOE}(E) = \sum_{\mathbf{k}} \sum_{A} \sum_{\mu \in A} \sum_{B} \sum_{\nu \in B} P_{\mu\nu}(E, \mathbf{k})\, H_{\mu\nu}(\mathbf{k})
$$

Its integral up to the Fermi level is the band energy, the part of the total energy that the sum of the occupied eigenvalues gives:

$$
E_\mathrm{band} = \int_{-\infty}^{E_\mathrm{F}} \mathrm{DOE}(E)\, \mathrm{d}E
$$

The band energy is not the total energy: it has no electrostatic term and no double-counting correction. The DOE is a property of the whole cell. It does not depend on the `cohpGenerator` lines, which choose the pairs of the COHP, since it contains all the pairs and the on-site terms. LOBSTER writes only this total in `DensityOfEnergy.lobster`, in the format of the total DOS of `DOSCAR.lobster`, so the contribution of one atom or one orbital cannot be separated with this file.

The energy grid is the one that LOBSTER wrote in `DOSCAR.lobster` (or, without it, in `DensityOfEnergy.lobster`), and not the grid rebuilt from the rounded first and last energies in the header of `COHPCAR.lobster`, which can be off by up to one step (10 meV for 7001 points, 25 meV for 2801 points). The header grid stays the fallback when no such file can be read.

**What selectlobster does with it.** The report gives the band energy under the COHP analyses, with the value of each spin channel for a spin-polarized calculation, and the first page of the window shows it too. The two spin channels are added, as for the COHP and the pDOS. When `DensityOfEnergy.lobster` has the same energy grid as `COHPCAR.lobster`, the figure gets a narrow fourth panel to the right of the pDOS panel, on the same energy axis. It draws two quantities, each with its integral, on three horizontal scales whose zeros coincide:

- the total $-$COHP, the sum of all the pairs listed in `COHPCAR.lobster`, the spins added, in black, with its integral $-$ICOHP dashed, on the scale at the bottom. The legend gives the ICOHP at the Fermi level;
- $-\mathrm{DOE}$, in blue, in eV.eV$^{-1}$, on the first scale above the panel, and $-\int \mathrm{DOE}\,\mathrm{d}E$, dashed blue, in eV, on the second one, as in the publication. The legend gives $E_\mathrm{band}$, which is the value of the dashed curve at the Fermi level with its sign changed.

The DOE has its own scales because it is 30 to 50 times larger than the COHP: it contains the on-site terms, which are the largest, and its integral starts at the bottom of the window, so it includes the deep core levels even when the figure starts higher. The sign is the one of $-$COHP and of the COBI, so a stabilizing level is on the right. A click on a legend entry hides the curve, as for the other entries. In a notebook, `plot_pdos_cohp_figure(..., show_doe=False)` leaves the fourth panel out. The script `plot_pdos_cohp.py` and the file `cohp_coop.csv` carry the same curves, in the columns `doe`, `idoe`, `cohp_total` and `icohp_total`.

**What the total COHP is, and is not.** It depends on the `cohpGenerator` lines: only the pairs written in `COHPCAR.lobster` are summed, and a pair that belongs to two families is counted once. Its integral is therefore the interatomic part of the band energy for those pairs, not for all the pairs of the cell, and the difference with $E_\mathrm{band}$ is the on-site part plus the pairs that are not listed. In the Ru$_{13}$ adsorbate, $E_\mathrm{band}$ is $-4610$ eV and the ICOHP of the listed pairs is $-107$ eV, so the interatomic bonding is a small part of the band energy, which is mostly the energy of the atomic levels.

**Check.** For Ru$_{13}$ (spin polarized, one k-point), the band energy differs from the sum of the occupied eigenvalues of `EIGENVAL` by 0.02 %, and by 0.3 % for a molecule of ethanoic acid whose `lobsterin` lists only four `cohpGenerator` pairs. The remaining difference comes from the projection (charge spilling) and was not analysed further.

The DOE is mainly useful to understand why a structure is stable or why a contact appears, by comparing the energy-resolved band energy of two phases or two geometries, as in the publication. Since its calculation costs time (see [6.4](#recipe-convergence)), add `DensityOfEnergy` to `lobsterin` only when you need it.

## 7. Using selectlobster in a Jupyter notebook

The module does everything the command does, and gives the results as pandas DataFrames, so a notebook is the natural place to explore a calculation, test a window and draw figures. There are two ways to work.


### 7.1 Run the command from a cell

`main` takes the same options as the command line, as a list of strings, and prints the same report in the output of the cell. In a notebook the terminal report is the default; add `--window` to open the window. It returns the exit code, 0 when everything went well.

```python
from pyphyschemtools.select_lobster import main

main(["-d", "Ru13IC-Ethanoate-H"])                 # full report
main(["-d", "Ru13IC-Ethanoate-H", "--dband-scan"])  # report and d-band scan
```

The control file is searched in the current directory of the notebook first, then in the folder given with `-d`.

### 7.2 Work with the objects

This is the better choice when you want to use the numbers. The cells below follow one calculation from reading to figure.

**Cell 1. Read and analyze.** The directory can also be a `.zip` archive.

```python
from pyphyschemtools.select_lobster import SelectLobster

Ru13L = SelectLobster(
    structure_file="CONTCAR",
    control_file="selectLOBSTER.in",
    lobster_dir="Ru13IC-Ethanoate-H",
)
```

The analysis starts when the object is created. Five timed steps are printed while the files are read and analyzed. Give `auto_run=False` to change a setting first, such as `Ru13L.compute_coop = True`, and call `Ru13L.run()` afterwards. Warnings, for instance about the number of decimals written by LOBSTER, appear in the output of the cell.

**Cell 2. What is in `Ru13L`.**

| Attribute | Content |
|---|---|
| `Ru13L.pdos_profiles` | dict of DataFrames, one per `pdos` or `pdosadd` line in the order of the control file, starting at 1, plus the key `"total"` |
| `Ru13L.cohp_coop_profiles` | dict of DataFrames, one per `cohpGenerator` line, same numbering |
| `Ru13L.charges` | one row per atom, with populations, charge and magnetic moment |
| `Ru13L.fragment_charges` | one row per `pdosadd` fragment, or `None` |
| `Ru13L.cohp_header.e_fermi` | Fermi energy on the absolute scale of the profiles, in eV |

A pDOS DataFrame has the columns `energy`, `dos_alpha` and, for a spin-polarized run, `dos_beta`. The beta DOS is stored with a negative sign, so that it can be plotted below the alpha DOS directly. The band moments of each spin are in `df.attrs["band_metrics"]["alpha"]` and `["beta"]`.

**Cell 3. A figure of your own.** Axis labels follow the quantity / unit convention.

```python
import matplotlib.pyplot as plt

df = Ru13L.pdos_profiles[3]
e_f = Ru13L.cohp_header.e_fermi

fig, ax = plt.subplots(figsize=(4, 6))
ax.plot(df["dos_alpha"], df["energy"] - e_f, label="alpha")
ax.plot(df["dos_beta"], df["energy"] - e_f, label="beta")
ax.set_xlabel("pDOS / states.eV$^{-1}$")
ax.set_ylabel("$E - E_\\mathrm{F}$ / eV")
ax.set_ylim(-10, 6)
ax.legend()
```

**Cell 4. Ready-made figures.**

```python
from pyphyschemtools.select_lobster import plot_pdos_cohp_figure, plot_pdos_cohp_html

# static figure, matplotlib: pDOS sets 3, 8 and 9 and COHP sets 1 to 3
fig, axes = plot_pdos_cohp_figure(Ru13L, pdos_keys=[3, 8, 9], cohp_keys=[1, 2, 3])
# axes is (ax_cohp, ax_cobi, ax_pdos) if COBICAR.lobster is available
# the DOE scales are two more axes, fig.axes[-2:], if DensityOfEnergy.lobster is available; show_doe=False leaves them out
fig.savefig("pdos_cohp.svg")

# the energy window can be given here, e_min and e_max in eV, and then takes precedence over EMIN and EMAX of the control file
# fig, axes = plot_pdos_cohp_figure(Ru13L, pdos_keys=[3], cohp_keys=[1], e_min=-20)

# interactive figure, plotly
plot_pdos_cohp_html(Ru13L, pdos_keys=[3], cohp_keys=[1]).show()
```

**Cell 5. Test a window, as in [6.2](#recipe-dband).**

```python
import pandas as pd
from pyphyschemtools.select_lobster import band_center_scan

offsets = (0, 2, 4, 6)
scan = band_center_scan(df, e_fermi=e_f, emax_offsets=offsets, e_min=-20.0)
pd.DataFrame({
    "E_max - E_F / eV": offsets,
    "alpha / eV": scan["alpha"]["center"],
    "beta / eV": scan["beta"]["center"],
}).round(2)
```

The same text report as `--dband-scan` is available with `format_band_center_scan(Ru13L)`, and the one of `--convergence` with `format_convergence_report(Ru13L)`. Both return a string to `print`.

**Cell 6. One value per atom.** The per-atom band center of the orbitals of a pDOS set, on the occupied states, is the quantity used to color a structure in Jmol. As a table, it can be merged with the charges and used as a descriptor.

```python
bc = pd.DataFrame({
    "atom": range(1, Ru13L.structure.n_atoms + 1),
    "symbol": Ru13L.structure.symbols,
    "bc_alpha / eV": Ru13L.per_atom_band_center_f(3, spin="alpha"),
    "bc_beta / eV": Ru13L.per_atom_band_center_f(3, spin="beta"),
})
bc.merge(Ru13L.charges[["atom", "charge"]], on="atom")
```

<div class="rqE">

An atom without any of the selected orbitals gets the value 0.0, for instance a hydrogen atom when the set selects 4d orbitals. Filter on `symbol` before any statistics.

</div>

**Towards machine learning.** The per-atom band centers, bandwidths, alpha-beta splittings and integrated COHP are compact descriptors of the electronic structure. Collected over a series of structures, they are natural features for a regression of adsorption energies or for a clustering of atoms by electronic environment. Such a model needs dozens of configurations to be meaningful, and the descriptors must all be computed with the same window, which is the point of section [6.2](#recipe-dband).

For the molecular orbitals, the simplest way in a notebook is `main(["-d", "Ru13IC-Ethanoate-H", "--mo"])`.

---

<a id="limitations"></a>
## 8. Limitations

* The following features of the Fortran tool are not ported yet: explicit `alpha` and `beta` selectors in `cohpGenerator`, the average d-band center of the neighbours, and the generalized coordination number.
* The reports of the Fortran tool and of `selectlobster` agree to the printed precision for COHP, pDOS moments, populations and charges. The differences found so far concern the custom-window bandwidth, which `selectlobster` restricts to the chosen window, whereas the Fortran value does not follow it, and a 0.02 eV gap on `BandC_F` for one list-based set.
* Parallelization is not addressed, so very large files are read serially.
* LOBSTER features that appear in its recent versions are only partly parsed: the ICOBI of the pairs, the valences and the oxidation scores are read, whereas the multicenter COBI and the `molecule` keyword for fragment orbitals are not.

---

<a id="references"></a>
## References

References 1 to 4 are the ones the COHP reference page of the Dronskowski group asks to cite for a projected COHP analysis with LOBSTER. Reference 5 describes the later extensions of the program and reference 6 the crystal orbital bond index.

1. R. Dronskowski, P. E. Blöchl (**1993**). Crystal orbital Hamilton populations (COHP). Energy-resolved visualization of chemical bonding in solids based on density-functional calculations. *J. Phys. Chem.* **97**: 8617-8624. [doi](https://doi.org/10.1021/j100135a014)
2. V. L. Deringer, A. L. Tchougréeff, R. Dronskowski (**2011**). Crystal orbital Hamilton population (COHP) analysis as projected from plane-wave basis sets. *J. Phys. Chem. A* **115**: 5461-5466. [doi](https://doi.org/10.1021/jp202489s)
3. S. Maintz, V. L. Deringer, A. L. Tchougréeff, R. Dronskowski (**2013**). Analytic projection from plane-wave and PAW wavefunctions and application to chemical-bonding analysis in solids. *J. Comput. Chem.* **34**: 2557-2567. [doi](https://doi.org/10.1002/jcc.23424)
4. S. Maintz, V. L. Deringer, A. L. Tchougréeff, R. Dronskowski (**2016**). LOBSTER: A tool to extract chemical bonding from plane-wave based DFT. *J. Comput. Chem.* **37**: 1030-1035. [doi](https://doi.org/10.1002/jcc.24300)
5. R. Nelson, C. Ertural, J. George, V. L. Deringer, G. Hautier, R. Dronskowski (**2020**). LOBSTER: Local orbital projections, atomic charges, and chemical-bonding analysis from projector-augmented-wave-based density-functional theory. *J. Comput. Chem.* **41**: 1931-1940. [doi](https://doi.org/10.1002/jcc.26353)
6. P. C. Müller, C. Ertural, J. Hempelmann, R. Dronskowski (**2021**). Crystal orbital bond index: covalent bond orders in solids. *J. Phys. Chem. C* **125**: 7959-7970. [doi](https://doi.org/10.1021/acs.jpcc.1c00718)
7. B. Hammer, J. K. Nørskov (**1995**). Why gold is the noblest of all the metals. *Nature* **376**: 238-240. [doi](https://doi.org/10.1038/376238a0)
8. B. Hammer, J. K. Nørskov (**1995**). Electronic factors determining the reactivity of metal surfaces. *Surf. Sci.* **343**: 211-220. [doi](https://doi.org/10.1016/0039-6028(96)80007-0)
9. B. Hammer, J. K. Nørskov (**2000**). Theoretical surface science and catalysis, calculations and concepts. *Adv. Catal.* **45**: 71-129. [doi](https://doi.org/10.1016/S0360-0564(02)45013-4)
10. (a) L. Cusinato, L. M. Martinez-Prieto, B. Chaudret, I. del Rosal, R. Poteau (**2016**). Theoretical characterization of the surface composition of ruthenium nanoparticles in equilibrium with syngas. *Nanoscale* **8**: 10974-10992. [doi](https://doi.org/10.1039/C6NR01191H); (b) L. Cusinato, I. del Rosal, R. Poteau (**2017**). Shape, electronic structure and steric effects of organometallic nanocatalysts: relevant tools to improve the synergy between theory and experiments. *Dalton Trans.* **46**: 378-395. [doi](https://doi.org/10.1039/C6DT04207D); (c) I.-T. Moraru, L. M. Martinez-Prieto, Y. Coppel, B. Chaudret, L. Cusinato, I. del Rosal, R. Poteau (**2021**). A combined theoretical/experimental study highlighting the formation of carbides on Ru nanoparticles during CO hydrogenation. *Nanoscale* **13**: 6902-6915. [doi](https://doi.org/10.1039/d0nr08735a); (d) L. Mallón, J. Navarro-Ruiz, C. Cerezo-Navarrete, N. Romero, I. del Rosal, J. García-Antón, R. Bofill, L. M. Martínez-Prieto, K. Philippot, R. Poteau, X. Sala (**2025**). Effect of nitrogen and phosphorus doping of reduced graphene oxide in the hydrogen evolution catalytic activity of supported Ru nanoparticles. *ACS Appl. Mater. Interfaces* **17**: 6198-6210. [doi](https://doi.org/10.1021/acsami.4c15547)

11. M. Küpers, P. M. Konze, S. Maintz, S. Steinberg, A. M. Mio, O. Cojocaru-Mirédin, M. Zhu, M. Müller, M. Luysberg, J. Mayer, M. Wuttig, R. Dronskowski (**2017**). Unexpected Ge-Ge contacts in the two-dimensional Ge<sub>4</sub>Se<sub>3</sub>Te phase and analysis of their chemical cause with the density of energy (DOE) function. *Angew. Chem. Int. Ed.* **56**: 10204-10208. [doi](https://doi.org/10.1002/anie.201612121)

For a recent overview of the orbital-based analyses of LOBSTER, see P. C. Müller, L. S. Reitz, D. Hemker, R. Dronskowski (**2025**). Orbital-based bonding analysis in solids. *Chem. Sci.* **16**: 12212-12226. [doi](https://doi.org/10.1039/d5sc02936h)

References 7 to 9 are the ones of the d-band model. Reference 10 gathers four applications to ruthenium and supported nanoparticles, in chronological order, from the group of the author of this tool. Reference 11 introduces the density of energy.

---

<a id="api"></a>
## API reference

```{eval-rst}
.. automodule:: pyphyschemtools.select_lobster
   :members:
   :undoc-members:
   :show-inheritance:
   :no-index:
```
