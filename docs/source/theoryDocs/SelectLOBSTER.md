# LOBSTER post-processing: selectLOBSTER

**`lobster_select.py` module and `selectlobster` command**

`selectlobster` reads the output of [LOBSTER](https://schmeling.ac.rwth-aachen.de/cohp/) and turns it into the numbers and figures one actually needs: integrated COHP of chosen bonds, projected densities of states (pDOS) of chosen atoms and orbitals, band centers and widths, atomic charges, magnetic moments, and molecular orbitals that Jmol can display. It is the Python successor of the Fortran tool `selectLOBSTER`, with the same control file, and works both in a Jupyter notebook and from a terminal.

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

<a id="quick-start"></a>
## Quick start

Go to the folder that contains the LOBSTER output files, the structure file and a control file named `selectLOBSTER.in`, then run:

```bash
selectlobster
```

In a Jupyter notebook the same analysis is two lines, see [section 7](#python-api):

```python
from pyphyschemtools.lobster_select import main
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

<div class="rqE">

`selectlobster` looks for `selectLOBSTER.in` first in the **current directory** and only then in the folder given with `-d`. A forgotten control file of another system in the current directory therefore takes precedence. Run it from the data folder, or pass the file explicitly with `-c`.

</div>

---

<a id="principle"></a>
## 1. Principle

### 1.1 What LOBSTER provides

A plane-wave calculation, here with VASP, gives delocalized wavefunctions. LOBSTER projects them onto a local basis of Slater-type orbitals, which restores chemical language: atom and orbital resolved densities of states, crystal orbital Hamilton populations (COHP), Mulliken and Löwdin charges. The method and its successive versions are described in references [2] to [6].

The projected COHP of an orbital pair $\mu\nu$ weights the density of states by the Hamiltonian matrix element,

$$\mathrm{pCOHP}_{\mu\nu}(E) = H_{\mu\nu} \sum_{j,\mathbf{k}} w_{\mathbf{k}}\, \mathrm{Re}\left(c^{*}_{\mu,j\mathbf{k}}\, c_{\nu,j\mathbf{k}}\right)\, \delta\left(\varepsilon_{j}(\mathbf{k}) - E\right)$$

where $c_{\mu,j\mathbf{k}}$ are the LCAO coefficients and $w_{\mathbf{k}}$ the k-point weights. LOBSTER writes the COHP so that negative values indicate bonding and positive values antibonding contributions, and the energy axis is shifted so that the Fermi level lies at 0 eV. The energy integral up to the Fermi level, ICOHP, is a measure of bond strength. The original COHP idea is due to Dronskowski and Blöchl [1].

### 1.2 What selectlobster adds

LOBSTER writes one profile per atom pair and per atom. Real systems, such as a nanoparticle with a ligand shell, contain hundreds of them. `selectlobster` does the bookkeeping:

* it **selects** the interactions by distance and by atom type, with optional core or surface filtering, and sums or averages them;
* it **integrates** the selected COHP and pDOS profiles up to the Fermi level;
* it computes the **band center** and **bandwidth** of any pDOS, per spin channel;
* it **adds** pDOS sets into fragments and counts electrons, charges and magnetic moments per fragment;
* it checks the **numerical convergence** of the energy grid;
* it exports **molecular orbitals** in a format Jmol reads.

### 1.3 Band center and bandwidth

For a pDOS $\rho(E)$ on an energy window $[E_1, E_2]$, the band center is the first moment and the bandwidth the second central moment,

$$\varepsilon_{c} = \frac{\int_{E_1}^{E_2} E\,\rho(E)\,\mathrm{d}E}{\int_{E_1}^{E_2} \rho(E)\,\mathrm{d}E}, \qquad W^{2} = \frac{\int_{E_1}^{E_2} \left(E-\varepsilon_{c}\right)^{2}\rho(E)\,\mathrm{d}E}{\int_{E_1}^{E_2} \rho(E)\,\mathrm{d}E}$$

The bandwidth is therefore printed in eV<sup>2</sup>. The d-band center of a transition metal surface is the descriptor of the d-band model of Hammer and Nørskov, which relates trends in adsorption energies to the position of the d band [7, 8, 9].

The report uses three kinds of values:

| Label | Meaning |
|---|---|
| `BandC_F`, `BandW_F0` | moments computed on the part of the profile up to the Fermi level, that is on the occupied states |
| `BandC_F0` | `BandC_F` with the Fermi level taken as the energy origin |
| `Custom window` | moments on a window you choose with `SET_EMIN`, `SET_EMAX`, `INT` or `SEARCH4`, see [3.3](#pdos-windows) |

<div class="rqE">

**The choice of the window matters.** The occupied states alone give a center that is lower than the center of the whole d band, because the unoccupied part of the band is left out. In the Ru<sub>13</sub> example below the gap is 0.7 eV for alpha and 1.3 eV for beta. Section [6.2](#recipe-dband) shows how to find the upper limit from which the center is converged, and why it differs between spin channels.

</div>

---

<a id="input-files"></a>
## 2. Input files

| File | Content | Required for |
|---|---|---|
| `DOSCAR.lobster` | pDOS of every atom and orbital | `pdos`, `pdosadd` |
| `COHPCAR.lobster`, `ICOHPLIST.lobster` | pCOHP profiles and their integrals | `cohpGenerator` |
| `COOPCAR.lobster`, `ICOOPLIST.lobster` | pCOOP profiles and their integrals | option `--coop` |
| `CHARGE.lobster` | Mulliken and Löwdin charges | atomic population table |
| `CONTCAR` or `CONTCAR.xyz` | structure, VASP or plain xyz, detected automatically | all analyses |
| `CoreSurfaceAtoms.dat` | list of core and surface atoms | selectors `core` and `surface` |
| `selectLOBSTER.in` | control file | all analyses |

A native VASP structure file needs `pymatgen` or `ase`. The LOBSTER directory can also be given as a `.zip` archive, and the individual files may be gzip-compressed. `CoreSurfaceAtoms.dat` is picked up automatically when it sits in the LOBSTER directory.

For the molecular orbitals, `lobsterin` must contain `writeBasisFunctions`, `printLCAORealSpaceWavefunction` and `writeMatricesToFile`, and VASP's `EIGENVAL` must be present. See [6.5](#recipe-mo).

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
| `GAUSSIAN width` | Gaussian width in eV, used for the smearing window above the Fermi level |
| `Zeff symbol value` | number of valence electrons of an element, used to compute charges |
| `EMIN`, `EMAX` | energy range of the plots |

### 3.2 `pdos`

```text
pdos [(n)] from i to j  OA n orbital_1 ... orbital_n  [options]
pdos [(n)] list N i1 i2 ... iN  OA n orbital_1 ... orbital_n  [options]
pdos [(n)] surface | core  OA n orbital_1 ... orbital_n  [options]
```

The atoms are selected by an index range, by an explicit list, or by the `surface` and `core` keywords. `OA n` is followed by exactly n orbital names as LOBSTER writes them, for example `4d_xy 4d_x^2-y^2 4d_yz 4d_xz 4d_z^2`. The optional `(n)` label is the set number of the Fortran tool and is not used.

| Option | Effect |
|---|---|
| `color value`, `legend "text"` | style of the curve |
| `alpha value` | opacity of the filled area, from 0 to 100 |
| `BC` | print the band center of this set |
| `plotC`, `plotW` | write the per-atom band center, respectively bandwidth, files used by the Jmol color scripts |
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

### 3.4 `pdosadd`

```text
pdosadd 1 2 3 color #d62728 legend "Ru13" alpha 30
```

adds the pDOS sets 1, 2 and 3 into one fragment. The report gives for each fragment the electron count, the charge and, for spin-polarized runs, the magnetic moment. When `CHARGE.lobster` is present, the charges are cross-checked against LOBSTER's own Mulliken charges.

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
from pyphyschemtools.lobster_select import AtomStructure

st = AtomStructure.from_file("CONTCAR")
n_ru = st.neighbor_counts("H", "Ru", 2.1)       # Ru neighbors of each H, within 2.1 A
hydrides = {i + 1: int(n) for i, n in enumerate(n_ru) if st.symbols[i] == "H"}
```

`neighbor_counts(center, neighbor, r_max)` returns one integer per atom, zero for the atoms that are not of element `center`. Such counts, together with the ICOHP of each selection, are natural geometric descriptors to place next to electronic ones when building a machine-learning model.

---

<a id="command-line"></a>
## 4. Command line

```text
selectlobster [-d DIR] [-c CONTROL] [-s STRUCTURE] [--core-surface FILE]
              [-l [LOG]] [-p] [--coop] [--dband-scan] [--convergence]
              [--mo] [--pmo] [--tmo THRESHOLD] [--mo-file NAME]
              [--diff REACTIONS | REF SYSTEM [SYSTEM ...]] [--reactions FILE]
```

| Option | Effect |
|---|---|
| `-d`, `--lobster-dir` | folder or `.zip` archive with the LOBSTER files, default: current directory |
| `-c`, `--control` | control file, default `selectLOBSTER.in` |
| `-s`, `--structure` | structure file, default `CONTCAR` |
| `--core-surface` | core and surface file, default `CoreSurfaceAtoms.dat` when present |
| `-l`, `--log` | also write the report in a log file |
| `-p`, `--plots` | write an interactive HTML plot, a combined SVG figure and the editable Python script that draws it |
| `--coop` | read and integrate COOP too |
| `--dband-scan` | band center of every pDOS set as a function of the upper limit, per spin, see [6.2](#recipe-dband) |
| `--convergence` | numerical diagnostics of the energy grid, see [6.4](#recipe-convergence) |
| `--mo`, `--pmo`, `--tmo`, `--mo-file` | molecular orbitals, see [6.5](#recipe-mo) |
| `--diff`, `--reactions` | compare systems with a reference, see [6.6](#recipe-diff) |

---

<a id="outputs"></a>
## 5. Output files

All files are written in the LOBSTER directory.

| File | Content |
|---|---|
| `pdos.csv` | one energy column, then one column per pDOS set and spin |
| `cohp_coop.csv` | one energy column, then one column per COHP set |
| `charges.dat`, `fragment_charges.dat` | atomic and fragment populations, charges and magnetic moments |
| `CHARGESM.dat`, `CHARGESL.dat` | per-atom Mulliken and Loewdin charges read from `CHARGE.lobster`, one value per line, to color a structure in Jmol (written only if `CHARGE.lobster` is present) |
| `charges-LOBSTER.dat`, `bcNNNF.dat`, `bcNNNF-EF.dat` | per-atom charges from the pDOS integration and per-atom band centers, to color a structure in Jmol |
| `pdos_cohp.html`, `pdos_cohp.svg`, `plot_pdos_cohp.py` | with `-p` |
| `MOs_K-001.mlf` | with `--mo`, molecular orbitals in Molden format for Jmol |

The report ends with a recall of the Jmol commands that use the `.dat` files. The Python script written with `-p` reads the two CSV files, so a figure can be restyled without rerunning the analysis. Axes follow the convention quantity / unit, for example $E - E_\mathrm{F}$ / eV.

---

<a id="recipes"></a>
## 6. Recipes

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

For two-spin runs, every quantity of the pDOS report is given for alpha and beta separately, followed by the beta minus alpha difference of the band centers. The beta DOS is stored with a negative sign in `pdos.csv`, as in the plots. The atomic population table includes the magnetic moment per atom, and the fragment table the magnetic moment per fragment.

<a id="recipe-convergence"></a>
### 6.4 Numerical convergence

```bash
selectlobster --convergence
```

The report lists the energy window actually used by LOBSTER, the energy step, the Gaussian smearing read from `lobsterout` or `lobsterin`, the ratio of the two, the number of decimals, the number of electrons that lie below the window, and for each COHP directive the gap between the recomputed and the analytic ICOHP. It then prints warnings.

Since LOBSTER 5.0 the integrals of `ICOHPLIST.lobster` are analytic, so they do not depend on the step. The integrals of `selectlobster` are recomputed from the profiles and do depend on it, and so do band centers and bandwidths. Their gap to the analytic value measures how much the discretization and the window affect your numbers.

A protocol to test the sensitivity of a system, for example for a first series of calculations:

1. Set `gaussianSmearingWidth` to 0.1 in `lobsterin` and `GAUSSIAN 0.1` in the control file, so that the same width is used by both tools.
2. Set `useDecimalPlaces` to 7.
3. Choose `COHPstartEnergy` deep enough to contain all the electrons of the basis, and `COHPendEnergy` a few eV above the Fermi level.
4. Run LOBSTER with an increasing number of points, `COHPsteps`, for example 2800, 7000 and 14000 for a 75 eV window.
5. Run `selectlobster --convergence` on each and stop when the gap between `calc` and `read` is below about 0.05 %.

The criterion of one third between the step and the Gaussian width is an empirical rule of thumb used by the report for its warnings. It is not a criterion given by LOBSTER.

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

The `reactions.in` file lists the systems and, for each one, the reaction that forms it from a substrate. The substrate is the first term of the reaction, and its folder is the reference of that system. All differences are system minus reference. A system folder is a complete calculation, with the LOBSTER files and the OUTCAR. The control file is written once, with the atom numbers of the system, and is looked for in the current directory and then in the first reference folder. A fragment whose atoms have no counterpart in a reference, such as the adsorbate in a bare cluster, shows `nan` for that reference. The `pdosadd` sets define the fragments, and the pDOS sets with `plotC` give the band centers. The sets are resolved with the numbering of the system and carried to the reference through the atom map, so that the same control file serves for all the references.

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
| Band centers | mean band center relative to $E_\mathrm{F}$ over the matched atoms of each `plotC` set |
| Contacts | for each `cohpGenerator` line, the change of the summed $-\mathrm{ICOHP}$ over the contacts present in both systems, then the contacts that only exist in the system and those that only exist in the reference |

A contact is identified by its two matched atoms and its rank by distance among the contacts between the same two atoms. Contacts with an unmatched atom count as new. The energies are taken relative to the Fermi level of each calculation, so a change of a band center includes the shift of the Fermi level.

**Files**, all written in the current directory, with the name of the system folder as label:

| File | Content |
|---|---|
| `diff_<label>_atoms.dat` | per atom of the system: its number in the system and in the reference, and the differences |
| `diff_<label>_pairs.dat` | per contact, the distances, the $-\mathrm{ICOHP}$ in both systems and the difference |
| `dCHARGESM_<label>.dat`, `dCHARGESL_<label>.dat`, `dMAGMOM_<label>.dat`, `dBCnnn_<label>.dat` | one value per atom of the system, in its own order, for Jmol; atoms without counterpart get 0 |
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

---

<a id="python-api"></a>
## 7. Using selectlobster in a Jupyter notebook

The module does everything the command does, and gives the results as pandas DataFrames, so a notebook is the natural place to explore a calculation, test a window and draw figures. There are two ways to work.

### 7.1 Run the command from a cell

`main` takes the same options as the command line, as a list of strings, and prints the same report in the output of the cell. It returns the exit code, 0 when everything went well.

```python
from pyphyschemtools.lobster_select import main

main(["-d", "Ru13IC-Ethanoate-H"])                 # full report
main(["-d", "Ru13IC-Ethanoate-H", "--dband-scan"])  # report and d-band scan
```

The control file is searched in the current directory of the notebook first, then in the folder given with `-d`.

### 7.2 Work with the objects

This is the better choice when you want to use the numbers. The cells below follow one calculation from reading to figure.

**Cell 1. Read and analyze.** The directory can also be a `.zip` archive.

```python
from pyphyschemtools.lobster_select import LobsterSelect

run = LobsterSelect(
    structure_file="CONTCAR",
    control_file="selectLOBSTER.in",
    lobster_dir="Ru13IC-Ethanoate-H",
)
run.run()
```

Five timed steps are printed while the files are read and analyzed. Warnings, for instance about the number of decimals written by LOBSTER, appear in the output of the cell.

**Cell 2. What is in `run`.**

| Attribute | Content |
|---|---|
| `run.pdos_profiles` | dict of DataFrames, one per `pdos` or `pdosadd` line in the order of the control file, starting at 1, plus the key `"total"` |
| `run.cohp_coop_profiles` | dict of DataFrames, one per `cohpGenerator` line, same numbering |
| `run.charges` | one row per atom, with populations, charge and magnetic moment |
| `run.fragment_charges` | one row per `pdosadd` fragment, or `None` |
| `run.cohp_header.e_fermi` | Fermi energy on the absolute scale of the profiles, in eV |

A pDOS DataFrame has the columns `energy`, `dos_alpha` and, for a spin-polarized run, `dos_beta`. The beta DOS is stored with a negative sign, so that it can be plotted below the alpha DOS directly. The band moments of each spin are in `df.attrs["band_metrics"]["alpha"]` and `["beta"]`.

**Cell 3. A figure of your own.** Axis labels follow the quantity / unit convention.

```python
import matplotlib.pyplot as plt

df = run.pdos_profiles[3]
e_f = run.cohp_header.e_fermi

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
from pyphyschemtools.lobster_select import plot_pdos_cohp_figure, plot_pdos_cohp_html

# static figure, matplotlib: pDOS sets 3, 8 and 9 and COHP sets 1 to 3
fig, axes = plot_pdos_cohp_figure(run, pdos_keys=[3, 8, 9], cohp_keys=[1, 2, 3])
fig.savefig("pdos_cohp.svg")

# interactive figure, plotly
plot_pdos_cohp_html(run, pdos_keys=[3], cohp_keys=[1]).show()
```

**Cell 5. Test a window, as in [6.2](#recipe-dband).**

```python
import pandas as pd
from pyphyschemtools.lobster_select import band_center_scan

offsets = (0, 2, 4, 6)
scan = band_center_scan(df, e_fermi=e_f, emax_offsets=offsets, e_min=-20.0)
pd.DataFrame({
    "E_max - E_F / eV": offsets,
    "alpha / eV": scan["alpha"]["center"],
    "beta / eV": scan["beta"]["center"],
}).round(2)
```

The same text report as `--dband-scan` is available with `format_band_center_scan(run)`, and the one of `--convergence` with `format_convergence_report(run)`. Both return a string to `print`.

**Cell 6. One value per atom.** The per-atom band center of the orbitals of a pDOS set, on the occupied states, is the quantity used to color a structure in Jmol. As a table, it can be merged with the charges and used as a descriptor.

```python
bc = pd.DataFrame({
    "atom": range(1, run.structure.n_atoms + 1),
    "symbol": run.structure.symbols,
    "bc_alpha / eV": run.per_atom_band_center_f(3, spin="alpha"),
    "bc_beta / eV": run.per_atom_band_center_f(3, spin="beta"),
})
bc.merge(run.charges[["atom", "charge"]], on="atom")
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
* LOBSTER features that appear in its recent versions, such as COBI, valences and oxidation scores, or the `molecule` keyword for fragment orbitals, are not parsed.

---

<a id="references"></a>
## References

References 1 to 4 are the ones the COHP reference page of the Dronskowski group asks to cite for a projected COHP analysis with LOBSTER. Reference 5 describes the later extensions of the program and reference 6 the crystal orbital bond index.

1. R. Dronskowski, P. E. Blöchl, Crystal orbital Hamilton populations (COHP). Energy-resolved visualization of chemical bonding in solids based on density-functional calculations, *J. Phys. Chem.* **1993**, *97*, 8617-8624. DOI: 10.1021/j100135a014
2. V. L. Deringer, A. L. Tchougréeff, R. Dronskowski, Crystal orbital Hamilton population (COHP) analysis as projected from plane-wave basis sets, *J. Phys. Chem. A* **2011**, *115*, 5461-5466. DOI: 10.1021/jp202489s
3. S. Maintz, V. L. Deringer, A. L. Tchougréeff, R. Dronskowski, Analytic projection from plane-wave and PAW wavefunctions and application to chemical-bonding analysis in solids, *J. Comput. Chem.* **2013**, *34*, 2557-2567. DOI: 10.1002/jcc.23424
4. S. Maintz, V. L. Deringer, A. L. Tchougréeff, R. Dronskowski, LOBSTER: A tool to extract chemical bonding from plane-wave based DFT, *J. Comput. Chem.* **2016**, *37*, 1030-1035. DOI: 10.1002/jcc.24300
5. R. Nelson, C. Ertural, J. George, V. L. Deringer, G. Hautier, R. Dronskowski, LOBSTER: Local orbital projections, atomic charges, and chemical-bonding analysis from projector-augmented-wave-based density-functional theory, *J. Comput. Chem.* **2020**, *41*, 1931-1940.
6. P. C. Müller, C. Ertural, J. Hempelmann, R. Dronskowski, Crystal orbital bond index: covalent bond orders in solids, *J. Phys. Chem. C* **2021**, *125*, 7959-7970. DOI: 10.1021/acs.jpcc.1c00718
7. B. Hammer, J. K. Nørskov, Why gold is the noblest of all the metals, *Nature* **1995**, *376*, 238-240. DOI: 10.1038/376238a0
8. B. Hammer, J. K. Nørskov, Electronic factors determining the reactivity of metal surfaces, *Surf. Sci.* **1995**, *343*, 211-220. DOI: 10.1016/0039-6028(96)80007-0
9. B. Hammer, J. K. Nørskov, Theoretical surface science and catalysis, calculations and concepts, *Adv. Catal.* **2000**, *45*, 71-129.

For a recent overview of the orbital-based analyses of LOBSTER, see P. C. Müller, L. S. Reitz, D. Hemker, R. Dronskowski, Orbital-based bonding analysis in solids, *Chem. Sci.* **2025**, *16*, 12212-12226. DOI: 10.1039/d5sc02936h

References 7 to 9 are the ones of the d-band model. The DOI of reference 5 was not checked and is therefore not given, and reference 9 has no DOI here for the same reason.

---

<a id="api"></a>
## API reference

```{eval-rst}
.. automodule:: pyphyschemtools.lobster_select
   :members:
   :undoc-members:
   :show-inheritance:
```
