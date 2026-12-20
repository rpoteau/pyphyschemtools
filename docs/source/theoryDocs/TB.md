# Tight-binding with pybinding: TB.py

**`TB.py` module**

`TB.py` provides the helper functions that sit on top of [pybinding](https://docs.pybinding.site/en/stable/) for tight-binding teaching and research notebooks: density of states on a Monkhorst-Pack mesh with Gaussian or Lorentzian broadening, and reconstruction/visualization of Bloch wavefunctions over a finite supercell, a quantity pybinding does not expand in real space on its own. It is used throughout [`TB.ipynb`](https://github.com/rpoteau/pyPhysChem/blob/main/TB.ipynb), the companion teaching notebook.

* [Quick start](#quick-start)
* [1. Principle](#principle)
* [2. pybinding objects used by TB.py](#objects)
* [3. Density of states](#dos)
* [4. Bloch wavefunctions](#bloch)
* [5. Recipes](#recipes)
* [6. Limitations](#limitations)
* [References](#references)
* [API reference](#api)

---

<a id="quick-start"></a>
## Quick start

```python
import pybinding as pb
from pyphyschemtools.TB import plot_kdosMP, plot_bloch_wavefunction

model = pb.Model(lattice, pb.translational_symmetry())
solver = pb.solver.lapack(model)

plot_kdosMP(solver, lattice, FigName="DOS")
plot_bloch_wavefunction(model, solver, k=[0.0, 0.0], band_index=0, representation="real")
```

---

<a id="principle"></a>
## 1. Principle

### 1.1 The tight-binding method

The tight-binding (TB) method expands the electronic wavefunction on a basis of localized, orthonormal atomic-like orbitals, with Hamiltonian matrix elements that are parametrized rather than computed *ab initio*: an on-site energy $\alpha$ per orbital, and a hopping integral $t$ per pair of neighbouring orbitals. `TB.py` does not build this Hamiltonian itself, pybinding does; it only post-processes what pybinding returns.

### 1.2 Bloch's theorem

For a periodic model (built with `pb.translational_symmetry()`), the eigenstates have the Bloch form

$$\psi_{n\mathbf{k}}(\mathbf{r}) = \sum_{\mathbf{R}} e^{i\mathbf{k}\cdot\mathbf{R}} \sum_{\mu} C_{\mu}^{(n)}(\mathbf{k})\,\varphi_{\mu}(\mathbf{r} - \mathbf{R} - \boldsymbol{\tau}_{\mu})$$

where $\mathbf{R}$ runs over the Bravais lattice, $\mu$ over the orbitals of the unit cell (at positions $\boldsymbol{\tau}_\mu$), and $C_{\mu}^{(n)}(\mathbf{k})$ are the eigenvector coefficients of the Bloch Hamiltonian $H(\mathbf{k})$ at band $n$. pybinding's `Solver.set_wave_vector(k)` diagonalizes $H(\mathbf{k})$ and returns exactly these coefficients (`Solver.eigenvectors`) and eigenvalues $\varepsilon_{n}(\mathbf{k})$ (`Solver.eigenvalues`), for the reference unit cell only: it does not sum the series over $\mathbf{R}$, which is the real-space expansion `bloch_wavefunction` performs (see [section 4](#bloch)).

### 1.3 Density of states on a Monkhorst-Pack mesh

The density of states is

$$g(\varepsilon) = \frac{2}{(2\pi)^{d}} \sum_{n} \int_{\mathrm{BZ}} \delta\left(\varepsilon - \varepsilon_{n}(\mathbf{k})\right)\, d\mathbf{k}$$

`TB.py` approximates the Brillouin-zone integral by a Monkhorst-Pack sum, a regular $N_1 \times N_2$ grid of $\mathbf{k}$-points,

$$\boldsymbol{\kappa} = \sum_{i=1}^{2} \frac{2n_{i} - N_{i} - 1}{2N_{i}}\,\mathbf{b}_{i}, \qquad n_{i} = 1,\ldots,N_{i}$$

with $\mathbf{b}_i$ the reciprocal lattice vectors, and replaces each Dirac delta by a Gaussian or Lorentzian of fixed half-width at half maximum (HWHM).

---

<a id="objects"></a>
## 2. pybinding objects used by TB.py

| Object | Role |
|---|---|
| `pb.Lattice` | primitive vectors, sublattices (position, on-site energy) and hoppings |
| `pb.Model` | a lattice combined with a geometry: periodic (`pb.translational_symmetry()`) or finite (a shape) |
| `pb.solver.lapack(model)` | exact diagonalization solver; `.eigenvalues`/`.eigenvectors` after `.set_wave_vector(k)` |
| `model.system.x/y/z` | real-space positions of the sites stored in the model (the reference unit cell for a periodic model) |
| `model.lattice.vectors` | primitive lattice vectors, as a list of 3-component arrays |

For a finite model (no `pb.translational_symmetry()`), pybinding already gives the real-space eigenstate natively through `model.structure_map(...)` or `Solver.calc_spatial_ldos()`; `TB.py` is not needed for that case.

---

<a id="dos"></a>
## 3. Density of states

### 3.1 Monkhorst-Pack density of states

| Function | Role |
|---|---|
| `norm(V)` | Euclidean norm of a 3-component vector |
| `MK(reciprocal_vectors, nmesh_k)` | builds the Monkhorst-Pack $\mathbf{k}$-point grid |
| `lorentzian`, `gaussian` | single-peak lineshapes, parametrized by their width at half maximum |
| `sum_signals(linspace, peaklist, w, broadening)` | sums one lineshape per eigenvalue |
| `plot_kdosMP(solver, lattice, ...)` | solves the model on the Monkhorst-Pack grid, broadens, plots $E = f(\text{DOS})$, prints the integrated DOS, and optionally locates the Fermi level and shades the occupied states (see [3.2](#fermi)) |
| `plot_kmesh(lattice, nmesh_k, decorate, ...)` | overlays the Monkhorst-Pack mesh on the Brillouin zone, each point folded into the first zone |

The integral of the DOS over all energies, printed by `plot_kdosMP`, must equal the number of bands (one per orbital of the unit cell); a value departing from it signals a mesh (`nmesh_k`) or energy-grid (`nmesh_E`) that is too coarse.

`plot_kmesh` is a visualization aid, independent of the DOS/Fermi-level calculations: it shows how the k-points sampled by `plot_kdosMP`/`fermi_level` sit relative to the Brillouin zone and its high-symmetry points. Because the mesh is generated in the primitive cell of $\mathbf{b}_1,\mathbf{b}_2$ (a parallelogram) rather than directly in the Wigner-Seitz cell (the hexagon, for a hexagonal lattice such as graphene's), each point is folded back into the first Brillouin zone before plotting, using the reciprocal-lattice translation that brings it closest to $\Gamma$. By construction, the Monkhorst-Pack formula never samples $\kappa=\pm\tfrac12$ exactly, so no point ever lands precisely on a zone vertex — this is expected, not a defect of the mesh.

<a id="fermi"></a>
### 3.2 Fermi level and electron occupation

| Function | Role |
|---|---|
| `_sorted_bands_on_mesh(solver, lattice, nmesh_k)` | diagonalizes the model over the Monkhorst-Pack grid and returns every eigenvalue, sorted, together with the number of bands |
| `fermi_level(solver, lattice, n_electrons, nmesh_k, temperature)` | Fermi energy ($T=0$) or chemical potential ($T>0$) for a given electron filling |

Passing `n_electrons` (the number of electrons per unit cell; each $(\text{band}, \mathbf{k})$ state accommodates 2 of them through spin degeneracy) to `plot_kdosMP`, `plot_bloch_wavefunction` or `plot_bloch_wavefunctions_stack` locates the Fermi level through `fermi_level`:

* at $T=0$ (default), it is the midpoint between the highest occupied and lowest virtual state found on the Monkhorst-Pack mesh (mid-gap for an insulator/semiconductor; the energy of the last occupied state if the bands are completely filled) — an order statistic on the sorted, discretized spectrum, so its precision is limited by `nmesh_k`;
* at $T>0$, it is the chemical potential $\mu(T)$ that keeps the total electron count equal to `n_electrons` under Fermi-Dirac occupation,

$$f(\varepsilon) = \frac{1}{\exp\!\left(\dfrac{\varepsilon-\mu}{k_B T}\right)+1}$$

found numerically (`scipy.optimize.brentq`) as the root of $n_{\text{electrons}} = \dfrac{2}{N_{\mathbf k}}\sum_{n,\mathbf k} f\!\left(\varepsilon_{n}(\mathbf k)-\mu\right)$ over the same Monkhorst-Pack mesh.

`plot_kdosMP` draws $E_F$ as a dashed line and shades the occupied states under the DOS curve (weighted by $f(\varepsilon)$ when $T>0$); pass `E_window=(Emin, Emax)` to zoom the energy axis (and rescale the DOS axis accordingly) around a region of interest, e.g. to reveal a small thermal population of the conduction band that is invisible on the full bandwidth (see [5.5](#recipes)). `plot_bloch_wavefunction` and `plot_bloch_wavefunctions_stack` instead tag each state's title `[occ.]`/`[virt.]` according to its energy relative to the $T=0$ Fermi level (`nmesh_k_fermi` sets the mesh resolution used only for this calculation).

---

<a id="bloch"></a>
## 4. Bloch wavefunctions

| Function | Role |
|---|---|
| `bloch_wavefunction(model, solver, k, band_index, n_cells)` | returns the real-space coordinates and complex amplitude $\psi_{n\mathbf{k}}(\mathbf{r})$ of the chosen band, tiled over `n_cells` translations in every lattice-vector direction; fixes the overall gauge so that the eigenvector's largest-amplitude coefficient is real and positive |
| `bond_segments(model, n_cells)` | returns the real-space bonds of the model over the same finite supercell, colored by hopping *family* (not by individual cell-shift direction) and by distance from the reference unit cell |
| `plot_bloch_wavefunction(model, solver, k, ...)` | scatter plot of $\mathrm{Re}(\psi_{n\mathbf{k}})$, $\mathrm{Im}(\psi_{n\mathbf{k}})$, $|\psi_{n\mathbf{k}}|^{2}$ or $\arg(\psi_{n\mathbf{k}})$, with the lattice bonds drawn underneath |
| `plot_bloch_wavefunctions_stack(model, solver, states, ...)` | stacks several Bloch states, ordered by increasing energy, on one shared zero-centered color scale (`bwr_r`), with bonds, optionally arranged in 1 or 2 columns (`n_cols`) |

Both plotting functions also accept `n_electrons` (and `nmesh_k_fermi`), tagging each state's title `[occ.]` or `[virt.]` relative to the Fermi level, exactly as described in [3.2](#fermi).

`k` is given in the same physical units (nm$^{-1}$) as the high-symmetry points already used for `calc_bands` (e.g. $\Gamma$, X, M), not in fractional coordinates. The global phase of a reconstructed eigenvector is otherwise arbitrary, so `bloch_wavefunction` fixes it by rotating the eigenvector such that its largest-amplitude coefficient is real and positive: a fully in-phase (bonding) combination is then always drawn in the same sign convention, rather than with a sign that depends on the solver's internal choices. Only the *relative* phase between sites, not this overall convention, is physically meaningful.

`n_cells` takes a single int only for a 1D model; for a model with several lattice vectors it must be an explicit tuple of matching length (e.g. `n_cells=(3, 3)` for a 2D model). There is no implicit conversion between the two: passing a single int for a multi-dimensional model raises `TypeError`, and a tuple of the wrong length raises `ValueError`.

<div class="rqE">

A finite `n_cells` truncates an infinite sum. The truncation is visible as an artificial decay of $|\psi_{n\mathbf{k}}|$ near the edges of the plotted supercell; increase `n_cells` if the edges of the figure matter for what you want to show.

</div>

### 4.1 Bond colors

`bond_segments` assigns one base color per distinct hopping *family* (one per physically distinct interaction, e.g. nearest-neighbor, second neighbor, etc.), ordered by increasing cell-shift distance: the zero-shift (intra-cell) family is grey, the first periodic family is red, and any further family takes the next color of a qualitative palette. Two hoppings that share the same energy (e.g. the horizontal and vertical nearest-neighbor bonds of a square lattice) are therefore always drawn in the same color, whatever their direction. Within one family, a bond touching the reference (origin) unit cell is drawn in the full base color; a bond between two non-origin cells is the same interaction simply repeated farther away, drawn in a lightened version of that color.

### 4.2 Figure sizing

`plot_bloch_wavefunction` and `plot_bloch_wavefunctions_stack` size their figures from the model's real geometry rather than a fixed figure size:

* a 0.1 nm bond is drawn 0.8 cm long, unless this would make the figure exceed 10 cm in width (per function, or per column when `n_cols=2`) or 24 cm in total height (for the whole stack) — in that case the whole figure is scaled down uniformly, preserving the aspect ratio;
* the frame of each subplot passes exactly through the outermost atoms (no extra margin);
* each atomic-orbital marker has a radius `radius_AO_max` (in nm), 90% of the shortest interatomic distance in the model by default (`radius_AO_max=None`), scaled down with the rest of the figure if the caps above are reached. Pass an explicit value to override the automatic radius.

---

<a id="recipes"></a>
## 5. Recipes

### 5.1 DOS of the hydrogen chains (section D of TB.ipynb)

```python
plot_kdosMP(Hsolver, Hlattice, saveFig_path=saveFig_path, FigName="DOS_H1D")                      # D.1, one atom per cell
plot_kdosMP(Hsolver2, Hlattice2, saveFig_path=saveFig_path, FigName="DOS_H1D_weakerInteraction")  # D.2, larger a, smaller |t|
plot_kdosMP(H2solver, H2lattice, saveFig_path=saveFig_path, FigName="DOS_H1D_2atomsPerCell")      # D.3, two atoms per cell
plot_kdosMP(H2Dsolver, H2Dlattice, saveFig_path=saveFig_path, FigName="DOS_H1D_Peierls")          # D.4, Peierls-distorted chain
```

Reducing $|t|$ (D.2) narrows the band and sharpens the two van Hove singularities at its edges; doubling the unit cell (D.3) folds the same band into two without changing the physics; the Peierls distortion (D.4) opens a gap at the Fermi level, visible as a drop of the DOS between the two sub-bands.

### 5.2 Bonding, nonbonding and antibonding Bloch orbitals

For the undistorted H chain, the bonding state (Γ, band 0), the two degenerate
nonbonding states (zone boundary, bands 0 and 1) and the antibonding state
(Γ, band 1) can be compared on a single figure, stacked by increasing
energy and sharing one zero-centered color scale:

```python
plot_bloch_wavefunctions_stack(
    H2model, H2solver,
    states=[
        ([0], 0),           # bonding
        ([pi/aH2], 0),      # nonbonding (degenerate)
        ([pi/aH2], 1),      # nonbonding (degenerate)
        ([0], 1),           # antibonding
    ],
    labels=["bonding", "nonbonding", "nonbonding", "antibonding"],
    n_cells=2,
    representation="real",
    saveFig_path=saveFig_path,
    FigName="BlochStates_H1D_stack",
)
```

States are automatically sorted by increasing energy from bottom to top,
regardless of the order given in `states`. The bonding state (E = -2 eV)
has every site in phase; the antibonding state (E = +2 eV) alternates sign
from one site to the next; the two nonbonding states (E = 0, zone boundary)
each carry amplitude on only one of the two sublattices, with the other
exactly zero by symmetry. At the zone boundary the two bands are exactly
degenerate (no gap, undistorted chain), so the split between
`band_index=0` and `band_index=1` there is an arbitrary choice of basis
within the degenerate subspace, not a physical bonding/antibonding
distinction; that distinction is only clean at Γ.

### 5.3 Reading the Peierls gap in real space

```python
plot_bloch_wavefunction(H2Dmodel, H2Dsolver, k=[0.5*pi/aH2], band_index=0, representation="abs2")
```

At $k = \pi/(2a)$, where the gap of D.4 is maximal, $|\psi_{nk}|^2$ should be visibly larger on the short (strong-$t$) bond than on the long (weak-$t$) bond: the dimerization that opens the gap in $k$-space is the same one localizing the wavefunction in real space.

---

### 5.4 Graphene's π bands along Γ-K-M-Γ

Section F of `TB.ipynb` builds the honeycomb lattice of graphene and computes its band structure along the path Γ → K → M → Γ, together with the density of states (Exercise F.1). We can now visualize, in real space, the Bloch states at the three special $k$-points of that path, for both π bands, exactly as was done for the diatomic chains in [section 5.2](#recipes):

```python
plot_bloch_wavefunctions_stack(
    Gmodel, Gsolver,
    states=[
        (Gamma, 0),   # bonding, lowest at Γ
        (M, 0),       # saddle point (van Hove singularity)
        (K, 0),       # Dirac point (degenerate)
        (K, 1),       # Dirac point (degenerate)
        (M, 1),       # saddle point (van Hove singularity)
        (Gamma, 1),   # antibonding, highest at Γ
    ],
    labels=["bonding (Γ)", "saddle (M)", "Dirac point", "Dirac point", "saddle (M)", "antibonding (Γ)"],
    n_cells=(3, 3),
    representation="real",
    n_cols=2,
    saveFig_path=saveFig_path,
    FigName="BlochStates_Graphene_stack",
)
```

The three special $k$-points, both π bands at each of them:

* **Γ**: the two atoms of the unit cell, and every translational image of them, combine fully in phase for the lowest band (E = -3|*t*|) and fully out of phase for the highest band (E = +3|*t*|).
* **M**: the saddle point responsible for the van Hove singularity of the DOS (Exercise F.1); its energy, |E| = |*t*|, sits exactly halfway between the Γ and K energies, and the real-space pattern shows a partially bonding/antibonding character.
* **K**: the Dirac point, where the two π bands are degenerate (E = 0). Since any linear combination of two degenerate states is an equally valid eigenstate, the particular pattern shown for `(K, 0)` and `(K, 1)` reflects the solver's arbitrary internal choice of basis, not a physically distinguished pair of states.

With `n_cols=2`, the lower-energy half of the states is drawn in the left column and the upper-energy half in the right column, sharing one colorbar placed in between.

---

### 5.5 Thermal occupation across graphene's Dirac point

```python
plot_kdosMP(Gsolver, Glattice, n_electrons=2, temperature=1000, saveFig_path=saveFig_path, FigName="DOS_Graphene")
plot_kdosMP(Gsolver, Glattice, n_electrons=2, temperature=1000, E_window=(-0.5, 0.5), saveFig_path=saveFig_path, FigName="DOS_Graphene_zoom")
```

With `n_electrons=2` (one π-electron per carbon atom), graphene is exactly half-filled and $E_F$ sits at the Dirac point ($E=0$), where the two π bands touch: graphene is a zero-gap semiconductor, not an insulator. Over the full π-bandwidth ($\pm 3|t| \approx \pm 8.4$ eV), $k_BT$ at 1000 K ($\approx 0.086$ eV) is far too small to show any visible effect. Zooming in with `E_window=(-0.5, 0.5)` reveals it: a small depletion of the shaded (occupied) region just below $E_F$, and a symmetric population just above it — electrons thermally promoted from the valence to the conduction band across a vanishing gap. Because the density of states itself vanishes linearly at the Dirac point ($g(\varepsilon)\propto|\varepsilon|$ in 2D), this thermal population is intrinsically weak, unlike a metal or a narrow-gap semiconductor with van Hove singularities right at the band edges (e.g. the Peierls-distorted chain of [5.1](#recipes)), where the same temperature produces a much more visible effect.

---

<a id="limitations"></a>
## 6. Limitations

* `bloch_wavefunction` reads `model.lattice.vectors` and `model.system.x/y/z` generically, so it works for any 1D or 2D periodic model; it has not been tested on a 3D model.
* The summation over translations is a direct double or triple loop (`itertools.product`); for a large `n_cells` in 2D, memory and plotting time grow as `n_cells**2` times the number of sites in the unit cell.
* Only the magnitude of the orbitals (`phi_mu`) is implicit in the plotted sites; `TB.py` does not draw the actual shape of each atomic orbital, only its coefficient at each site, exactly as pybinding's own `structure_map` does for a finite system.

---

<a id="references"></a>
## References

1. D. Moldovan, B. Jorissen (maintainer), *pybinding-dev*, version 1.0.6, 2025, [https://pypi.org/project/pybinding-dev/](https://pypi.org/project/pybinding-dev/), after the original `pybinding` package by D. Moldovan, M. Anđelković and F. M. Peeters (github.com/dean0x7d/pybinding).
2. R. Hoffmann, *Solids and Surfaces: A Chemist's View of Bonding in Extended Structures*, Wiley-VCH, Weinheim, 1988.
3. E. Canadell, M.-L. Doublet, C. Iung, *Orbital Approach to the Electronic Structure of Solids*, Oxford University Press, Oxford, 2016.
4. H. J. Monkhorst, J. D. Pack, *Special points for Brillouin-zone integrations*, *Phys. Rev. B* **13**, 5188 (1976), [https://doi.org/10.1103/PhysRevB.13.5188](https://doi.org/10.1103/PhysRevB.13.5188).

---

<a id="api"></a>
## API reference

```{eval-rst}
.. automodule:: pyphyschemtools.TB
   :members:
   :undoc-members:
   :show-inheritance:
```