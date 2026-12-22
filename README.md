# Benchmarking machine learning with replicated molecular dynamics labels for polymer electrolytes

Code and derived data for *Benchmarking Machine Learning with Replicated Molecular Dynamics Labels for Polymer Electrolytes*
by F. Hernando-Gallego, D. Vasilev-Vasilev, D. García-Santos, A. Campo-Camacho and A. Gómez-Gómez.
An [earlier preprint](https://doi.org/10.26434/chemrxiv.15010895/v2) used the title
*Reliability of Short Molecular Dynamics Runs as Screening Labels*.

[Version 1.0.23](https://github.com/fhernandogallego/md-label-reliability/releases/tag/v1.0.23)
(22 December 2026) includes 574 new simulations on SCAYLE. The 490-run replicate campaign
includes 40 generator checks on 20 systems and 450 runs on 150 other systems. We compare a
random forest, ridge regression, Tanimoto kNN and a single MD run against the same two-run mean.
The joint holdout excludes all 150 test systems from training. Exploratory checks withhold
each linkage class, match training sizes with random subsets, calibrate the single-run
baseline on separate pairs and repeat the comparison with origin-averaged labels.
The [Zenodo concept record](https://doi.org/10.5281/zenodo.23483460) indexes archived versions.

The analysis uses the public HTP-MD collection of polymer electrolyte simulations (Xie et al., *Nat. Commun.*
2022, 13, 3415; *APL Mach. Learn.* 2023, 1, 046108). Raw trajectories are not redistributed here; the scripts
download what they need from the HTP-MD platform.

## Contents

| Path | What it is |
|---|---|
| `*.py`, `actualizar.sh` | Analysis pipeline. `actualizar.sh` runs every step and regenerates all numbers, tables and figures |
| `resultados/` | Derived results: per-trajectory table, structures (SMILES), per-trajectory caches of the prefix and segment analyses, and one JSON file per analysis |
| `paper/` | LaTeX sources of the manuscript (`manuscript.tex`) and Supplementary Material (`si.tex`). Every number in the text is a macro written by the scripts (`numeros*.tex`, `tabla_*.tex`) |

Main scripts: `analizar_curvas.py` (regime and lag dependence), `incertidumbre.py` and `techo.py` (reliability,
noise ceiling, noise sources), `analizar_prefijos.py`, `referencias.py` and `frontera.py` (truncated
trajectories, stopping rules, cost-error frontier), `segmentos.py` (aging within runs), `ralentizacion.py` (what slows down with the lithium: anion, polymer
and energy relaxation), `solvatacion.py` (local polymer environment of lithium and ion aggregation), `asignacion.py` and
`validacion_asignacion.py` (adaptive replicate allocation and its check on real runs), `objetivo_largo.py` (Gaussian long-run-target sensitivity scenarios and approximate detectability), `ampliacion.py` (pilot extension at 393 K and in a 2×2×2 box), `replicas_propias.py` (independent replicate campaign), `ml_replicas_propias.py` (random forest against the campaign's runs), `transferencia.py` (linkage exclusions and baseline calibration), `figura_transferencia.py` (paired contrasts and tables), `ruido_quimica.py` (monomer chemistry and run-to-run noise, using the linkage rules in `enlaces.py`), `ml_demo.py`
(random forest against the noise ceiling), `generalidad.py` (the same analyses for the anion diffusivity and the ionic conductivity), `toc.py` (table-of-contents graphic);
`comun.py` holds the shared random seed. Script comments are in Spanish.

## Paired prediction benchmark

The [prediction file](resultados/transferencia_predicciones.csv) has one row per held-out
polymer. The prefixes *extremos* and *medio* identify end-point and origin-averaged log
diffusivity. The columns *md*, *cal* and *ref* are the original simulation, the calibrated
original and the mean of two re-equilibrated runs. For each model *base* uses all training
systems, *fuera* excludes the test linkage and *control1* through *control5* are size-matched
random subsets for the end-point comparison. The [summaries](resultados/transferencia.json)
average the five metrics, keeping the polymer as the resampling unit. Each interval conditions
on the trained models. The linkage split tests the marked junction. Other motifs can overlap.

The *etiqueta1* through *etiqueta5* subsets also match training-label counts by decile.
The excluded forest uses five seeds including the original fit. The *calsin* column
excludes historical calibration pairs with the test linkage. The JSON reports the paired
increase in MAE relative to calibration on all classes (*mae_calsin_menos_cal*) and
within-linkage Spearman contrasts for the forest (*por_enlace*, *spearman*).
Ranks are recomputed with average ties in each of 2,000 paired system resamples.
These exploratory intervals condition on the fits and exclude multiplicity adjustments.

## Reproducing the results

The primary statistical population is one original 5 ns label per screening system, excluding
literature polymers and the system available only as a replica. The broader collection is retained
as a sensitivity analysis. Allocation targets the expected short-run label, not equilibrium transport.
The fingerprint model is compatible with an uncertain noise ceiling; saturation is not established.
The squared model correlation is a conditional diagnostic. The pooled reliability and its interval come
from the replicate pairs, independently of this diagnostic. Long-run-target oracle recall is a Monte Carlo mean
under the specified Gaussian model. The detectability calculation is a descriptive normal-threshold
approximation, not calibrated power of the actual bootstrap test. Four larger-box systems do not
establish size equivalence or a general preference for replication over increasing box size.

The public repository is the reproducibility companion for the manuscript. Development
notes, original acquisition exports and HPC working directories are maintained separately.
Only reviewed publication inputs, analysis code and manuscript artifacts belong here; this
working tree must not be overwritten by a bulk export from the internal repository.

The conductivity input now covers all 6,270 published trajectory IDs. Source hashes, reported
units and upstream terms are recorded in `resultados/conductividad_procedencia.json` and
[resultados/README_fuentes.md](resultados/README_fuentes.md). HTP-MD source material retains its
CC BY-NC 4.0 terms; the authors' data license does not replace them.

The SCAYLE pilot is complete: 50 new runs in 10 systems, plus 20 original/replica control labels
in `resultados/etiquetas_piloto.csv`. One annealed run failed during melting and was repeated
with a new velocity seed. `piloto.py` recalculates the estimates and 2,000 system-bootstrap
intervals, checks the HTP-MD controls, and compares every result with the authors' reference
summary (agreement within 1e-12). `verificar_resultados.py` also reproduces the random system
selection. The raw pilot trajectories are not needed for this compact-input analysis.
This small protocol check does not validate adaptive allocation or resolve a structural variance component.

The pilot extension added 34 simulations, comprising 20 at 393 K, eight in larger boxes
and six generator checks in three systems. The extension file also contains the original
pilot controls. Only additional runs count toward the total of 574.

The independent replicate campaign is complete: 490 new runs on SCAYLE. A seed fixed before the runs
(20261212) drew 20 platform-replicated systems to check our structure generator and 150 screening systems
without a platform replica; each of the latter has one run with new velocities and two from new
structures (ions redeposited at random, then the platform's equilibration script). The labels and their
HTP-MD controls are in `resultados/etiquetas_campana.csv`. `replicas_propias.py` re-draws both samples from
the seed, checks that the labels belong to them, and recalculates the noise, reliability (own, platform and
combined), correlation ceiling and structural share with system-bootstrap intervals. Two runs from new
structures failed after deposition and were repeated with new deposition seeds only. The campaign checks
the noise used to calibrate the allocation policies. Policy savings are simulated.

### From compact inputs (no raw trajectories or network access)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./actualizar.sh
```

This reads `resultados/tabla_por_trayectoria.csv`, `estructuras.csv`, `conductividad.csv`,
`etiquetas_piloto.csv`, `etiquetas_ampliacion.csv`, `etiquetas_campana.csv`,
and the published per-trajectory caches. It recomputes reliability, models, calibrated campaigns,
tables, macros and figures, including the pilot bootstrap intervals, and compiles `paper/si.pdf`
and `paper/manuscript.pdf` if TeX is installed.
Run logs are saved outside the repository in a temporary directory; errors stop the pipeline and
print their log. `HTPMD_PYTHON` can select an existing Python interpreter.

`./actualizar.sh --reuse-campaigns` redraws allocation results from saved Monte Carlo campaigns
instead of repeating that expensive simulation. It checks that their population size and calibrated
reliability match the current analysis. Other analyses are still recomputed. For a complete scientific
recomputation use the default command.

Small-input checks can also be run directly:

```bash
.venv/bin/python -m unittest discover -s tests
.venv/bin/python verificar_resultados.py
```

`--sin-conductividad` remains an explicit diagnostic mode for an analysis limited to ion
diffusivities; it is not the complete release used for the manuscript.

### Recomputing trajectory-level inputs

The raw trajectories are not included. Their download and processing requires several hundred GB.
The acquisition scripts use the public HTP-MD API; its availability is an external dependency.
Start from a CSV export of the HTP-MD interface (`Sample ID` and
`Li-ion Conductivity (S/cm)` columns). Import the conductivity values without converting their
reported units:

```bash
.venv/bin/python importar_conductividad.py /path/to/molality-vs-conductivity.csv
```

The importer verifies coverage of all published trajectory IDs, records the source file hash and
writes `resultados/conductividad.csv`. For acquisition, retain the original export at
`data/molality-vs-conductivity.csv`, then run `descargar_curvas.py`, `descargar_rutas.py`, and
`descargar_meta.py`; `extraer_iones.py --largas` extracts long-run trajectories. The analysis rejects
an incomplete set of downloaded MSD curves rather than overwriting the published population.
Trajectory-derived caches retain their original preprocessing. Polymer-contact caches use inconsistent
atom-type selections and are archived for transparency; they are not interpreted as coordination shells.

To compile the documents alone:

```bash
cd paper
pdflatex -halt-on-error si
pdflatex -halt-on-error si
pdflatex -halt-on-error manuscript
bibtex manuscript
pdflatex -halt-on-error manuscript
pdflatex -halt-on-error manuscript
```

## License

Code: MIT (`LICENSE`). Original author contributions: CC BY 4.0 (`LICENSE-data`), subject to
upstream rights. The HTP-MD conductivity input retains CC BY-NC 4.0. Please cite the paper
and HTP-MD sources and retain the source notices when reusing the data.
