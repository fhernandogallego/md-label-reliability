# Sources and reuse notices

## HTP-MD conductivity input

`conductividad.csv` is a compact input table, not a new conductivity calculation. It selects the
trajectory identifier and reported conductivity from the HTP-MD interface export obtained on
6 October 2026, aligns rows with `tabla_por_trayectoria.csv`, and preserves numerical values in
the reported S/cm units. All 6,270 trajectory IDs are covered, including independent replicas
and long runs. The original molality column is not needed by this analysis and is omitted.

Original export SHA-256:
`7d22950a792dd89cf14350d9045d8ae8eb4e2f12d8499cf63396d42b45e119b5`.
The machine-readable record is `conductividad_procedencia.json`.

The source is [HTP-MD](https://www.htpmd.matr.io/). The [official dataset page](https://data.matr.io/htp/)
identifies its license as [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
This third-party input retains those terms; the repository's CC BY 4.0 notice for the authors'
original contributions does not relicense the source data. No unit conversion is applied, and
using the reported units is not an independent validation of absolute conductivity accuracy.

Please cite Toyota Research Institute / MIT and:

- Xie et al., *Nature Communications* 13, 3415 (2022), DOI [10.1038/s41467-022-30994-1](https://doi.org/10.1038/s41467-022-30994-1).
- Xie et al., *APL Machine Learning* 1, 046108 (2023), DOI [10.1063/5.0160937](https://doi.org/10.1063/5.0160937).

## SCAYLE pilot

`etiquetas_piloto.csv` contains 70 rows in 10 screening systems: 50 new 5 ns production runs
(one re-run, two new-velocity runs and two annealed preparations per system), plus the 20
original/replica HTP-MD control labels. `extremos` and `medio` are natural logarithms of lithium
diffusivity in angstrom^2/ns, for the end-point and origin-averaged (lag T/2) estimators;
`T_ns` is production duration in ns. The authors supplied this table in private-source commit
`bedfdfe`; its bytes and the authors' summary are preserved, with SHA-256 hashes in
`piloto_scayle_procedencia.json`. The HTP-MD controls retain the source notices above.

All 50 planned runs are complete. One annealed run (`9-0-413643629-0`, `rec2`) failed during
melting and was repeated with a new velocity seed; this table includes the completed replacement.

`piloto.py` recalculates `piloto_scayle.json` and the manuscript macros from the labels, using
2,000 percentile bootstrap resamples by system (seed 20261014). It preserves all modes within
each resampled system and compares every estimate and interval endpoint with the unmodified
author-supplied `piloto_scayle_referencia.json` (absolute tolerance 1e-12). It also checks the
control labels against `tabla_por_trayectoria.csv`; `verificar_resultados.py` reproduces the
random selection (seed 20261104) among the 92 eligible screening systems.

For the annealed and HTP-MD pair intervals, dispersion is RMS(pair difference)/sqrt(2), which
includes any systematic pair shift. The separately reported `sd_total_htpmd_mismos_sistemas`
uses the centered sample SD of pair differences/sqrt(2). The same-structure estimate is the
square root of the mean within-system sample variance. These distinct statistics reproduce
the original pilot analysis; they are not interchangeable variance-component estimates.

The raw pilot trajectories are not redistributed. The compact labels suffice to reproduce the
reported statistics, but do not independently validate trajectory processing. This small protocol
check does not validate adaptive allocation or identify an irreducible structural variance component.

## SCAYLE pilot extension

`etiquetas_ampliacion.csv` holds per-run labels (ln D in Å²/ns, end-point and origin-averaged at
T/2) for runs that reuse the pilot starting structures: two runs at 393 K in each of the 10 pilot
systems, two runs in a 2×2×2 replicated box in 4 of them, and two runs from structures generated
with the HTP-MD equilibration protocol in 3 of them (used only in the generator check of the
replicate campaign below). It also repeats
the HTP-MD control labels of those systems. `ampliacion.py` computes the ratios, dynamic-noise
estimates and system-bootstrap intervals (`ampliacion.json`, `paper/numeros_ampliacion.tex`).
With these sample sizes the intervals are descriptive. The replicated box keeps the starting
structure, so these runs do not test the structural share of the noise.
The four-system box comparison has no prespecified equivalence margin; its intervals do not
establish negligible finite-size bias. The point variance ratio only describes dynamic precision
under the stated independence assumptions, and wall-time costs were not benchmarked.

## Independent replicate campaign

`etiquetas_campana.csv` holds 490 new 5 ns labels from SCAYLE (December 2026), with the same units
and estimators as the pilot, plus the HTP-MD original (and, where it exists, replica) labels of the
same systems as controls. Column `lote` is `campana_validacion` for the 20 platform-replicated
systems used to check our structure generator (`htpeq_c1`, `htpeq_c2`), `campana_vel` for the
new-velocity run (`vel_c1`) and `campana_htpeq` for the two new-structure runs of the 150 screening
systems without a platform replica. The samples were drawn with seed 20261212 before any run;
`replicas_propias.py` re-draws them and checks that the labels belong to them, and
`verificar_resultados.py` checks the controls against `tabla_por_trayectoria.csv`. New structures
keep the polymer of the original file, redeposit the ions at random and apply the HTP-MD
equilibration script unchanged before production. Two new-structure runs failed after deposition
(non-finite energies) and were repeated with new deposition seeds only, within a maximum of three
attempts fixed in advance. Raw trajectories are not redistributed. The campaign checks the noise
that calibrates the allocation policies, not the policies themselves.

## Long-run target and approximate detectability

`objetivo_largo.json` contains calibrated Gaussian sensitivity scenarios whose oracle recall is
the mean recall from selecting on the exact expected short label. This is not an empirical
ceiling for arbitrary policies or equilibrium transport. `detectabilidad` retains the simulated
advantage distribution's mean, SD and the fraction exceeding 1.96 times that SD. No null
distribution, actual bootstrap test or per-campaign noise refitting is simulated. The rough
`n80_aproximado` extrapolation assumes Gaussian errors and SD proportional to N^(-1/2); it is
not a validated sample-size requirement. Version 1.0.11 replaces the earlier misleading
`potencia` field names without changing the simulation design or numerical estimates.

The `cota_fiabilidad` fields in `ml_demo.json` are plug-in diagnostics of the population inequality
r >= corr(prediction, label)^2 under independent evaluation noise. They do not define a new
reliability estimate or a calibrated combined confidence interval. The replica-based estimate
and interval remain the reported reliability and ceiling.

## Random forest against the campaign's runs and chemistry of the noise

`ml_predicciones.csv` holds the out-of-fold random-forest predictions (ln D end-point) of the
system-split cross-validation of `ml_demo.py`, one per screening system; `ml_replicas_propias.py`
rebuilds them, checks that they reproduce the reported correlation and evaluates them against the
campaign's new runs (`ml_replicas_propias.json`). `ruido_quimica.py` computes nine repeat-unit
descriptors with RDKit from `estructuras.csv` and relates them to the run-to-run difference of the
244 systems with two runs from different structures (`ruido_quimica.json`); the analysis is exploratory.

The additional joint holdout in `ml_holdout.csv` contains predictions for the same 150 systems
from one forest fitted to the other 5,853. Paired bootstrap samples keep each prediction, original
run and both reference runs together. The within-sample denominator sensitivity also resamples
the original with both runs. Mobility-proxy checks in `replicas_propias.json` compare absolute
differences with the original, its velocity repeat and their mean. The linkage classes in
`ruido_quimica.json` describe the carbonyl at the connection, using both of its single-bonded
heteroatoms. The nine descriptors count groups over the entire unit.

`asignacion_control.json` contains two additional calibration checks. One uses constant noise in
generation and planning. The second uses SCAYLE noise, reliability and slow/fast subgroup estimates.
Each scenario computes a new four-run uniform reference before interpolating the boundary budget.

`transferencia.py` writes `transferencia_predicciones.csv` and `transferencia.json`. From v1.0.22 on,
the predictions also include label-matched controls (`*_etiqueta1` to `*_etiqueta5`: the size and
the end-point decile histogram of each linkage exclusion, drawn from all classes), four further
seeds of the excluded forests (`extremos_rf_fuera_s2` to `_s5`), a Tanimoto 10-nearest-neighbor
regressor (`*_knn_*`) and a calibration of the original run refitted without the historical pairs
of the test linkage (`*_calsin`). The JSON adds the pooled within-class correlation (`r_dentro`),
class-stratified intervals, mean level offsets per class (`nivel`) and the training-label ranges
of each exclusion (`rango`).
