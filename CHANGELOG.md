# Changes to the GitHub-based archive draft

Baseline commit: 7e0321aa698effda1b0d4da15f83759a172733f4.
This folder was updated in place at the author's request on 2026-11-27.
Original GitHub and local research modules were not modified.

- Nb/Cu steps remain 0.01 wt.% in both creatData.py and paper_settings.py.
  Other public bounds are transcribed from Table S8; this step override must
  also be reconciled in the manuscript before release.
- Incorporated local activation energies of 365000 J/mol, Table S4 resistance
  coefficients, and Nb-C/V-C terms without the 1e-6 offsets.
- Reference composition follows nominal Fe-14Cr-1.3Cu-1.3Mo-0.12Nb-0.016C,
  with complete recrystallization at 950 C for 5 min.
- Time-factor Nb-C/V-C coefficients remain 10/3 per Table S5, not the local
  code's 0.3/0.1. Resistance and time-factor coefficients are distinct.
- Missing O: 5 ppm (0.0005 wt.%); missing N/S/P: 50 ppm (0.005 wt.%).
  Other missing inputs: zero; explicit zeros preserved. Missing target values
  are excluded separately by target; missing-value reporting is corrected.
- Incorporated shared BO initialization, recommendation traces and target-hit
  tracking; target comparisons use strict greater-than.
- Added six model/feature/hyperparameter settings and separate BO/final
  validation targets. Added public-grid generation without private data.
- Precipitate concentration is now 95 wt.% to match supersaturation units;
  aging minutes are converted to seconds for the diffusion-time ratio.
- Fixed duplicate random_state/n_jobs keywords in XGBoost construction.
- Original BO.py is unchanged in legacy/BO_notebook_fragment.txt because it
  contains notebook syntax and external variables.
- Added synthetic regression tests, provenance, and source difference patch.

Numerical corrections can alter predictions. This archive is a review draft,
not verification of published predictions, scores, iteration counts or figures.
