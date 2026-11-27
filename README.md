# Soft magnetic stainless steel inverse-design workflow

Version: 0.2.0-draft. Research code under review; no reuse license assigned yet.
This is now a modified manuscript-aligned version of the GitHub baseline,
not an unchanged repository snapshot. Nb and Cu steps are 0.01 wt.% by author request.
See CHANGELOG.md and paper_settings.py.

## Scope
This package contains a snapshot of the workflow source and a fully synthetic
smoke test. It demonstrates data loading, descriptor encoding, property-model
fitting, Pareto analysis and discrete qEHVI selection. It DOES NOT reproduce the
manuscript's numerical results. No experimental dataset, trained model, notebook
output, manuscript figure or proprietary thermodynamic database is included.

## Run
Use Python 3.12. In a clean virtual environment install the pinned dependencies:

    python -m pip install -r requirements.txt
    python run_demo.py
    python validate_archive.py

The demo creates data/synthetic_demo.xlsx and outputs/ with SYNTHETIC labels.
Do not rename this workbook to rc_data_all.xlsx or present its results as experiments.
All descriptor parameter tables in the demo are invented placeholders, not
validated physical constants. The demo uses three small random forests, six
initial virtual candidates, two recommendations per batch, two batches and
32 posterior samples to keep runtime short. These are NOT manuscript settings.

## Manuscript reproduction
Requires the authorized frozen experimental workbook and descriptor tables,
the exact analysis notebook/settings, model feature lists, candidate-generation
inputs, and the result-generating software versions. The settings are documented
here, but the confidential workbook and historical result artifacts are not supplied.
Do not claim full reproducibility from this demonstration package.
See DATA_ACCESS.md, DATA_DICTIONARY.md and KNOWN_ISSUES.md.

## File map
- Root Python modules: revised files based on BI1TAQ/workflow, commit
  7e0321aa698effda1b0d4da15f83759a172733f4; see CHANGELOG.md.
- paper_settings.py: six model configurations, selected features, public
  candidate bounds, and BO settings. Nb/Cu steps override Table S8 to 0.01 wt.%.
- legacy/BO_notebook_fragment.txt: unchanged original BO.py, retained as text
  because it contains IPython magic and externally prepared variables.
- run_demo.py: standalone synthetic workflow smoke test.
- requirements.txt: pinned dependencies from the checked local environment.
- validate_archive.py: synthetic regression checks.
- LICENSE_PENDING.txt: notice that a reuse license has not yet been selected.

The demonstration scripts do not upload files or create Zenodo records.

The paper settings factory trains final models, not the historical manual model
selection or reported cross-validation scores. Use all_properties=True to build
all six property models; the default uses the three BO objectives TS/IP/JS.
The public grid may be passed as feature_ranges to generate_alloy_combinations.
Use BO_RUN with ITERATIONS for the paper budgets, and explicitly pass BO_TARGETS
for three-objective target-hit detection. EL and Hc remain final validation targets.
Shared initial rows must be passed explicitly as initial_raw_x in paired controls;
matching random seeds alone does not guarantee common initial points.

The fixed forward predictors supply virtual labels; no physical experiment is
performed during each BO iteration. Initial target hits are recorded at batch zero.
Unit corrections can change predictions and require result regeneration before
any claim of exact manuscript reproduction.
