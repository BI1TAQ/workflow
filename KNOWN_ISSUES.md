# Checks remaining before publication

- Nb/Cu steps are 0.01 by author request, unlike the currently inspected Table S8
  values of 0.1. Update the table and reconcile the composition-grid count.
  The validation report computes the current exact count; it does not force it
  to match the manuscript's 5,319,666.
- Cr=15.94 is not on the grid starting at 14.57 with step 0.1. Supply the actual
  result-generating pool or a verified refinement rule; none is invented here.
- Inherited descriptor-table row ordering/units require confirmation. miu_r and
  miu_x use VEC/radius and atomic-number/electronegativity ratios respectively;
  reconcile these with the paper's physical descriptor definitions.
- Upstream CV/feature-selection utilities are retained, not independently
  certified leakage-free. The added factory trains final models only.
- Missing process inputs retain the inherited zero/no-treatment convention.
  This does not prove an unrecorded treatment was absent.
- Hard performance filtering may make initial points satisfy all target criteria.
  Such hits are recorded at batch zero, not a later optimization iteration.
- BO's changing-reference hypervolumes are not fixed-reference cross-run metrics.
  KRR ablations and S8 uncertainty comparisons are not reproduced by this package.
- BoTorch emits a known qEHVI numerical warning. The method is preserved,
  not certified numerically optimal. Tested versions are current versions.
- Author details, licensing and data-access conditions require approval.

Only synthetic pathways were tested locally. No real-data result reproduction,
clean-install certification, upload or DOI publication has been performed.
