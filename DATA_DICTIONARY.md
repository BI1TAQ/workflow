# Input workbook schema

Composition columns (wt.%): Fe, Cr, C, N, O, S, P, Nb, Al, Si, Ni, Cu, Mo, Mn,
Zr, Y, Co, V, La. Process columns: Annealing_TEMP (deg C), Annealing_TIME (min),
Aging_TEMP (deg C), Aging_TIME (min).

Target sheets: YS_TS_EL (YS and TS in MPa; EL in percent), IP (impact energy in J),
JS (JS/Bs in T; Hc in A/m). The original aliases are defined in configs.py.
Each target model excludes rows missing its own target. Zero process values may
mean treatment not performed; do not interpret them as actual zero-K treatment.

Descriptor tables: deltaH is a square element-pair matrix with a first column H;
Material descriptors contains nine rows of element properties. The smoke test
uses synthetic placeholders in exactly the positional format read by the code.
The physical property row labels and units in a real workbook require verification.

For real data publication add specimen_id, rod_id, heat_id and treatment_id only
from authenticated records, with definitions and preserved group relationships.
