# Data Efficiency Materials

This folder contains the data-efficiency, visualization, and reporting outputs for the Figure 2-3 readiness workflow in the MNpatch sensing manuscript project.

## Contents

- `data/qc/` - consolidated QC tables used by the analysis.
- `fig23_data_efficiency_outputs/` - Figure 2-3 data-efficiency design files, CSV summaries, JSON counts, and runnable scripts.
- `data_efficiency_results_20260604/` - validated data-efficiency result tables, summary reports, and generated visualizations.

## Key Outputs

- Learning-curve and data-efficiency summaries:
  - `data/qc/fig2_metrics_by_N.csv`
  - `data/qc/fig3_metrics_by_N.csv`
  - `data/qc/fig23_N90_AULC_DER_summary.csv`
- Figure-ready visualizations:
  - `data_efficiency_results_20260604/visualizations/`
- Reports:
  - `data_efficiency_results_20260604/FIG23_DATA_EFFICIENCY_RESULTS_REPORT.md`

## Reproducibility

The scripts used to build and validate these outputs are stored in:

```text
fig23_data_efficiency_outputs/scripts/
```

The main script entry points are:

- `build_fig23_data_efficiency_design.py`
- `build_fig23_data_efficiency_results.py`

## Notes

The local programmatic visualizations should be treated as the authoritative quantitative figures because they are generated directly from the CSV/JSON outputs.
