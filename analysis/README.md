# Figure reproduction

From the repository root, install pandas in the analysis environment (`python -m pip install pandas==2.2.3`) if it is missing, then run `python analysis/make_figures.py --root .`. Requires NumPy and Matplotlib as well. The script reads the original CSVs under `Python/results` and `experiments`, and writes PNG, SVG, robustness summary and source manifest to `figures/`. It also supports the flat uploaded archive used to create these images. The repository version of the manifest will list repository-relative paths after regeneration.

- 01–02: recent training success from the logged updates, not independent evaluation. Training goal 1 s. The uploaded data did not include updates for symmetric steps 200,000–322,880; the plot marks that gap. Regeneration uses that run's updates if available in the repository.
- 03: matched additional 100k training-budget comparison, not identical policies/initial samples; initial angle ranges and environment conditions are based on experiment history.
- 04–05: descriptive development comparisons, not controlled algorithm ablations. Settings not recorded in CSVs (e.g. PD gains, drop height) are assigned from the experiment history.
- 06–08: final fixed-policy evaluation. Head mass and drop height are assigned from filenames. The Wilson intervals describe episode-level success at each setting, not variability across independently trained models. Repeated angle samples across conditions are paired; do not interpret the intervals as an independent two-sample significance test. In 06 the points have slight horizontal offsets to separate error bars; 07 color scale starts at 80%.
- No new training or new Unity experiments were performed. Original CSV files remain in the repository.
