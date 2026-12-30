# Reproduction guide

## Prerequisites

- Official NFL Big Data Bowl 2027 inputs obtained independently according to the competition terms.
- Python 3.13.1 (tested local environment).
- The seven direct dependency versions in `code/requirements.txt`.
- Adequate storage and execution time for three seasons of NFL tracking and model validation.

Fresh environment installation and execution on other operating systems are not yet independently established. Install the recorded dependencies and run the preflight, rather than silently substituting versions. Threshold ties can be sensitive to NumPy and pandas versions.

## Local commands

Run from the repository root. Replace `data/competition` with the directory containing the official nine CSVs if stored elsewhere.

```bash
python main.py --mode check --data-dir data/competition
python main.py --mode analysis --data-dir data/competition
```

The default `--mode check` verifies registered source fingerprints, availability of required inputs, and pinned dependencies without running research. The analytical path writes to `outputs/pipeline/`. It performs:

1. Cohort and eligibility construction.
2. Combine feature extraction and integration.
3. NFL movement features, reversals and player profiles.
4. Combine-to-NFL movement translation.
5. Retrospective target construction and direct effectiveness associations.
6. Holdout modeling, predictive evaluation and repeated-validation sensitivity.
7. Supporting F02/F06 comparisons, **when the approved aggregate evidence is attached**.

To resume from a known verified cache instead of repeating earlier processing:

```bash
python main.py --mode analysis --start-at predictive-models --data-dir data/competition
```

The unchanged scientific modules retain their own lineage/validation gates. Resume only when prerequisites exist and are valid. The principal stages do not automatically regenerate every historical exploratory notebook, case-study selection, or publication-only chart.

For individual original stages:

```bash
python code/main.py --help
python code/main.py --stage combine-integrated --data-dir data/competition --output-dir outputs/pipeline --skip-reference
```

The `--skip-reference` switch omits comparisons against unavailable historical research exports; it does not remove built-in numerical checkpoints. It must not be interpreted as full row-level parity.

## Supporting evidence

If the approved four aggregate window evidence tables have been authorized and provided to `approved_evidence/`:

```bash
python main.py --mode supporting --data-dir data/competition
```

This checks the window models against approved aggregates and the positional estimates at their reported precision using the existing movement cache. If the private tables are absent, the principal analysis mode still runs but the supporting comparison is skipped. No raw tracking rows are contained in those four aggregate reference files.

## Private approved publication replay

The original publication assembly is a distinct operation from statistical computation. The frozen private source assets (including approved narrative, figures and media with exact fingerprints) must be separately provided in `code/src/submission/v5_assets/`. Do not distribute those assets without permission. The supplemental verified F05b export may also be provided in `submission/approved_v5_exports/`.

```bash
python main.py --mode publication
```

This produces `submission/replay/Built_to_Protect_V5.html` and copies the registered frozen visuals into the private replay folder. The exact SHA-256 is:

```text
a20750d6191c2adb554c47ef611ee615e6e077a92ba90b1fe9a68c1680d42fa9
```

The HTML includes its original toggles, animation and interactive comparison. The operation verifies the frozen inputs; it is not fresh graphical rendering from newly fitted models. The separate historical V3/V5 production acceptance gates pin specific historical manifests and must not be bypassed to force identical scientific lineage from a new machine.

When the required private publication and reference inputs are attached, the combined orchestration command is:

```bash
python main.py --mode all --data-dir data/competition
```

The individual analysis stages were run successfully in sequence in the new local repository, with the final model/supporting stages run through the root entry point, and publication mode was independently tested. A single cold-start `--mode all` invocation was not separately executed; byte-identical statistical output files across different environments are not asserted.

## Kaggle

The scientific appendix is readable without executing code. For empirical reproduction in Kaggle, attach the official competition input and an authorized compatible companion source bundle. The optional final notebook cell performs a preflight by default; switching on full execution runs the computationally intensive analysis. That companion uses an isolated numerical dependency environment downstream to reproduce the original thresholds and modeling results; notebook readers do not need to rerun the analysis.

## Data handling

Never commit raw competition data, bulk tracking-derived CSVs, model intermediates, proprietary reference exports or personal local paths. Public code, aggregate evidence and media require the competition-specific and third-party permissions review. The approved historical HTML is preserved separately from the shorter Kaggle writeup.
