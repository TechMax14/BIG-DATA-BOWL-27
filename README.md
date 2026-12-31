# Built to Protect: A Big Ugly Evaluation

![Built to Protect cover](visuals/thumbnails/Built_to_Protect_Midnight_560x280.png)

**NFL Big Data Bowl 2027 · Combine Analytics · Open Track**

What movements help an NFL offensive lineman protect the quarterback, and what can Combine tracking tell us about those capabilities?

This project studies early pass-protection movement and pressure, compares movement across three offensive-line Combine drills, evaluates the limits of retrospective Combine-to-NFL prediction, and proposes an Adaptive Pass Protection (APP) pilot drill.

## Findings

- **Early NFL movement:** on 47,587 eligible first-second opportunities involving 66 linemen, position-relative low-depth/high-lateral movement corresponds to lower model-estimated pressure than the opposite profile (3.08% vs 14.51%). The association is conditional on the observed cohort and context; it is not a causal or technique prescription.
- **Combine evaluation:** 32 descriptive tracking measurements across Drop, Wave and Mirror drills provide a movement profile to support scouting questions.
- **Prediction limits:** adding tracking to conventional Combine inputs produces only a small, uncertain improvement in held-out pressure-over-expected prediction error. It does not establish reliable NFL effectiveness prediction.
- **APP:** a proposed, unvalidated movement-response drill for coach-led pilot testing.

## Read the research

- [Interactive HTML submission](https://techmax14.github.io/BIG-DATA-BOWL-27/) — full interactive research article with animations, figures, and player comparisons.
- [Competition writeup](https://techmax14.github.io/BIG-DATA-BOWL-27/writeup.html) — standalone Kaggle competition article.
- [Scientific appendix — Kaggle](https://www.kaggle.com/code/maxfish/built-to-protect-a-big-ugly-appendix) — methods, evidence, limitations, and sources.
- [Scientific appendix — GitHub](notebooks/Built_to_Protect_A_Big_Ugly_Appendix.ipynb) — repository copy of the notebook.
- [Measurement dictionary](docs/Measurement_Dictionary.md) — definitions and units.
- [Reproduction guide](docs/Reproduction.md) — setup, commands, and verification scope.

The approved interactive HTML can be rebuilt from its separately authorized frozen publication sources. The Kaggle writeup, notebook and publication links will be added once reviewed and available.

## Reproduce the principal analyses

Obtain the official [NFL Big Data Bowl 2027 competition data](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/data) through Kaggle. Access requires compliance with the competition's terms; the repository does not distribute raw data. See [data setup](data/README.md).

Use Python 3.13.1 (the original Windows environment). Install the recorded packages in a dedicated Python environment:

```bash
python -m venv .venv
# Windows Git Bash:
source .venv/Scripts/activate
# macOS/Linux:
# source .venv/bin/activate
python -m pip install -r code/requirements.txt
```

With the nine CSV inputs available in `data/competition/` or another authorized directory:

```bash
python main.py --mode check --data-dir data/competition
python main.py --mode analysis --data-dir data/competition
```

The analysis writes its generated intermediates and results to `outputs/pipeline/`. A complete run is computationally intensive. Read the reproduction guide for private supporting-evidence and frozen-publication modes, and the difference between empirical recalculation and exact approved HTML assembly.

## Repository layout

| Location | Contents |
| --- | --- |
| `main.py` | Local execution entry point |
| `code/` | Original scientific pipeline, configuration, requirements |
| `data/` | Input instructions; generated/raw data kept outside Git |
| `notebooks/` | Scientific appendix |
| `outputs/pipeline/` | Private generated analytical intermediates and audit/model outputs |
| `outputs/summaries/`, `outputs/manifests/` | Selected verification and provenance records |
| `visuals/` | Curated figures, animations, covers |
| `submission/` | Competition-facing presentation and private approved archive |
| `docs/` | Reproduction instructions and measurement dictionary |

## Reproducibility and limitations

The principal scientific checkpoints were reproduced both locally (Python 3.13.1) and in Kaggle. Historical row-level parity was not performed. The frozen approved HTML was regenerated independently with its original SHA-256 fingerprint. This is not independent prospective validation or evidence that Combine tracking reliably predicts pass-protection effectiveness.

Publication is subject to applicable competition data-sharing and third-party media permissions. Original research archives and unauthorized data are not part of the public distribution.
