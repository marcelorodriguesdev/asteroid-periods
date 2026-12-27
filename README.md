# Asteroid rotation periods from ALCDEF

Measures rotation periods of asteroids from public time-series photometry in
[ALCDEF](https://www.alcdef.org/) and compares them with the
[Lightcurve Database (LCDB)](https://minplanobs.org/mpinfo/php/lcdb.php).

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/marcelorodriguesdev/asteroid-periods/HEAD)
· [Site (GitHub Pages)](https://marcelorodriguesdev.github.io/asteroid-periods/)

![Phase-folded light curves](results/figures/folded.png)

## What this does and does not claim

- It is an independent re-analysis with a fixed, documented method.
- It does **not** claim new rotation periods and uploads nothing to ALCDEF.
- Agreement with the LCDB is a consistency check, not independent
  confirmation: LCDB values often rest on the same observations.
- A result that disagrees is more likely a limit of this method than an error
  in the literature, until a person has checked it.

## Run from scratch

Needs Python 3.11 or newer (3.12 was used) and network access.

```bash
python3.12 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/python -m src.run_all
```

The last command downloads the LCDB release (about 40 MB) and the ALCDEF files
of the asteroids in `config/targets.csv` into `data/raw/` (git-ignored), then
rewrites `results/`. Requests are spaced by the delay in `config/search.yml`.
Raw files are never modified; new data go into a new subfolder. To choose the
targets again, delete `config/targets.csv`.

During target selection only, a candidate whose ALCDEF download returns HTTP 500
is skipped and written to `config/skipped.csv` with the error. Any other error
stops the run. This rule was added after object 570 failed repeatedly, so the
sample can differ if the server behaves differently on another day.

Tests (no network) and lint:

```bash
.venv/bin/pytest
```

```bash
.venv/bin/ruff check .
```

Site (needs [Quarto](https://quarto.org/)):

```bash
QUARTO_PYTHON=.venv/bin/python quarto render site
```

A rerun downloads whatever ALCDEF and the LCDB serve on that day, so results
can change. `state/manifest.json` records the SHA-256 of each file used.

## Data terms

Consulted December 27, 2026.

- **ALCDEF.** No redistribution licence is published. The
  [data policy](https://www.alcdef.org/php/alcdef_dataPolicy.html) says data
  are distributed only through ALCDEF and NASA PDS, and that downloaders agree
  to use them for scientific research, not for commercial gain, solicitation or
  advertising. This repository therefore holds **no ALCDEF files and no raw
  points**, only derived results and phase-binned averages.
- **Access method.** The policy and documentation describe no API and state no
  rule on automated access. This project submits the public search and download
  forms, one request at a time with a pause. Ask the site maintainer before
  running it more often or for many more objects.
- **LCDB.** The site states "All rights reserved" and asks to be credited as
  Warner et al. (2009). The archive is downloaded locally; only the periods of
  the targets appear in the results.

The MIT licence covers the code only.

## Sources

See [references/references.md](references/references.md) and the access log in
`references/access_log.csv`.

## Limitations

- Small sample, chosen for quality and coverage (see `config/targets.csv`).
- The LCDB public release used is dated October 1, 2023.
- One apparition and one filter at a time; no light-time correction.
- The two-maxima assumption decides between a period and its double.
- Uncertainties are a session bootstrap near one peak; aliases are not included.
- No tumbling, binary or multi-period analysis. No PDM comparison.
- The recovery test uses a simple two-harmonic signal and white noise, so it is
  optimistic compared with real data.

## Updates (prepared, not active)

`.github/workflows/update.yml` runs only when started by hand. Job `analisar`
checks ALCDEF, reruns changed targets and opens a pull request. Job `publicar`
waits for approval of the `publicacao` environment and publishes only if that
pull request is merged: merge first, then approve.

Note that `publish.yml` also publishes on every push to `main`, including a
merge. The pull request review is then the real gate. Remove the `push` trigger
if publication must always wait for the environment approval.

### Manual setup steps

1. Settings > Environments > publicacao > Required reviewers: add the
   repository owner.
2. Settings > Branches: rule on `main` requiring 1 approved PR before merge.
   (A sole owner cannot approve their own PR; PRs opened by the workflow can be
   approved.)
3. Settings > Notifications: choose to receive workflow emails only on failure,
   if preferred.
4. Settings > Actions > General > Workflow permissions: allow GitHub Actions to
   create and approve pull requests (needed by `analisar`).
5. In a fork: run `quarto publish gh-pages site` once from your machine to
   create the `gh-pages` branch, then select it under Settings > Pages.

## How to cite

See `CITATION.cff`. Also cite the LCDB
(Warner et al., 2009) and credit the ALCDEF observers.
