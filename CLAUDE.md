# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A single-page **Streamlit web app** that computes **Maximum Depositional Age (MDA)** metrics from detrital zircon U-Pb data. Users paste/upload age–sigma data, the app runs 10 geochronology methods per sample, and renders interactive Plotly tables and publication-ready plots with CSV/Excel/PDF/PNG/HTML export. There is no backend, database, or auth — all computation happens in-process per Streamlit session.

## Commands

```bash
pip install -r requirements.txt        # install deps
streamlit run app.py                   # run locally (http://localhost:8501)
streamlit run app.py --server.port 8501 --server.address 0.0.0.0   # server deploy
```

There is **no test suite, linter config, or build step** in this repo. When changing scientific methods, validate by running the app with the built-in example data (the "Defaults" button) and sanity-checking results against known references rather than relying on automated tests.

PDF/PNG export depends on `kaleido` (and Chrome for PDF); these code paths are wrapped in `try/except` and degrade to a caption if unavailable — don't assume they work in headless environments.

## Architecture

The app is split into four modules plus a custom frontend component. Data flows in one direction:

```
app.py (orchestrator)
  ├─ ui_components.render_sidebar()      → cfg dict (modes, references, stride)
  ├─ ui_components.render_spreadsheet()  → (run_clicked, working_df)  [Handsontable grid]
  ├─ app.split_samples()                 → [(name, ages, sigma2_abs), ...]
  ├─ mda_methods.compute_all_metrics()   → {method: result_dict}  per sample
  └─ plot_components.make_*_plot()        → Plotly figures + export bytes
```

- **`app.py`** — Streamlit entry point and the only stateful orchestrator. Owns unit conversion, sample splitting, the 3-phase result layout (per-sample tables → multi-sample forest plot → individual grain plots), and all download buttons. Computation is gated behind the **PLOT** button (`run_clicked`) or a `pdf_requested` session flag.
- **`mda_methods.py`** — Pure NumPy/SciPy scientific core, no Streamlit imports. `compute_all_metrics()` is the single entry point returning a dict keyed by method name. Each `mda_*` function returns its own result dict (shapes vary — see conventions below).
- **`plot_components.py`** — Pure Plotly figure builders + `export_plot_{pdf,png,svg}`. `method_interval()` is the shared adapter that extracts `(mid, lo, hi)` from heterogeneous result dicts. `METHOD_ORDER` and `METHOD_STYLE` define canonical method ordering and per-method marker/color styling used across all plots.
- **`ui_components.py`** — All Streamlit widgets, CSS, and the grid<->DataFrame conversion helpers. No scientific logic.
- **`handsontable_grid/`** — Custom Streamlit component wrapping Handsontable 14.6.1 (loaded from CDN). `frontend/index.html` implements the raw Streamlit component postMessage protocol by hand (no React/build tooling). The Python wrapper in `__init__.py` just declares the component and passes a 2D list in/out.

## Critical conventions

These are easy to get wrong and span multiple files:

- **Internal uncertainty unit is `sigma2_abs` (2σ absolute).** All input uncertainty modes (1σ/2σ × absolute/percent) are converted to 2σ-absolute at the boundary in `app.to_internal_sigma2_abs()`, and converted back to the user's chosen output mode via `from_internal_sigma2_abs()`. **Everything in `mda_methods.py` and `plot_components.py` assumes 2σ-absolute.** Use `_to_1sigma()` (divides by 2) inside methods when 1σ is needed. Error bars in plots use `sigma2_abs / 2.0` to draw ±1σ.
- **Method result dicts are heterogeneous.** Most return `{"age", "age_2sigma", "MSWD", "N", "indices", ...}`. But **YDZ** returns `{"median", "mean", "p2_5", "p97_5"}` and **YPP** returns `{"peak_age"}` — no `age` key. Any code consuming results must special-case these two (see `app.summarize_metric` and `plot_components.method_interval`). When a method can't compute, it returns `{"age": None, "reason": ...}`.
- **Method name keys carry Greek/subscript unicode** (`YC1σ`, `YC2σ`, `Y3Zo_2σ`, `τ`). These exact strings are the dict keys and must match across `compute_all_metrics`, `METHOD_ORDER`, `METHOD_STYLE`, and the method-description table in `app.py`. Keep them as `σ` / `τ` escapes consistent with the existing code.
- **Multi-sample input layout**: data is laid out as alternating column pairs. `split_samples` walks columns from `first_col_idx` in steps of `pair_stride` (2 = age/sigma pairs; 1 = every adjacent pair), treating column `i` as age and `i+1` as sigma, using the age column header as the sample name. Grains are filtered to finite, positive age & sigma.
- **Grid state lives in `st.session_state.grid_data`** as a 2D list where **row 0 is headers**, rows 1+ are data. `_df_to_grid_data` / `_grid_data_to_df` convert to/from DataFrames and dedupe duplicate column names (PyArrow/`st.dataframe` reject duplicates). Forcing the grid to re-mount (after Clear/Defaults/Open) is done by bumping `st.session_state.grid_version`, which is baked into the widget `key`.
- **Plot markers must never be white** — open markers use a light tint of the method color via `_hex_to_rgba(color, 0.18)`, not white, because the background is white.

## Scientific notes

- **MLA** is a minimum-age model following Vermeesch (2021)/Galbraith (2005): a 3-parameter (γ=μ) two-component mixture in log-age space, fit by `scipy.optimize.minimize` (Nelder-Mead) from multiple starting points, with SE from a numerical Hessian + delta method. (Note: the footer/README text describing MLA as a "GMM-BIC approximation" is stale relative to this implementation — the README/footer wording predates the Vermeesch rewrite in commit `8654f61`.)
- **YDZ** is Monte Carlo (200k sims by default, fixed `seed=0` for reproducibility).
- **YPP** is the youngest KDE peak; **τ** is the weighted mean of the youngest PDP peak cluster. Both filter to ages `< 600 Ma` by default (`max_age`).
- Datasets are assumed pre-filtered (discordance, etc.) before input — the app does no geochemical filtering.

## Repository scope

This repo is small (5 Python files + 1 HTML component) and self-contained. There are no environment variables, secrets, CI workflows, Cursor/Copilot rules, or external services to configure. App theming lives in `.streamlit/config.toml`.
