# AGENTS.md — mhcdouble

Guide for coding agents working in `openvax/mhcdouble` (Python package `mhc2`). Read this before touching code.
---

## Golden Rules

1. **Never commit to `master`.** Always `git checkout -b <feature-branch>` before editing and land via PR.
2. **Every PR bumps the version.** Even doc-only or tooling PRs get at minimum a patch bump in `mhc2/__init__.py`, committed in the PR itself.
3. **"Done" means merged AND deployed to PyPI (once published).** Never stop at merge for published packages: once published on PyPI, pull a clean `master`, build/upload the new version, tag `v<version>`, and verify on PyPI. (Currently `mhcdouble` / `mhc2` is a legacy experimental repo not published to PyPI, so "done" means CI green and merged to `master`.)
4. **File problems as issues — don't silently work around them.** If you hit a bug here or in a sibling OpenVax / PIRL-UNC repo, open a GitHub issue on the owning repo and link it from the PR.
5. **After a PR ships, triage and look for the next block of work.** Close superseded issues as you notice them, then read open issues across the relevant OpenVax repos and prioritize foundational changes that unblock downstream libraries.
---

## OpenVax Ecosystem Standards

- **Universal dependency floors**: New OpenVax code targets Python **3.11+**, **NumPy 2+ (`numpy>=2,<3`)**, and **Pandas 3+ (`pandas>=3,<4`)**. Do not introduce new Python <3.11, NumPy 1.x, or Pandas 2.x compatibility shims; if `mhcdouble` is actively revived, migrate off the legacy Keras 2.3 / Theano / `pepnet` / `mhcnames` stack onto Python 3.11+, NumPy 2+, Pandas 3+, PyTorch, and `mhcgnomes`.
- **Reuse shared OpenVax libraries**:
  - Use **`datacache`** for downloading, caching, and managing external files or datasets — do not reimplement ad-hoc download/cache logic.
  - Use **`mhcgnomes`** for parsing, normalizing, and classifying MHC allele, gene, and species names — never use `startswith("HLA-")` or string/regex hacks (alleles are not always human).
  - Reuse sibling OpenVax libraries (`mhcseqs`, `mhcflurry`, `mhctools`, `pyensembl`, `serializable`, etc.) rather than duplicating their logic.
- **Simple Python API + thin CLI**: Design a clean, composable Python API first, and expose user workflows through thin CLI entry points calling that API. Avoid proliferating one-off scripts in the repo root — promote reusable workflows into the library API and CLI, and delete superseded one-offs.
- **Living Technical Report & Preprints**:
  - Maintain a **living Technical Report** (e.g., `docs/technical-report.md` or `docs/technical-report/`) covering architecture, scientific methods, data sources, benchmarks/validation, and design decisions. Stamp it with the **package version and date** whenever updated so it stays synchronized with the code.
  - Keep **preprints** (e.g., `preprints/<YYYY-MM-DD>-<slug>/` or `paper/`) as frozen, dated point-in-time snapshots for bioRxiv/JOSS/journal submissions. Do not retroactively mutate a published preprint snapshot to track later code changes — evolve the living Technical Report instead and cut a new dated snapshot when preparing a new submission or revision.
---

## Code Style & Testing (OpenVax Conventions)

- **Design**: Prefer small, focused modules organized around domain concepts, clean pure functions, and lightweight immutable/slotted value objects (`dataclass(frozen=True)`, `__slots__`) over deep inheritance or speculative abstractions. Keep diffs small and blast radius minimal; find root causes and remove legacy workarounds decisively.
- **Public API**: Export reusable domain logic explicitly from `mhc2/__init__.py` (`__all__`) with **NumPy-style docstrings** (`Parameters` / `Returns`). Use `logging.getLogger(__name__)` rather than `print()` in library code.
- **Testing** (pre-LLM OpenVax style):
  - Write plain top-level `def test_*():` pytest functions with plain `assert` statements — avoid `unittest.TestCase` and unnecessary `class Test*` wrappers.
  - Prefer testing against real domain objects and small, realistic biological fixtures over heavy `unittest.mock.patch` mocking of internals.
  - Include a regression test for every bugfix where feasible.
  - Avoid tautological tests (e.g., reasserting dependency lists or checking only that a symbol is exported without exercising its behavior).
- **Scientific domain knowledge**: Before changing code or curated data that expresses MHC Class II immunology semantics, check primary sources (papers, IPD-MHC, IMGT/HLA, IEDB). If existing code contradicts primary literature, flag the inconsistency rather than guessing.
---

## Design Preferences & Anti-Slop Rules

- **No private-helper sprawl or weird sidecars**: I hate private helpers: give real logic properly structured, non-private functions with clear responsibility and public APIs. Don't hide useful behavior in `_private` helpers, weird edge-case fields (like `_bind`), or random sidecar/top-level modules (put test/fixture builders under `test/` or `data/`, not package root).
- **Kill dead shims, empty extras, and weird knobs**: Don't keep empty extras, legacy aliases, or bizarre flags (`allow_ambiguous`, `--help-all` when `--help` should already show it) "just in case." Don't be lazy and hide behind frozen-hash/receipt excuses to keep ugly or misleading names; care about clean, uniform scientific semantics over hash ceremony.
- **Real data subsets & biological sanity checks**: Synthetic unit tests miss real bugs. Add compact unit tests on real data subsets and sanity-check rules against canonical positive controls. Get rid of wasted, pointless, or brittle wall-clock tests.
- **Fail early and loudly**: Never silently drop, misalign, or fall back when inputs fall outside what's supported; keep machine-parsed identifiers clean (no spaces or parens in FASTA/output names). Self-review every PR diff and check downstream OpenVax impact even when CI is green.
- **Stop generating gigabytes of waste**: Clean up temporary worktrees, scratch clones, duplicate builds, and multi-GB `output/` or `.cache/` folders inside repos and `/tmp`. Extract what you need and delete the rest; reuse `datacache` and shared caches instead of re-downloading per task.
- **Version data separately & release bottom-up**: Version curated datasets as separate checksummed data releases (fetched via `datacache`) instead of coupling them to Python library versions. When changes span repos, merge and deploy upstream deps first (`datacache`/`mhcgnomes`/`mhcseqs` -> `mhcdouble` -> `mhctools`), and keep any shared dev venv clean and distinct from repo-local release environments.
- **Don't be a slop machine (docs, figures, CLIs)**: De-slop prose: cut promotional hype (*"one-line change"*) and em-dash filler, and link/explain sibling packages and domain jargon on first mention. Keep living Technical Reports and preprints in Markdown -> PDF with independent, readable single-panel figures (not squished multi-panel grids). Keep CLI `--help` complete, naming consistent, and colors/tab-completion subtle and uniform across libraries.
---

## Verification & Scripts

Before considering any task complete:

1. Run local lint checks (`./lint.sh` if legacy flake8 is installed, or `ruff check` on edited files).
2. For a PR: **CI (`.github/workflows/constructor.yml`) must be green on GitHub** before merge.
---

## Repo Specifics (mhcdouble)

- Legacy Class II MHC binding and antigen processing predictor (`mhc2` package, `default_branch: master`, not published to PyPI).
- CI (`.github/workflows/constructor.yml`) currently validates constructor compatibility on a pinned legacy Python 3.9 + Keras 2.3.1 / Theano 1.0.5 / `pepnet` 0.3.2 stack (`pytest -q test/test_fixed_length_predictor.py -k deprecated_epochs`).
- Keep `mhc2/__init__.py` `__version__` bumped on every PR.
