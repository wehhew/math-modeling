# 2026 APMCM Problem B Paper (Team Bapmcm26315453)

This English integration draft uses the existing manuscript from [PR #19](https://github.com/wehhew/math-modeling/pull/19) as its starting point and aligns Problems 1–3 with the results in [`dev` at `4790755`](https://github.com/wehhew/math-modeling/tree/4790755e56688d3e08874f6d0ccd9f0eef071c49). The source structure and reference list are retained from the team draft. The primary Q3 evaluation and streaming-adapter replay are reported separately.

## Directory Layout

- `apmcmthesis.cls`, `apmcmthesis.cfg`: Pure-English adapted APMCM template class and configuration (`Times New Roman` via `fontspec` under XeLaTeX, `Team Bapmcm26315453` running header, `Page X of Y` footer).
- `ControlSheet.tex`: Separate anonymized Control Sheet (`\tihao{B}`, `\baominghao{apmcm26315453}`; personal/institution fields left blank in Git).
- `main.tex`: Master paper entry point containing the single-page Summary Sheet, Table of Contents, main sections, references, and appendix.
- `sections/`: Modular section sources (`sec1_intro.tex`, `sec2_3_foundation.tex`, `sec4_q1.tex`, `sec5_q2.tex`, `sec6_7_roadmap.tex`, `references.tex`, `appendix.tex`).
- `figures/`: Twelve English figures reused from the validated Q1–Q3 results in the repository.

## Out-of-Tree Build Instructions

Always compile out-of-tree so no `.aux`, `.log`, `.toc`, `.out`, or `.pdf` artifacts are written inside the repository.

From `paper/`:

```bash
mkdir -p ../build_paper
xelatex -interaction=nonstopmode -halt-on-error -output-directory=../build_paper main.tex
xelatex -interaction=nonstopmode -halt-on-error -output-directory=../build_paper main.tex
```

Run `xelatex` twice to populate the Table of Contents, cross-references, and `LastPage` headers. To generate the Control Sheet separately:

```bash
xelatex -interaction=nonstopmode -halt-on-error -output-directory=../build_paper ControlSheet.tex
```

Before committing, verify repository hygiene and paper/asset integrity from the repository root:

```bash
python -X utf8 .github/scripts/ci_guard.py local
```
