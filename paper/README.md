# 2026 APMCM Problem B Paper (Team Bapmcm26315453)

Modular LaTeX source tree for the 2026 APMCM Problem B submission.

## Directory Layout

- `apmcmthesis.cls`, `apmcmthesis.cfg`: Pure-English adapted APMCM template class and configuration (`Times New Roman` via `fontspec` under XeLaTeX, `Team Bapmcm26315453` running header, `Page X of Y` footer).
- `ControlSheet.tex`: Separate anonymized Control Sheet (`\tihao{B}`, `\baominghao{apmcm26315453}`; personal/institution fields left blank in Git).
- `main.tex`: Master paper entry point containing the single-page Summary Sheet, Table of Contents, main sections, references, and appendix.
- `sections/`: Modular section sources (`sec1_intro.tex`, `sec2_3_foundation.tex`, `sec4_q1.tex`, `sec5_q2.tex`, `sec6_q3.tex`, `sec7_conclusion.tex`, `references.tex`, `appendix.tex`).
- `figures/`: Sixteen 300-DPI English PNG figures supporting Problem 1 (5), Problem 2 (5), and Problem 3 (6).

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
