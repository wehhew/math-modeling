#!/usr/bin/env python3
"""
PR CI Guard for wehhew/math-modeling (2026 APMCM Problem B).

Provides three subcommands used by GitHub Actions (.github/workflows/pr-check.yml)
and runnable locally before pushing (`python .github/scripts/ci_guard.py local`):

  1. pr-meta : Validate PR title (Conventional Commits), two-stage branch flow
               (block direct working-branch -> main PRs), head branch naming,
               PR template completeness, type checkboxes, reproducibility commands,
               and viz image previews.
  2. files   : Inspect changed files for forbidden data/cache/temp formats (.xlsb, .npz, ...),
               file size limits (>50 MB block, >10 MB warn), conflict markers,
               hardcoded local paths ([A-Za-z]:\\, /Users/, /home/), notebook hygiene,
               diff granularity (>400 code lines notice), and emit path-filter outputs.
  3. static  : Compile Python sources, check critical AST/undefined-name issues (or ruff),
               check stochastic seed reproducibility, and validate paper/viz/JSON assets.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import py_compile
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]

ALLOWED_TYPES = (
    "feat",
    "fix",
    "model",
    "data",
    "viz",
    "paper",
    "refactor",
    "docs",
    "test",
    "chore",
)

TITLE_RE = re.compile(
    r"^(?P<type>"
    + "|".join(ALLOWED_TYPES)
    + r")(?:\((?P<scope>[a-zA-Z0-9_./-]+)\))?: (?P<desc>.{3,100})$"
)

BRANCH_PREFIX_RE = re.compile(
    r"^(?:model|data|viz|paper|feat|fix|refactor|docs|test|chore|hotfix|tool|base)/[a-z0-9][a-z0-9._/-]*$"
)

# Forbidden binary/data/model extensions (APMCM raw .xlsb is 6.9-13.8 MB and .npz caches are 3.6-23.3 MB,
# both <50 MB, so extension blocking is essential in addition to the 50 MB cap).
FORBIDDEN_DATA_EXTS = {
    ".xlsb",
    ".npz",
    ".npy",
    ".pkl",
    ".pickle",
    ".joblib",
    ".h5",
    ".hdf5",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".safetensors",
    ".parquet",
    ".feather",
}

FORBIDDEN_TEMP_EXTS = {
    ".pyc",
    ".pyo",
    ".pyd",
    ".asv",
    ".aux",
    ".bbl",
    ".blg",
    ".fdb_latexmk",
    ".fls",
    ".synctex",
    ".toc",
    ".lof",
    ".lot",
    ".nav",
    ".snm",
    ".tmp",
    ".bak",
    ".rdata",
    ".rhistory",
}

FORBIDDEN_PATH_PARTS = {
    "__pycache__",
    ".ipynb_checkpoints",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
}

FORBIDDEN_FILENAMES = {
    ".ds_store",
    "thumbs.db",
    "desktop.ini",
}

CODE_SCAN_EXTS = {
    ".py",
    ".ipynb",
    ".m",
    ".r",
    ".jl",
    ".sh",
    ".bash",
    ".ps1",
    ".bat",
    ".cmd",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
}

TEXT_CONFLICT_EXTS = CODE_SCAN_EXTS | {".md", ".tex", ".bib", ".csv", ".json", ".txt", ".html", ".css", ".js"}

# Construct path regex dynamically so this script itself never contains literal local path examples.
WIN_ABS_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z]:" + r"[/\\]" + r"[^\s\"'`<>|]{1,120})")
UNIX_HOME_RE = re.compile(r"(/(?:Users|home)/(?!runner\b)[A-Za-z0-9._-]+/[^\s\"'`<>|]*)")
CONFLICT_MARKER_RE = re.compile(r"^(?:<{7}\s|={7}$|>{7}\s)", re.MULTILINE)

MAX_FILE_BYTES = 50 * 1024 * 1024   # 50 MB hard block
WARN_FILE_BYTES = 10 * 1024 * 1024  # 10 MB warning

SELF_REL_DIR = ".github/scripts/"


# ---------------------------------------------------------------------------
# GitHub Actions Annotation & Summary Helpers
# ---------------------------------------------------------------------------

def gh_error(msg: str, file: str | None = None, line: int | None = None) -> None:
    loc = ""
    if file:
        loc = f" file={file}" + (f",line={line}" if line else "")
    print(f"::error{loc}::{msg}")


def gh_warn(msg: str, file: str | None = None, line: int | None = None) -> None:
    loc = ""
    if file:
        loc = f" file={file}" + (f",line={line}" if line else "")
    print(f"::warning{loc}::{msg}")


def gh_notice(msg: str, file: str | None = None) -> None:
    loc = f" file={file}" if file else ""
    print(f"::notice{loc}::{msg}")


def append_summary(markdown: str) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with Path(summary_path).open("a", encoding="utf-8") as f:
            f.write(markdown + "\n")


def set_gh_output(key: str, value: str) -> None:
    out_path = os.environ.get("GITHUB_OUTPUT")
    if out_path:
        with Path(out_path).open("a", encoding="utf-8") as f:
            f.write(f"{key}={value}\n")


# ---------------------------------------------------------------------------
# Git Diff Utilities
# ---------------------------------------------------------------------------

def get_changed_files(base_sha: str | None, head_sha: str | None, root: Path = REPO_ROOT) -> list[str]:
    if base_sha and head_sha:
        cmd = ["git", "-C", str(root), "diff", "--name-only", "--diff-filter=ACMR", base_sha, head_sha]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode == 0:
            return [line.strip() for line in res.stdout.splitlines() if line.strip()]

    # Fallback for local mode: tracked + staged/modified vs HEAD (or all tracked files if clean)
    cmd_status = ["git", "-C", str(root), "status", "--porcelain"]
    res_s = subprocess.run(cmd_status, capture_output=True, text=True, encoding="utf-8", errors="replace")
    dirty: list[str] = []
    if res_s.returncode == 0:
        for line in res_s.stdout.splitlines():
            if len(line) > 3 and line[:2].strip() != "D":
                p = line[3:].strip().strip('"')
                if " -> " in p:
                    p = p.split(" -> ", 1)[1].strip('"')
                dirty.append(p)
    if dirty:
        return sorted(set(dirty))

    cmd_ls = ["git", "-C", str(root), "ls-files"]
    res_ls = subprocess.run(cmd_ls, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res_ls.returncode == 0:
        return [line.strip() for line in res_ls.stdout.splitlines() if line.strip()]
    return []


def get_code_diff_lines(base_sha: str | None, head_sha: str | None, root: Path = REPO_ROOT) -> tuple[int, int]:
    if not (base_sha and head_sha):
        return 0, 0
    cmd = ["git", "-C", str(root), "diff", "--numstat", "--diff-filter=ACMR", base_sha, head_sha]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        return 0, 0
    added = deleted = 0
    code_exts = {".py", ".m", ".r", ".R", ".jl", ".sh", ".ps1", ".js", ".ts"}
    for line in res.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) != 3 or parts[0] == "-" or parts[1] == "-":
            continue
        fpath = parts[2].strip()
        if Path(fpath).suffix in code_exts and not fpath.startswith(".github/"):
            added += int(parts[0])
            deleted += int(parts[1])
    return added, deleted


# ---------------------------------------------------------------------------
# Subcommand 1: PR Metadata, Two-Stage Branch Flow & Template Validation
# ---------------------------------------------------------------------------

def clean_pr_body_text(raw_body: str) -> str:
    cleaned = re.sub(r"<!--[\s\S]*?-->", "", raw_body)
    cleaned = re.sub(r"^##\s+.*$", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*-\s*\[[ xX]\]\s+.*$", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*\|.*\|\s*$", "", cleaned, flags=re.MULTILINE)
    # Remove template placeholder code blocks containing only `# 示例：`
    cleaned = re.sub(r"```[a-zA-Z]*\s*#\s*示例[：:].*?```", "", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"[-*:`\s]", "", cleaned)
    return cleaned


def run_pr_meta_check(event_path: Path | None, changed_files: Sequence[str]) -> int:
    if event_path is None or not event_path.is_file():
        print("非 pull_request 事件环境，跳过 PR 元数据在线校验。")
        return 0

    payload = json.loads(event_path.read_text(encoding="utf-8"))
    pr = payload.get("pull_request")
    if not pr:
        print("未检测到 pull_request 载荷，跳过 PR 元数据校验。")
        return 0

    title = (pr.get("title") or "").strip()
    body = pr.get("body") or ""
    is_draft = bool(pr.get("draft", False))
    base_ref = (pr.get("base") or {}).get("ref") or ""
    head_ref = (pr.get("head") or {}).get("ref") or ""
    pr_num = pr.get("number", "?")

    errors: list[str] = []
    warnings: list[str] = []

    # 1. Two-stage branch flow check (子分支 -> [特性集成分支 ->] dev -> main)
    if base_ref == "main":
        if head_ref != "dev" and not head_ref.startswith("hotfix/"):
            errors.append(
                f"禁止从工作分支 `{head_ref}` 直接向 `main` 发起 PR！"
                " 按团队两阶段合入规范：个人子分支请指向对应题目特性集成分支（如 `model/q1-*`）或 `dev`，"
                "`main` 仅接受来自 `dev` 或 `hotfix/*` 的合入。"
            )

    # 2. Head branch naming convention check
    if head_ref not in ("dev", "main") and not BRANCH_PREFIX_RE.match(head_ref):
        warnings.append(
            f"源分支命名 `{head_ref}` 未遵循 `<type>/<scope>-<short-desc>` 全小写连字符规范"
            "（如 `model/q1-wlr-pchip-fbs-v22`、`data/common-preprocess-core`、`viz/q1-3d-surfaces`）。"
        )

    # 3. PR title check
    m_title = TITLE_RE.match(title)
    pr_type = m_title.group("type") if m_title else None
    if not m_title:
        # Allow standard stage merge title ONLY when dev -> main if explicitly formatted, else enforce Conventional Commits
        errors.append(
            f'PR 标题不符合规范: "{title}"。'
            f" 正确格式: `<type>(<scope>): <简明描述>`（允许的 type: {', '.join(ALLOWED_TYPES)}；"
            "例如 `model(q1): 实现问题一v2.2分段保形重构并通过C1-C7验收`）。"
        )

    # 4. PR description completeness & deliverable contract
    cleaned_body = clean_pr_body_text(body)
    has_checked_box = bool(re.search(r"-\s*\[[xX]\]\s*`?(?:feat|fix|model|data|viz|paper|refactor|docs|test|chore)`?", body))

    if not body.strip() or len(cleaned_body) < 15:
        msg = "PR 描述内容为空或未填写实质性“变更摘要”，请说明本 PR 的背景、核心改动与关联题目/Issue。"
        if is_draft:
            warnings.append(f"[Draft PR 提醒] {msg}（转为 Ready for review 前必须补齐）")
        else:
            errors.append(msg)

    if "## 变更类型" in body and not has_checked_box:
        msg = "PR 模板中的“变更类型”尚未勾选（请在对应 `[ ]` 中填入 `[x]`）。"
        if is_draft:
            warnings.append(f"[Draft PR 提醒] {msg}")
        else:
            errors.append(msg)

    touches_modeling_py = any(
        (f.startswith("src/") or f.startswith("scripts/")) and f.endswith(".py")
        for f in changed_files
    )
    if touches_modeling_py and pr_type in ("model", "data", "feat", "fix"):
        # Strip placeholder example before checking runnable command
        body_no_placeholder = re.sub(r"#\s*示例[：:].*", "", body)
        has_repro_cmd = bool(re.search(r"\b(?:python3?|pytest|bash|sh)\s+[^\n`]+", body_no_placeholder))
        if not has_repro_cmd:
            msg = (
                "本 PR 修改了核心建模/数据处理代码（`src/` 或 `scripts/`），"
                "请在 PR 描述“结果验证与复现说明”中提供可直接运行的复现命令（如 `python -m src.common.preprocess_core --verify`）。"
            )
            if is_draft:
                warnings.append(f"[Draft PR 提醒] {msg}")
            else:
                errors.append(msg)

    touches_figures = any(
        f.startswith("figures/") or (pr_type == "viz" and Path(f).suffix.lower() in {".png", ".svg", ".pdf", ".jpg"})
        for f in changed_files
    )
    if pr_type == "viz" or any(f.startswith("figures/") for f in changed_files):
        has_img_embed = bool(re.search(r"!\[.*?\]\(.+?\)|<img\s+[^>]*src=", body, re.IGNORECASE))
        if not has_img_embed and touches_figures:
            warnings.append(
                "检测到 `viz` 类变更或新增 `figures/` 图表，按 CONTRIBUTING.md §3.2.3 规范，"
                "强烈建议在 PR 描述中直接贴出图表预览，方便论文手与建模手核查英文字号、坐标单位与配色。"
            )

    for w in warnings:
        gh_warn(w)
    for e in errors:
        gh_error(e)

    status_badge = "PASS" if not errors else "FAIL"
    summary_lines = [
        f"### PR #{pr_num} 元数据与分支流向检查 — **{status_badge}**",
        "",
        "| 检查维度 | 当前值 | 状态 |",
        "| :--- | :--- | :---: |",
        f"| PR 标题 | `{title}` | {'✅' if m_title else '❌'} |",
        f"| 分支合入流向 | `{head_ref}` → `{base_ref}` | {'❌' if (base_ref == 'main' and head_ref != 'dev' and not head_ref.startswith('hotfix/')) else '✅'} |",
        f"| Draft 状态 | `{is_draft}` | ℹ️ |",
        f"| 描述有效字数 | `{len(cleaned_body)}` 字符 | {'✅' if len(cleaned_body) >= 15 else ('⚠️' if is_draft else '❌')} |",
    ]
    if warnings:
        summary_lines.append("\n**提示 / 警告**：\n" + "\n".join(f"- ⚠️ {w}" for w in warnings))
    if errors:
        summary_lines.append("\n**阻断项（需修复后重推或更新 PR）**：\n" + "\n".join(f"- ❌ {e}" for e in errors))
    append_summary("\n".join(summary_lines) + "\n")

    print(f"[pr-meta] 校验完成: errors={len(errors)}, warnings={len(warnings)}")
    return 1 if errors else 0


# ---------------------------------------------------------------------------
# Subcommand 2: Changed Files Red-Line & Path Hygiene Scan
# ---------------------------------------------------------------------------

def _scan_file_for_hardcoded_paths(fpath: Path, rel_posix: str) -> list[tuple[int, str]]:
    hits: list[tuple[int, str]] = []
    if rel_posix.startswith(SELF_REL_DIR):
        return hits

    if fpath.suffix.lower() == ".ipynb":
        try:
            nb = json.loads(fpath.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            return hits
        for idx, cell in enumerate(nb.get("cells", []), start=1):
            src_lines = cell.get("source", [])
            if isinstance(src_lines, str):
                src_lines = src_lines.splitlines()
            for line in src_lines:
                for rx in (WIN_ABS_RE, UNIX_HOME_RE):
                    m = rx.search(line)
                    if m:
                        hits.append((idx, m.group(1)))
            for out in cell.get("outputs", []):
                out_text = json.dumps(out, ensure_ascii=False)
                for rx in (WIN_ABS_RE, UNIX_HOME_RE):
                    m = rx.search(out_text)
                    if m:
                        hits.append((idx, f"[Notebook 输出含本机路径] {m.group(1)}"))
                        break
        return hits

    try:
        text = fpath.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return hits

    for lineno, line in enumerate(text.splitlines(), start=1):
        # Ignore URI schemes like file:/// only in Markdown docs, NEVER in code files
        for rx in (WIN_ABS_RE, UNIX_HOME_RE):
            for m in rx.finditer(line):
                candidate = m.group(1)
                # Guard against false match on drive-like regex patterns inside regex definitions
                if candidate.startswith(("A-Za-z", "a-zA-Z")):
                    continue
                hits.append((lineno, candidate))
    return hits


def run_files_check(
    changed_files: Sequence[str],
    base_sha: str | None = None,
    head_sha: str | None = None,
    root: Path = REPO_ROOT,
) -> int:
    errors = 0
    warnings = 0

    for rel in changed_files:
        rel_posix = rel.replace("\\", "/")
        fpath = root / rel_posix
        if not fpath.is_file():
            continue

        parts_lower = {p.lower() for p in Path(rel_posix).parts}
        name_lower = fpath.name.lower()
        suffix_lower = fpath.suffix.lower()

        # 1. Temp / OS / Office lock / LaTeX intermediate artifacts
        if (
            (parts_lower & FORBIDDEN_PATH_PARTS)
            or name_lower in FORBIDDEN_FILENAMES
            or name_lower.startswith("~$")
            or name_lower.endswith(".synctex.gz")
            or suffix_lower in FORBIDDEN_TEMP_EXTS
        ):
            gh_error(
                f"严禁提交临时缓存、编译中间产物或系统文件 `{rel_posix}`，请从 Git 索引移除并确认 `.gitignore` 生效。",
                file=rel_posix,
            )
            errors += 1
            continue

        # 2. Forbidden raw dataset / binary cache / model weight extensions
        if suffix_lower in FORBIDDEN_DATA_EXTS:
            gh_error(
                f"严禁将原始数据、重构缓存或二进制权重 `{rel_posix}` ({suffix_lower}) 提交入库！"
                " 2026 APMCM B 的 .xlsb / .npz 请通过团队共享目录分发并由 preprocess_core.py 指纹校验，"
                "仓库仅保留代码、文档、CSV/JSON 指标表与高清论文图表。",
                file=rel_posix,
            )
            errors += 1
            continue

        # 3. File size check (>50 MB block, >10 MB warning)
        size = fpath.stat().st_size
        if size > MAX_FILE_BYTES:
            gh_error(
                f"文件 `{rel_posix}` 体积 ({size / (1024 * 1024):.2f} MB) 超过 50 MB 红线上限！",
                file=rel_posix,
            )
            errors += 1
        elif size > WARN_FILE_BYTES:
            gh_warn(
                f"文件 `{rel_posix}` 体积较大 ({size / (1024 * 1024):.2f} MB > 10 MB)，请确认是否为必要的矢量图/文献资料而非未压缩缓存。",
                file=rel_posix,
            )
            warnings += 1

        # 4. Unresolved Git merge conflict markers
        if suffix_lower in TEXT_CONFLICT_EXTS and size <= 5 * 1024 * 1024:
            content = fpath.read_text(encoding="utf-8", errors="replace")
            m_conf = CONFLICT_MARKER_RE.search(content)
            if m_conf:
                line_no = content[: m_conf.start()].count("\n") + 1
                gh_error(f"检测到未解决的 Git 合并冲突标记，请先清理冲突后再提交。", file=rel_posix, line=line_no)
                errors += 1

        # 5. Zero local hardcoded path check (hard error on code/configs/notebooks; gentle notice on docs/*.md)
        if suffix_lower in CODE_SCAN_EXTS:
            path_hits = _scan_file_for_hardcoded_paths(fpath, rel_posix)
            for line_no, snippet in path_hits[:5]:
                gh_error(
                    f"检测到本机绝对路径 `{snippet}`（触犯 L0-C5 零本机路径红线）！"
                    " 请统一改用 `pathlib.Path` 项目相对路径或环境变量（如 `APMCM_CACHE_DIR` / `APMCM_RAW_DIR`）。",
                    file=rel_posix,
                    line=line_no,
                )
                errors += 1
        elif suffix_lower == ".md" and not rel_posix.startswith(("CONTRIBUTING.md", "README.md", ".github/")):
            content = fpath.read_text(encoding="utf-8", errors="replace")
            # Strip file:/// archival markdown links before checking raw paths in docs
            stripped = re.sub(r"file:///[A-Za-z]:/[^\s)\"]+", "", content)
            m_doc = WIN_ABS_RE.search(stripped)
            if m_doc:
                gh_notice(
                    f"文档包含工作台本机路径引用 `{m_doc.group(1)}`（归档说明文档不阻断合入，但正式论文与 README 请勿保留本机路径）。",
                    file=rel_posix,
                )

    # 6. Diff granularity check (>400 lines of code warning per CONTRIBUTING.md §3.1.2)
    added, deleted = get_code_diff_lines(base_sha, head_sha, root=root)
    total_code_delta = added + deleted
    base_ref_env = os.environ.get("GITHUB_BASE_REF", "")
    if total_code_delta > 400 and base_ref_env not in ("main",):
        gh_warn(
            f"本次 PR 代码有效改动达 {total_code_delta} 行 (+{added} / -{deleted})，超过建议的 400 行单次粒度。"
            " 若非阶段性集成分支合入，建议后续按模块（底座 / 核心算法 / 盲测验收 / 绘图）拆小 PR 以提升 Review 效率。"
        )
        warnings += 1

    # 7. Compute path-smart job routing flags for downstream CI jobs
    has_py_in_repo = any(
        p.is_file()
        for sub in ("src", "scripts", "mmsel", "tests")
        if (root / sub).is_dir()
        for p in (root / sub).rglob("*.py")
    )
    has_results_in_repo = (root / "results").is_dir() and any((root / "results").rglob("*.csv"))

    touches_python_or_ci = any(
        f.endswith((".py", ".ipynb"))
        or f in ("requirements.txt", "requirements-dev.txt", "pyproject.toml", "pytest.ini")
        or f.startswith((".github/workflows/", ".github/scripts/", "src/", "scripts/", "tests/", "mmsel/"))
        for f in changed_files
    )
    touches_results = any(
        f.startswith("results/") or (f.endswith((".csv", ".json")) and not f.startswith(("paper/", "knowledge/")))
        for f in changed_files
    )
    touches_paper_viz = any(
        f.startswith(("paper/", "figures/", "knowledge/"))
        or Path(f).suffix.lower() in {".tex", ".bib", ".png", ".svg", ".pdf", ".json"}
        for f in changed_files
    )

    needs_verify = "true" if (touches_python_or_ci or touches_results or (has_py_in_repo and base_ref_env in ("dev", "main"))) else "false"
    if touches_results and not has_py_in_repo and not touches_python_or_ci and has_results_in_repo:
        needs_verify = "true"
    needs_paper_viz = "true" if touches_paper_viz else "false"

    set_gh_output("needs_verify", needs_verify)
    set_gh_output("needs_paper_viz", needs_paper_viz)

    append_summary(
        "\n".join(
            [
                f"### 变更文件与红线扫描 — **{'PASS' if errors == 0 else 'FAIL'}**",
                f"- 扫描新增/修改文件数：`{len(changed_files)}`（代码行变动 `+{added} / -{deleted}`）",
                f"- 阻断错误：`{errors}` 项 | 警告提示：`{warnings}` 项",
                f"- 触发算法/结果门禁验证：`{needs_verify}` | 触发论文/图表规范检查：`{needs_paper_viz}`",
                "",
            ]
        )
    )

    print(f"[files] 扫描完成: files={len(changed_files)}, errors={errors}, warnings={warnings}")
    return 1 if errors > 0 else 0


# ---------------------------------------------------------------------------
# Subcommand 3: Static Python Quality, Reproducibility & Paper/Viz Checks
# ---------------------------------------------------------------------------

def _iter_repo_python_files(root: Path) -> Iterable[Path]:
    skip_dirs = FORBIDDEN_PATH_PARTS | {".git", "node_modules", "build", "dist"}
    for p in sorted(root.rglob("*.py")):
        if any(part in skip_dirs for part in p.parts):
            continue
        yield p


def run_static_python_check(root: Path = REPO_ROOT) -> int:
    py_files = list(_iter_repo_python_files(root))
    if not py_files:
        print("[static-py] 仓库当前分支尚无 Python 源码文件，跳过语法与可复现性扫描。")
        return 0

    errors = 0
    warnings = 0

    # 1. Bytecode & AST syntax check across all .py files
    for pf in py_files:
        rel = pf.relative_to(root).as_posix()
        try:
            src = pf.read_text(encoding="utf-8")
            ast.parse(src, filename=rel)
            py_compile.compile(str(pf), doraise=True)
        except Exception as exc:
            gh_error(f"Python 语法或编码解析失败: {exc}", file=rel)
            errors += 1
            continue

        # 2. Reproducibility seed check on modeling scripts (src/ & scripts/)
        if rel.startswith(("src/", "scripts/")) and not pf.name.startswith("__"):
            uses_rng = bool(
                re.search(
                    r"\b(?:np\.random\.(?:rand|randn|randint|choice|uniform|normal)|random\.(?:random|randint|choice|sample)|train_test_split|MLPRegressor|RandomForest|SVR)\b",
                    src,
                )
            )
            has_seed = bool(
                re.search(
                    r"\b(?:SEED_DEFAULT|default_rng|random_state\s*=|seed\s*=|np\.random\.seed|random\.seed|manual_seed)\b",
                    src,
                )
            )
            if uses_rng and not has_seed:
                gh_warn(
                    "检测到随机采样或机器学习调用但未发现显式随机种子（团队规范 `SEED_DEFAULT = 2026` / `default_rng(seed)`），请确认结果可精确复现。",
                    file=rel,
                )
                warnings += 1

    # 3. Critical runtime-bug lint via ruff (if installed): E9 (syntax), F63 (invalid print/tuple), F7 (break/return), F82 (undefined name)
    ruff_bin = shutil.which("ruff")
    if ruff_bin:
        cmd = [ruff_bin, "check", "--select", "E9,F63,F7,F82", "--output-format", "concise", str(root)]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            for line in res.stdout.splitlines():
                if line.strip():
                    gh_error(f"Ruff 致命静态错误 (未定义变量/语法异常): {line}")
                    errors += 1

    append_summary(
        f"### Python 语法与可复现性静态检查 — **{'PASS' if errors == 0 else 'FAIL'}**\n"
        f"- 校验 Python 文件数：`{len(py_files)}` | 阻断错误：`{errors}` | 随机种子提醒：`{warnings}`\n"
    )
    print(f"[static-py] 完成: py_files={len(py_files)}, errors={errors}, warnings={warnings}")
    return 1 if errors > 0 else 0


def _read_png_dimensions(fpath: Path) -> tuple[int, int] | None:
    try:
        with fpath.open("rb") as f:
            header = f.read(24)
        if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
            return None
        width, height = struct.unpack(">II", header[16:24])
        return int(width), int(height)
    except Exception:
        return None


def run_paper_viz_check(changed_files: Sequence[str], root: Path = REPO_ROOT) -> int:
    errors = 0
    warnings = 0
    checked_json = 0
    checked_figs = 0
    checked_tex = 0

    for rel in changed_files:
        rel_posix = rel.replace("\\", "/")
        fpath = root / rel_posix
        if not fpath.is_file():
            continue
        suf = fpath.suffix.lower()

        # 1. JSON schema/syntax validity (e.g. paper/literature/*.json, q2_delay_q3_contract.json)
        if suf == ".json":
            checked_json += 1
            try:
                json.loads(fpath.read_text(encoding="utf-8-sig"))
            except Exception as exc:
                gh_error(f"JSON 格式解析失败: {exc}", file=rel_posix)
                errors += 1

        # 2. PNG / SVG / PDF figure integrity & publication resolution check
        elif suf == ".png":
            checked_figs += 1
            dims = _read_png_dimensions(fpath)
            if dims is None:
                gh_error("PNG 文件头损坏或并非合法的 PNG 图像文件。", file=rel_posix)
                errors += 1
            else:
                w, h = dims
                if rel_posix.startswith("figures/") and max(w, h) < 1200:
                    gh_warn(
                        f"论文目录图片分辨率较低 ({w}x{h} px)，APMCM 英文正文插图建议至少 300 DPI（宽度 >= 1600 px）或优先导出 PDF/SVG 矢量图。",
                        file=rel_posix,
                    )
                    warnings += 1
        elif suf == ".svg":
            checked_figs += 1
            txt = fpath.read_text(encoding="utf-8", errors="replace")
            if "<svg" not in txt.lower():
                gh_error("SVG 文件缺少合法 `<svg>` 根节点。", file=rel_posix)
                errors += 1
        elif suf == ".pdf" and rel_posix.startswith("figures/"):
            checked_figs += 1
            with fpath.open("rb") as f:
                magic = f.read(5)
            if magic != b"%PDF-":
                gh_error("PDF 矢量图文件头损坏（非 `%PDF-`）。", file=rel_posix)
                errors += 1

        # 3. LaTeX environment balance & missing \includegraphics asset check
        elif suf == ".tex":
            checked_tex += 1
            tex_raw = fpath.read_text(encoding="utf-8", errors="replace")
            # Strip comments (unescaped %)
            tex_clean = re.sub(r"(?<!\\)%.*", "", tex_raw)
            stack: list[tuple[str, int]] = []
            for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", tex_clean):
                kind, env = m.group(1), m.group(2).strip()
                lno = tex_clean[: m.start()].count("\n") + 1
                if kind == "begin":
                    stack.append((env, lno))
                else:
                    if not stack or stack[-1][0] != env:
                        exp = stack[-1][0] if stack else "无对应 \\begin"
                        gh_error(
                            f"LaTeX 环境不闭合：第 {lno} 行遇到 `\\end{{{env}}}`，但当前栈顶为 `{exp}`。",
                            file=rel_posix,
                            line=lno,
                        )
                        errors += 1
                        break
                    stack.pop()
            else:
                if stack:
                    env, lno = stack[-1]
                    gh_error(f"LaTeX 环境 `\\begin{{{env}}}` 未闭合。", file=rel_posix, line=lno)
                    errors += 1

            # Check \includegraphics paths relative to .tex directory or paper/
            for m_img in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex_clean):
                img_ref = m_img.group(1).strip()
                if "$" in img_ref or "\\" in img_ref:
                    continue
                cand_bases = [fpath.parent / img_ref, root / "paper" / img_ref, root / img_ref]
                exts = ["", ".pdf", ".png", ".jpg", ".jpeg", ".eps"]
                found = any((b.parent / (b.name + ex)).is_file() for b in cand_bases for ex in exts)
                if not found:
                    lno = tex_clean[: m_img.start()].count("\n") + 1
                    gh_warn(
                        f"LaTeX 引用图片 `{img_ref}` 在仓库中未找到对应文件，请确认图片是否漏提。",
                        file=rel_posix,
                        line=lno,
                    )
                    warnings += 1

        # 4. BibTeX duplicate key check
        elif suf == ".bib":
            bib_txt = fpath.read_text(encoding="utf-8", errors="replace")
            keys = re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_txt)
            seen: set[str] = set()
            for k in keys:
                if k in seen:
                    gh_error(f"BibTeX 存在重复引用键 `{k}`，会导致编译冲突。", file=rel_posix)
                    errors += 1
                seen.add(k)

    append_summary(
        f"### 论文、文献与图表资产检查 — **{'PASS' if errors == 0 else 'FAIL'}**\n"
        f"- 校验 JSON: `{checked_json}` | 图表 (PNG/SVG/PDF): `{checked_figs}` | LaTeX `.tex`: `{checked_tex}`\n"
        f"- 阻断错误: `{errors}` | 规范提示: `{warnings}`\n"
    )
    print(f"[paper-viz] 完成: json={checked_json}, figs={checked_figs}, tex={checked_tex}, errors={errors}, warnings={warnings}")
    return 1 if errors > 0 else 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="wehhew/math-modeling PR CI Guard")
    parser.add_argument(
        "mode",
        choices=("pr-meta", "files", "static-py", "paper-viz", "local"),
        help="Check mode to run",
    )
    parser.add_argument("--root", type=str, default=str(REPO_ROOT), help="Repository root directory")
    parser.add_argument("--base-sha", type=str, default=os.environ.get("BASE_SHA"), help="Base commit SHA")
    parser.add_argument("--head-sha", type=str, default=os.environ.get("HEAD_SHA"), help="Head commit SHA")
    parser.add_argument(
        "--event-path",
        type=str,
        default=os.environ.get("GITHUB_EVENT_PATH"),
        help="Path to GitHub event JSON payload",
    )
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    changed = get_changed_files(args.base_sha, args.head_sha, root=root)

    if args.mode == "pr-meta":
        ev = Path(args.event_path) if args.event_path else None
        return run_pr_meta_check(ev, changed)
    if args.mode == "files":
        return run_files_check(changed, base_sha=args.base_sha, head_sha=args.head_sha, root=root)
    if args.mode == "static-py":
        return run_static_python_check(root=root)
    if args.mode == "paper-viz":
        return run_paper_viz_check(changed, root=root)
    if args.mode == "local":
        print(f"=== 本地提交前全量 PR 门禁预检 (root={root}) ===")
        rc = 0
        rc |= run_files_check(changed, base_sha=args.base_sha, head_sha=args.head_sha, root=root)
        rc |= run_static_python_check(root=root)
        rc |= run_paper_viz_check(changed, root=root)
        # Also invoke synthetic smoke & committed results gate audit if scripts exist
        for sub_script in ("smoke_apmcm_b.py", "audit_results_gates.py"):
            sp = Path(__file__).resolve().parent / sub_script
            if sp.is_file():
                r = subprocess.run([sys.executable, str(sp), "--root", str(root)])
                if r.returncode != 0:
                    rc = 1
        print(f"\n=== 本地预检结果: {'ALL PASS' if rc == 0 else 'FAILED (请修复上述报错后再提交 PR)'} ===")
        return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
