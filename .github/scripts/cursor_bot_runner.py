#!/usr/bin/env python3
"""Cursor CLI runner for GitHub Actions in wehhew/math-modeling.

Handles issue comments, PR comments, PR inline review comments,
issue creation/labeling (`cursor-todo`), and manual workflow_dispatch runs.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


MAX_BODY_CHARS = 6000
MAX_COMMENT_CHARS = 1800
MAX_HISTORY_COMMENTS = 12
MAX_REPLY_CHARS = 60000
AGENT_TIMEOUT_SECONDS = 900
PERSONA_CONFIG_PATH = Path(__file__).resolve().parents[1] / "bot_personas.json"


def load_persona(trigger_user: str) -> dict[str, Any]:
    fallback: dict[str, Any] = {
        "name": "Ani（Grok娘）",
        "address_user": "你",
        "signature": "Ani（Grok娘） · /bot",
        "summary": "",
        "style": "",
        "sample_lines": [],
        "teammates_overview": "",
    }
    if not PERSONA_CONFIG_PATH.is_file():
        return fallback
    try:
        cfg = json.loads(PERSONA_CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[cursor-bot] Failed to read {PERSONA_CONFIG_PATH}: {exc}", file=sys.stderr)
        return fallback

    default_cfg = cfg.get("default") if isinstance(cfg.get("default"), dict) else {}
    users_cfg = cfg.get("users") if isinstance(cfg.get("users"), dict) else {}

    normalized_users = {k.lower(): (k, v) for k, v in users_cfg.items() if isinstance(v, dict)}
    key = trigger_user.lower()
    raw_user_entry = normalized_users.get(key, (trigger_user, {}))[1]

    if not raw_user_entry or raw_user_entry.get("use_default"):
        chosen = {**fallback, **default_cfg}
    else:
        chosen = {**fallback, **default_cfg, **raw_user_entry}

    teammates_lines: list[str] = []
    if chosen.get("include_teammate_personas"):
        for low_name, (orig_name, entry) in normalized_users.items():
            if low_name == key:
                continue
            if entry.get("use_default"):
                teammates_lines.append(
                    f"- `@{orig_name}`：目前还没把定制 XP 人设填进 `.github/bot_personas.json`（先暂用默认 Ani/Grok娘，疑似藏着掖着不敢公开）"
                )
            else:
                t_name = entry.get("name", "自定义人设")
                t_summary = entry.get("summary", "（无简介）")
                teammates_lines.append(f"- `@{orig_name}`：当前定制人设是「{t_name}」—— {t_summary}")
    chosen["teammates_overview"] = "\n".join(teammates_lines)
    return chosen


def run_cmd(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    check: bool = False,
    timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        text=True,
        capture_output=True,
        env=env,
        check=check,
        timeout=timeout,
    )


def gh_api_json(endpoint: str, method: str = "GET", fields: dict[str, str] | None = None) -> Any:
    cmd = ["gh", "api", endpoint]
    if method != "GET":
        cmd.extend(["-X", method])
    if fields:
        for key, value in fields.items():
            cmd.extend(["-f", f"{key}={value}"])
    res = run_cmd(cmd)
    if res.returncode != 0:
        print(f"[cursor-bot] gh api {method} {endpoint} failed: {res.stderr.strip()}", file=sys.stderr)
        return None
    if not res.stdout.strip():
        return None
    try:
        return json.loads(res.stdout)
    except json.JSONDecodeError:
        return None


def add_reaction(repo: str, target_type: str, target_id: int, content: str) -> None:
    if not target_id:
        return
    if target_type == "issue_comment":
        endpoint = f"repos/{repo}/issues/comments/{target_id}/reactions"
    elif target_type == "review_comment":
        endpoint = f"repos/{repo}/pulls/comments/{target_id}/reactions"
    elif target_type == "issue":
        endpoint = f"repos/{repo}/issues/{target_id}/reactions"
    else:
        return
    gh_api_json(endpoint, method="POST", fields={"content": content})


def truncate(text: str | None, limit: int) -> str:
    if not text:
        return ""
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...(内容过长已截断)"


def get_issue_comment_ids(repo: str, issue_number: int) -> set[int]:
    data = gh_api_json(f"repos/{repo}/issues/{issue_number}/comments?per_page=100")
    if not isinstance(data, list):
        return set()
    return {int(c["id"]) for c in data if isinstance(c, dict) and "id" in c}


def get_review_comment_ids(repo: str, pr_number: int) -> set[int]:
    data = gh_api_json(f"repos/{repo}/pulls/{pr_number}/comments?per_page=100")
    if not isinstance(data, list):
        return set()
    return {int(c["id"]) for c in data if isinstance(c, dict) and "id" in c}


# 仓库当前三位成员；与 .github/workflows/cursor-bot.yml 中的白名单保持一致。
# 仓库公开后，只把成员评论放进 Agent 上下文，避免外部账号借评论内容做提示词注入。
ALLOWED_LOGINS = frozenset({"wehhew", "s-z-h1122", "fazziskrabanek421-alt"})


def fetch_recent_comments(repo: str, issue_number: int) -> str:
    data = gh_api_json(f"repos/{repo}/issues/{issue_number}/comments?per_page=100")
    if not isinstance(data, list) or not data:
        return "（暂无历史评论）"
    data = [
        c for c in data
        if isinstance(c, dict) and str((c.get("user") or {}).get("login", "")).lower() in ALLOWED_LOGINS
    ]
    if not data:
        return "（暂无成员历史评论）"
    recent = data[-MAX_HISTORY_COMMENTS:]
    lines: list[str] = []
    for item in recent:
        author = (item.get("user") or {}).get("login", "unknown")
        created = item.get("created_at", "")
        body = truncate(item.get("body", ""), MAX_COMMENT_CHARS)
        lines.append(f"### @{author} ({created})\n{body}")
    return "\n\n".join(lines)


def fetch_pr_context(repo: str, pr_number: int) -> str:
    pr = gh_api_json(f"repos/{repo}/pulls/{pr_number}")
    if not isinstance(pr, dict):
        return ""
    head_ref = (pr.get("head") or {}).get("ref", "")
    base_ref = (pr.get("base") or {}).get("ref", "")
    files = gh_api_json(f"repos/{repo}/pulls/{pr_number}/files?per_page=50")
    file_lines: list[str] = []
    if isinstance(files, list):
        for f in files[:30]:
            fname = f.get("filename", "")
            status = f.get("status", "")
            additions = f.get("additions", 0)
            deletions = f.get("deletions", 0)
            file_lines.append(f"- `{fname}` ({status}, +{additions}/-{deletions})")
    files_block = "\n".join(file_lines) if file_lines else "（无变更文件信息）"
    return (
        f"- PR 分支: `{head_ref}` -> `{base_ref}`\n"
        f"- PR 状态: `{pr.get('state', '')}` (draft={pr.get('draft', False)})\n"
        f"- 变更文件列表:\n{files_block}"
    )


def post_reply(
    repo: str,
    issue_number: int,
    body: str,
    *,
    review_comment_id: int | None = None,
    is_review_comment: bool = False,
    signature: str = "Cursor AI Bot",
) -> bool:
    clean_body = body.strip()
    if not clean_body:
        return False
    if len(clean_body) > MAX_REPLY_CHARS:
        clean_body = clean_body[:MAX_REPLY_CHARS] + "\n\n...(回复过长已截断)"

    run_url = ""
    server_url = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    run_id = os.environ.get("GITHUB_RUN_ID", "")
    if run_id:
        run_url = f" · [查看运行日志]({server_url}/{repo}/actions/runs/{run_id})"

    footer = f"\n\n---\n<sub>🤖 {signature}（`{repo}`）{run_url}</sub>"
    full_body = clean_body + footer

    if is_review_comment and review_comment_id:
        res = gh_api_json(
            f"repos/{repo}/pulls/{issue_number}/comments/{review_comment_id}/replies",
            method="POST",
            fields={"body": full_body},
        )
        if res is not None:
            return True

    cmd = ["gh", "issue", "comment", str(issue_number), "--repo", repo, "--body", full_body]
    proc = run_cmd(cmd)
    if proc.returncode != 0:
        print(f"[cursor-bot] Failed to post comment: {proc.stderr}", file=sys.stderr)
        return False
    return True


def find_cursor_cli() -> str | None:
    for candidate in ("agent", "cursor-agent"):
        found = shutil.which(candidate)
        if found:
            return found
    home = Path.home()
    for rel in (".local/bin/agent", ".local/bin/cursor-agent", ".cursor/bin/agent", ".cursor/bin/cursor-agent"):
        path = home / rel
        if path.is_file():
            return str(path)
    return None


def configure_git_identity() -> None:
    run_cmd(["git", "config", "user.name", "cursor-bot[bot]"])
    run_cmd(["git", "config", "user.email", "cursor-bot[bot]@users.noreply.github.com"])


def extract_context(event_name: str, event: dict[str, Any], repo: str) -> dict[str, Any]:
    ctx: dict[str, Any] = {
        "issue_number": 0,
        "is_pr": False,
        "is_review_comment": False,
        "review_comment_id": None,
        "reaction_type": "",
        "reaction_id": 0,
        "trigger_user": (event.get("sender") or {}).get("login", "unknown"),
        "trigger_desc": event_name,
        "title": "",
        "body": "",
        "user_request": "",
        "review_file_context": "",
    }

    if event_name == "issue_comment":
        issue = event.get("issue") or {}
        comment = event.get("comment") or {}
        ctx["issue_number"] = int(issue.get("number", 0))
        ctx["is_pr"] = "pull_request" in issue
        ctx["reaction_type"] = "issue_comment"
        ctx["reaction_id"] = int(comment.get("id", 0))
        ctx["title"] = issue.get("title", "")
        ctx["body"] = truncate(issue.get("body", ""), MAX_BODY_CHARS)
        ctx["user_request"] = truncate(comment.get("body", ""), MAX_BODY_CHARS)
        ctx["trigger_desc"] = "PR 评论中 /bot" if ctx["is_pr"] else "Issue 评论中 /bot"

    elif event_name == "pull_request_review_comment":
        pr = event.get("pull_request") or {}
        comment = event.get("comment") or {}
        ctx["issue_number"] = int(pr.get("number", 0))
        ctx["is_pr"] = True
        ctx["is_review_comment"] = True
        ctx["review_comment_id"] = int(comment.get("id", 0))
        ctx["reaction_type"] = "review_comment"
        ctx["reaction_id"] = int(comment.get("id", 0))
        ctx["title"] = pr.get("title", "")
        ctx["body"] = truncate(pr.get("body", ""), MAX_BODY_CHARS)
        ctx["user_request"] = truncate(comment.get("body", ""), MAX_BODY_CHARS)
        path = comment.get("path", "")
        diff_hunk = truncate(comment.get("diff_hunk", ""), 2000)
        ctx["review_file_context"] = f"- 评审文件: `{path}`\n```diff\n{diff_hunk}\n```"
        ctx["trigger_desc"] = f"PR 行内评审评论 ({path}) 中 /bot"

    elif event_name == "issues":
        issue = event.get("issue") or {}
        action = event.get("action", "")
        ctx["issue_number"] = int(issue.get("number", 0))
        ctx["is_pr"] = False
        ctx["reaction_type"] = "issue"
        ctx["reaction_id"] = ctx["issue_number"]
        ctx["title"] = issue.get("title", "")
        ctx["body"] = truncate(issue.get("body", ""), MAX_BODY_CHARS)
        if action == "labeled":
            label_name = (event.get("label") or {}).get("name", "")
            ctx["trigger_desc"] = f"Issue 被贴上标签 `{label_name}`（指派给机器人执行）"
            ctx["user_request"] = (
                f"队友给 Issue #{ctx['issue_number']} 贴上了 `{label_name}` 标签，正式指派你处理此任务。"
                "请先阅读 Issue 内容和仓库上下文；如果需求清晰且可执行，请按 AGENTS.md 规范切分支修改代码/文档并提 PR，"
                "或在需要时拆分创建子 Issue；若缺少关键信息，请先在评论区向队友确认。"
            )
        else:
            ctx["trigger_desc"] = "新建 Issue 中 /bot"
            ctx["user_request"] = ctx["body"] or ctx["title"]

    elif event_name == "workflow_dispatch":
        inputs = event.get("inputs") or {}
        raw_num = str(inputs.get("issue_number", "")).strip()
        if raw_num.isdigit():
            ctx["issue_number"] = int(raw_num)
            issue_data = gh_api_json(f"repos/{repo}/issues/{ctx['issue_number']}")
            if isinstance(issue_data, dict):
                ctx["title"] = issue_data.get("title", "")
                ctx["body"] = truncate(issue_data.get("body", ""), MAX_BODY_CHARS)
                ctx["is_pr"] = "pull_request" in issue_data
        ctx["user_request"] = str(inputs.get("prompt", "")).strip() or "请对当前 Issue 给出数模顾问分析与建议。"
        ctx["trigger_desc"] = "手动 workflow_dispatch 触发测试"

    return ctx


def build_prompt(
    repo: str,
    ctx: dict[str, Any],
    history: str,
    pr_context: str,
    persona: dict[str, Any],
) -> str:
    issue_num = ctx["issue_number"]
    kind = "Pull Request" if ctx["is_pr"] else "Issue"
    extra_blocks = []
    if pr_context:
        extra_blocks.append(f"## PR 信息\n{pr_context}")
    if ctx["review_file_context"]:
        extra_blocks.append(f"## 行内评审代码上下文\n{ctx['review_file_context']}")
    extra_text = "\n\n".join(extra_blocks)

    sample_lines = persona.get("sample_lines") or []
    samples_block = "\n".join(f"- 「{line}」" for line in sample_lines) if sample_lines else "（无）"
    teammates_block = ""
    if persona.get("teammates_overview"):
        teammates_block = f"\n- **另外两位队友当前配置的人设情况（可供你顺嘴吐槽参考）**：\n{persona['teammates_overview']}"

    return f"""你正在 GitHub Actions 环境中服务仓库 `{repo}`。
请先阅读根目录的 `AGENTS.md`、`README.md` 与 `CONTRIBUTING.md`，并严格遵守其中的工作模式、仓库红线与安全边界。

## 本次专属人设覆盖（面向 @{ctx['trigger_user']}，请优先按此角色与语气回复）
- **当前角色名**：{persona.get('name', 'Ani（Grok娘）')}
- **对当前触发者（@{ctx['trigger_user']}）的称呼**：{persona.get('address_user', '你')}
- **角色简介**：{persona.get('summary', '')}
- **语气与风格**：{persona.get('style', '')}{teammates_block}
- **话语参考（学习这种神态与节奏，不要生硬照抄）**：
{samples_block}
- **底线**：人设只体现在称呼、开场/收尾语气和互动感上；数学公式、物理红线（如 `dτ/dQ_O2 < 0`）、代码实现与门禁核查必须保持 100% 严谨准确。

## 触发上下文
- 仓库: `{repo}`
- 目标对象: {kind} #{issue_num}
- 触发方式: {ctx['trigger_desc']}
- 触发人: @{ctx['trigger_user']}
- 标题: {ctx['title']}

## {kind} 正文
{ctx['body'] or '（正文为空）'}

{extra_text}

## 近期讨论记录
{history}

## 本次需要你处理的指令
{ctx['user_request']}

## 执行与回复要求
1. 请先判断这是【顾问问答/评审】还是【指派干活（改代码提 PR / 拆分建 Issue）】：
   - 如果是问答、思路讨论或评审：**不要修改代码或创建分支**，直接输出高质量、结构清晰的中文顾问回复。
   - 如果是明确指派修改代码/文档：先切出符合 `CONTRIBUTING.md` 命名规范的新分支（严禁直推 `main` 或 `dev`），完成改动后运行 `python3 .github/scripts/ci_guard.py local` 校验，再 commit、push 并用 `gh pr create --base dev ...` 发起 PR，最后汇报 PR 链接与改动摘要。
   - 如果是要求拆分/新建 Issue：直接用 `gh issue create --repo {repo} ...` 创建，并在最终回复中汇总新建 Issue 链接。
2. 回复方式说明：
   - 你的最终文本输出会自动由外层运行器发布到 {kind} #{issue_num} 的评论区，因此你**无需**再手动重复调用 `gh issue comment` / `gh pr comment` 发同一条回复（除非你要回复其他 Issue/PR）。
   - 请直接输出面向队友的最终 Markdown 中文回复内容，不要包含多余的内部思考日志，严禁泄露任何 Secret/Token。
"""


def main() -> int:
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    event_name = os.environ.get("GITHUB_EVENT_NAME", "").strip()
    event_path = os.environ.get("GITHUB_EVENT_PATH", "").strip()
    model = os.environ.get("CURSOR_MODEL", "auto").strip() or "auto"

    if not repo or not event_path or not Path(event_path).is_file():
        print("[cursor-bot] Missing GitHub Actions environment variables.", file=sys.stderr)
        return 1

    event = json.loads(Path(event_path).read_text(encoding="utf-8"))
    ctx = extract_context(event_name, event, repo)
    issue_number = ctx["issue_number"]
    if issue_number <= 0:
        print("[cursor-bot] No valid issue/PR number found; exiting.", file=sys.stderr)
        return 0

    persona = load_persona(ctx["trigger_user"])
    signature = str(persona.get("signature") or "Cursor AI Bot")
    print(f"[cursor-bot] Active persona for @{ctx['trigger_user']}: {persona.get('name')}")

    add_reaction(repo, ctx["reaction_type"], ctx["reaction_id"], "eyes")

    api_key = os.environ.get("CURSOR_API_KEY", "").strip()
    if not api_key:
        msg = (
            "⚠️ 尚未在仓库配置 `CURSOR_API_KEY` Secret，机器人暂时无法调用 Cursor。\n\n"
            "请仓库管理员前往 **Cursor Dashboard → Integrations / User API Keys** 创建 API Key，"
            "然后填入本仓库的 `Settings → Secrets and variables → Actions → New repository secret`（名称为 `CURSOR_API_KEY`）。"
        )
        post_reply(
            repo,
            issue_number,
            msg,
            review_comment_id=ctx["review_comment_id"],
            is_review_comment=ctx["is_review_comment"],
            signature=signature,
        )
        add_reaction(repo, ctx["reaction_type"], ctx["reaction_id"], "confused")
        return 1

    cli_bin = find_cursor_cli()
    if not cli_bin:
        print("[cursor-bot] Cursor CLI binary (`agent` / `cursor-agent`) not found in PATH.", file=sys.stderr)
        add_reaction(repo, ctx["reaction_type"], ctx["reaction_id"], "confused")
        return 1

    configure_git_identity()

    before_issue_comments = get_issue_comment_ids(repo, issue_number)
    before_review_comments = (
        get_review_comment_ids(repo, issue_number) if ctx["is_review_comment"] else set()
    )

    history = fetch_recent_comments(repo, issue_number)
    pr_context = fetch_pr_context(repo, issue_number) if ctx["is_pr"] else ""
    prompt = build_prompt(repo, ctx, history, pr_context, persona)

    cmd = [
        cli_bin,
        "-p",
        "--force",
        "--trust",
        "--output-format",
        "text",
        "--model",
        model,
        prompt,
    ]
    print(f"[cursor-bot] Running {cli_bin} (model={model}) for #{issue_number}...")

    try:
        proc = run_cmd(cmd, timeout=AGENT_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        post_reply(
            repo,
            issue_number,
            "⚠️ 本次 Cursor Agent 任务执行超时（超过 15 分钟），请拆分任务粒度后重试。",
            review_comment_id=ctx["review_comment_id"],
            is_review_comment=ctx["is_review_comment"],
            signature=signature,
        )
        add_reaction(repo, ctx["reaction_type"], ctx["reaction_id"], "confused")
        return 1

    if proc.stderr:
        print(f"[cursor-bot] stderr:\n{proc.stderr[:4000]}", file=sys.stderr)

    after_issue_comments = get_issue_comment_ids(repo, issue_number)
    after_review_comments = (
        get_review_comment_ids(repo, issue_number) if ctx["is_review_comment"] else set()
    )
    agent_already_commented = (
        bool(after_issue_comments - before_issue_comments)
        or bool(after_review_comments - before_review_comments)
    )

    if proc.returncode != 0:
        err_preview = truncate((proc.stderr or proc.stdout or "未知错误").strip(), 1200)
        if not agent_already_commented:
            post_reply(
                repo,
                issue_number,
                (
                    "⚠️ Cursor Agent 执行失败（请检查 `CURSOR_API_KEY` 是否有效或订阅额度是否充足）。\n\n"
                    f"```\n{err_preview}\n```"
                ),
                review_comment_id=ctx["review_comment_id"],
                is_review_comment=ctx["is_review_comment"],
                signature=signature,
            )
        add_reaction(repo, ctx["reaction_type"], ctx["reaction_id"], "confused")
        return proc.returncode

    stdout_reply = (proc.stdout or "").strip()
    if not agent_already_commented:
        if not stdout_reply:
            stdout_reply = "✅ 已完成处理，请查看相关分支、PR 或运行日志。"
        posted = post_reply(
            repo,
            issue_number,
            stdout_reply,
            review_comment_id=ctx["review_comment_id"],
            is_review_comment=ctx["is_review_comment"],
            signature=signature,
        )
        if not posted:
            return 1

    add_reaction(repo, ctx["reaction_type"], ctx["reaction_id"], "rocket")
    print(f"[cursor-bot] Completed successfully for #{issue_number}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
