"""读取随工具分发的方法卡与讲义相对路径。"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE = ROOT / "knowledge"
SELECTION = KNOWLEDGE / "selection"
COURSE = KNOWLEDGE / "course"


def course_rel(*parts: str) -> str:
    return str(Path("knowledge") / "course" / Path(*parts))


@lru_cache(maxsize=1)
def method_cards() -> dict:
    path = SELECTION / "method-cards.json"
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def methods() -> list[dict]:
    return list(method_cards()["methods"])


@lru_cache(maxsize=1)
def method_by_id() -> dict[str, dict]:
    return {item["chapter_id"]: item for item in methods()}


def load_schema(name: str) -> dict:
    path = SELECTION / name
    return json.loads(path.read_text(encoding="utf-8"))


def lecture_link(chapter_id: str) -> dict:
    card = method_by_id()[chapter_id]
    markdown = course_rel(card["paths"]["markdown"])
    return {
        "chapter_id": chapter_id,
        "title": card["title"],
        "markdown_path": markdown,
        "html_path": f"knowledge/course/html/{chapter_id}.html",
        "example_path": course_rel(card["paths"]["example"]),
    }


def chapter_exists(chapter_id: str) -> bool:
    card = method_by_id().get(chapter_id)
    if not card:
        return False
    return (COURSE / card["paths"]["markdown"]).is_file()
