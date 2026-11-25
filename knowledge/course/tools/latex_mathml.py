#!/usr/bin/env python3
"""Convert a restricted TeX math subset to MathML. Offline only."""
from __future__ import annotations

import html as htmlmod
import re

NS = "http://www.w3.org/1998/Math/MathML"

SYMBOLS = {
    "times": "×", "pm": "±", "mp": "∓", "cdot": "·", "cdots": "⋯",
    "ldots": "…", "dots": "…", "infty": "∞", "partial": "∂", "nabla": "∇",
    "sum": "∑", "prod": "∏", "int": "∫", "in": "∈", "notin": "∉",
    "subset": "⊂", "subseteq": "⊆", "supset": "⊃", "cup": "∪", "cap": "∩",
    "setminus": "∖", "to": "→", "rightarrow": "→", "leftarrow": "←",
    "Rightarrow": "⇒", "mapsto": "↦", "le": "≤", "leq": "≤", "ge": "≥",
    "geq": "≥", "ne": "≠", "neq": "≠", "approx": "≈", "sim": "∼",
    "simeq": "≃", "equiv": "≡", "propto": "∝", "oplus": "⊕", "otimes": "⊗",
    "circ": "∘", "bullet": "•", "ell": "ℓ", "langle": "⟨", "rangle": "⟩",
    "vert": "|", "mid": "∣", "parallel": "∥", "perp": "⊥",
    "emptyset": "∅", "varnothing": "∅", "backslash": "\\",
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε",
    "varepsilon": "ε", "zeta": "ζ", "eta": "η", "theta": "θ",
    "vartheta": "ϑ", "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ",
    "nu": "ν", "xi": "ξ", "pi": "π", "varpi": "ϖ", "rho": "ρ",
    "varrho": "ϱ", "sigma": "σ", "varsigma": "ς", "tau": "τ",
    "upsilon": "υ", "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ",
    "omega": "ω", "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ",
    "Xi": "Ξ", "Pi": "Π", "Sigma": "Σ", "Upsilon": "Υ", "Phi": "Φ",
    "Psi": "Ψ", "Omega": "Ω",
}

SPACES = {
    " ": "0.25em", ",": "0.17em", ":": "0.22em", ";": "0.28em",
    "!": "-0.17em", "quad": "1em", "qquad": "2em",
}

FUNCTIONS = {
    "sin", "cos", "tan", "cot", "sec", "csc",
    "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh",
    "log", "ln", "lg", "exp", "det", "dim", "ker", "deg",
    "min", "max", "inf", "sup", "lim", "Pr", "arg",
}

ACCENTS = {
    "hat": "ˆ", "widehat": "ˆ", "bar": "¯", "overline": "¯",
    "tilde": "˜", "widetilde": "˜", "vec": "→", "dot": "˙", "ddot": "¨",
}

OPERATOR_SYMS = {
    "in", "notin", "le", "leq", "ge", "geq", "ne", "neq", "approx", "sim",
    "simeq", "equiv", "to", "rightarrow", "leftarrow", "Rightarrow",
    "times", "pm", "mp", "cdot", "oplus", "otimes", "setminus", "mid",
    "mapsto", "propto", "circ", "parallel", "perp", "cup", "cap",
    "subset", "subseteq", "supset",
}

BIGOPS = {"sum", "prod", "int"}
MO_SYMS = set("+-–—=<>≤≥≠≈∼×·÷/,:*!±")


def _esc(s: str) -> str:
    return htmlmod.escape(s, quote=True)


def tokenize(src: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    i, n = 0, len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "\\":
            if i + 1 >= n:
                out.append(("sym", "\\"))
                break
            nxt = src[i + 1]
            if nxt.isalpha():
                j = i + 2
                while j < n and src[j].isalpha():
                    j += 1
                name = src[i + 1 : j]
                if j < n and src[j] == " ":
                    j += 1
                out.append(("cmd", name))
                i = j
                continue
            if nxt == "\\":
                out.append(("cr", "\\\\"))
                i += 2
                continue
            if nxt in " \t":
                out.append(("space", " "))
                i += 2
                continue
            if nxt == "|":
                out.append(("cmd", "\\|"))
                i += 2
                continue
            out.append(("cmd", nxt))
            i += 2
            continue
        if ch == "{":
            out.append(("lbrace", ch)); i += 1; continue
        if ch == "}":
            out.append(("rbrace", ch)); i += 1; continue
        if ch == "^":
            out.append(("sup", ch)); i += 1; continue
        if ch == "_":
            out.append(("sub", ch)); i += 1; continue
        if ch == "&":
            out.append(("amp", ch)); i += 1; continue
        if ch == "'":
            j = i
            while j < n and src[j] == "'":
                j += 1
            out.append(("prime", src[i:j]))
            i = j
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and src[i + 1].isdigit()):
            j = i
            while j < n and (src[j].isdigit() or src[j] == "."):
                j += 1
            out.append(("num", src[i:j]))
            i = j
            continue
        if ch.isalpha() or "\u4e00" <= ch <= "\u9fff":
            j = i + 1
            if "\u4e00" <= ch <= "\u9fff":
                while j < n and "\u4e00" <= src[j] <= "\u9fff":
                    j += 1
            out.append(("id", src[i:j]))
            i = j
            continue
        out.append(("sym", ch))
        i += 1
    out.append(("end", ""))
    return out


def _mrow(parts: list[str]) -> str:
    parts = [p for p in parts if p]
    if not parts:
        return "<mrow></mrow>"
    if len(parts) == 1:
        return parts[0]
    return "<mrow>" + "".join(parts) + "</mrow>"


class Parser:
    def __init__(self, tokens: list[tuple[str, str]], display: bool = False):
        self.toks = tokens
        self.i = 0
        self.display = display
        self.warnings: list[str] = []

    def kind(self) -> str:
        return self.toks[self.i][0]

    def val(self) -> str:
        return self.toks[self.i][1]

    def get(self) -> tuple[str, str]:
        t = self.toks[self.i]
        if t[0] != "end":
            self.i += 1
        return t

    def eat(self, kind: str, val: str | None = None) -> bool:
        if self.kind() == kind and (val is None or self.val() == val):
            self.get()
            return True
        return False

    def parse_expr(self, stop_cmds: set[str] | None = None) -> str:
        stop_cmds = stop_cmds or set()
        parts: list[str] = []
        while self.kind() not in {"rbrace", "amp", "cr", "end"}:
            if self.kind() == "cmd" and self.val() in stop_cmds:
                break
            parts.append(self.parse_nucl())
        return _mrow(parts)

    def parse_group(self) -> str:
        if self.kind() != "lbrace":
            return self.parse_atom()
        self.get()
        inner = self.parse_expr()
        if not self.eat("rbrace"):
            self.warnings.append("unclosed group")
        return inner

    def parse_atom(self) -> str:
        k = self.kind()
        v = self.val()
        if k == "lbrace":
            return self.parse_group()
        if k == "cmd":
            return self.parse_cmd()
        if k == "num":
            self.get()
            return f"<mn>{_esc(v)}</mn>"
        if k == "id":
            self.get()
            return f"<mi>{_esc(v)}</mi>"
        if k == "sym":
            self.get()
            if v in "()[]|":
                return f'<mo stretchy="false">{_esc(v)}</mo>'
            if v in MO_SYMS or v in "{}":
                return f"<mo>{_esc(v)}</mo>"
            return f"<mi>{_esc(v)}</mi>"
        if k == "prime":
            self.get()
            return f"<mo>{'′' * len(v)}</mo>"
        if k == "space":
            self.get()
            return '<mspace width="0.25em"/>'
        if k in {"amp", "cr", "rbrace", "end", "sup", "sub"}:
            return ""
        self.get()
        self.warnings.append(f"skipped {k}:{v}")
        return ""

    def parse_nucl(self) -> str:
        base = self.parse_atom()
        sub = sup = None
        while True:
            if self.kind() == "prime":
                _, v = self.get()
                primes = f"<mo>{'′' * len(v)}</mo>"
                sup = primes if sup is None else _mrow([sup, primes])
                continue
            if self.kind() == "sub" and sub is None:
                self.get()
                sub = self.parse_script()
                continue
            if self.kind() == "sup" and sup is None:
                self.get()
                sup = self.parse_script()
                continue
            break
        if sub is None and sup is None:
            return base
        is_big = any(f">{SYMBOLS[n]}<" in base for n in BIGOPS)
        is_fn = any(f">{fn}<" in base for fn in ("min", "max", "lim", "sup", "inf"))
        if self.display and (is_big or is_fn):
            if sub is not None and sup is not None:
                return f"<munderover>{base}{sub}{sup}</munderover>"
            if sub is not None:
                return f"<munder>{base}{sub}</munder>"
            return f"<mover>{base}{sup}</mover>"
        if sub is not None and sup is not None:
            return f"<msubsup>{base}{sub}{sup}</msubsup>"
        if sub is not None:
            return f"<msub>{base}{sub}</msub>"
        return f"<msup>{base}{sup}</msup>"

    def parse_script(self) -> str:
        if self.kind() == "lbrace":
            return self.parse_group()
        return self.parse_atom()

    def _read_delim(self) -> str:
        k, v = self.kind(), self.val()
        if k == "cmd":
            self.get()
            if v == ".":
                return ""
            if v == "\\|":
                return "∥"
            if v in ("langle", "rangle", "vert"):
                return SYMBOLS[v]
            if v in ("(", ")", "[", "]", "{", "}", "|"):
                return v
            if v in SYMBOLS:
                return SYMBOLS[v]
            return v
        if k == "sym":
            self.get()
            return v
        return ""

    def parse_cmd(self) -> str:
        _, name = self.get()
        if name == "left":
            left = self._read_delim()
            inner = self.parse_expr(stop_cmds={"right"})
            right = ""
            if self.kind() == "cmd" and self.val() == "right":
                self.get()
                right = self._read_delim()
            parts = []
            if left:
                parts.append(f'<mo stretchy="true">{_esc(left)}</mo>')
            parts.append(inner)
            if right:
                parts.append(f'<mo stretchy="true">{_esc(right)}</mo>')
            return _mrow(parts)
        if name == "right":
            delim = self._read_delim()
            return f'<mo stretchy="true">{_esc(delim)}</mo>' if delim else ""
        if name in {"frac", "tfrac", "dfrac", "binom"}:
            a = self.parse_group()
            b = self.parse_group()
            if name == "binom":
                return '<mrow><mo>(</mo><mfrac linethickness="0">' + a + b + "</mfrac><mo>)</mo></mrow>"
            frac = f"<mfrac>{a}{b}</mfrac>"
            if name == "tfrac":
                return f'<mstyle scriptlevel="1" displaystyle="false">{frac}</mstyle>'
            if name == "dfrac":
                return f'<mstyle displaystyle="true">{frac}</mstyle>'
            return frac
        if name == "sqrt":
            index = None
            if self.kind() == "sym" and self.val() == "[":
                self.get()
                # parse until closing ]
                parts: list[str] = []
                while not (self.kind() == "sym" and self.val() == "]") and self.kind() != "end":
                    parts.append(self.parse_nucl())
                if self.kind() == "sym" and self.val() == "]":
                    self.get()
                index = _mrow(parts)
            body = self.parse_group()
            if index:
                return f"<mroot>{body}{index}</mroot>"
            return f"<msqrt>{body}</msqrt>"
        if name in ACCENTS:
            body = self.parse_group() if self.kind() == "lbrace" else self.parse_atom()
            return f"<mover accent=\"true\">{body}<mo>{_esc(ACCENTS[name])}</mo></mover>"
        if name in {"mathrm", "mathbf", "mathit", "mathsf", "boldsymbol", "textrm", "textbf", "text"}:
            text = self._raw_group_text()
            variant = {
                "mathrm": "normal", "textrm": "normal", "text": "normal",
                "mathbf": "bold", "textbf": "bold", "boldsymbol": "bold",
                "mathit": "italic", "mathsf": "sans-serif",
            }[name]
            return f'<mi mathvariant="{variant}">{_esc(text)}</mi>'
        if name == "begin":
            env = self._raw_group_text().strip()
            return self.parse_env(env)
        if name == "end":
            self._raw_group_text()
            self.warnings.append("stray \\end")
            return ""
        if name in SPACES:
            return f'<mspace width="{SPACES[name]}"/>'
        if name == "\\|":
            return '<mo stretchy="false">∥</mo>'
        if name in {"{", "}"}:
            return f'<mo stretchy="false">{_esc(name)}</mo>'
        if name == "%":
            return "<mo>%</mo>"
        if name in {"&", "#", "$", "_"}:
            return f"<mo>{_esc(name)}</mo>"
        if name in FUNCTIONS:
            return f'<mo lspace="0.16em" rspace="0.16em">{_esc(name)}</mo>'
        if name in SYMBOLS:
            ch = SYMBOLS[name]
            if name in BIGOPS:
                return f'<mo largeop="true" movablelimits="false">{ch}</mo>'
            if name in OPERATOR_SYMS or name in {"partial", "nabla"}:
                return f"<mo>{_esc(ch)}</mo>"
            return f"<mi>{_esc(ch)}</mi>"
        self.warnings.append(f"unknown \\{name}")
        return f"<mi>\\{_esc(name)}</mi>"

    def _raw_group_text(self) -> str:
        if self.kind() != "lbrace":
            k, v = self.get()
            return v
        self.get()
        parts: list[str] = []
        depth = 1
        while self.kind() != "end" and depth:
            k, v = self.get()
            if k == "lbrace":
                depth += 1
                parts.append("{")
            elif k == "rbrace":
                depth -= 1
                if depth:
                    parts.append("}")
            elif k == "cmd":
                if v in SYMBOLS:
                    parts.append(SYMBOLS[v] or v)
                elif v in SPACES:
                    parts.append(" ")
                else:
                    parts.append(v)
            else:
                parts.append(v)
        return "".join(parts)

    def parse_env(self, env: str) -> str:
        rows: list[list[str]] = []
        row: list[str] = []
        cell_parts: list[str] = []
        while self.kind() != "end":
            if self.kind() == "cmd" and self.val() == "end":
                # check env name
                save = self.i
                self.get()
                ended = self._raw_group_text().strip()
                if ended == env or not ended:
                    break
                # not this env — shouldn't happen in our subset
                self.i = save
                cell_parts.append(self.parse_nucl())
                continue
            if self.kind() == "amp":
                self.get()
                row.append(_mrow(cell_parts))
                cell_parts = []
                continue
            if self.kind() == "cr":
                self.get()
                row.append(_mrow(cell_parts))
                cell_parts = []
                rows.append(row)
                row = []
                continue
            cell_parts.append(self.parse_nucl())
        if cell_parts or row:
            row.append(_mrow(cell_parts))
            rows.append(row)
        # drop a trailing empty row from a final \\
        if rows and len(rows[-1]) == 1 and rows[-1][0] in ("<mrow></mrow>",):
            rows.pop()
        ncols = max((len(r) for r in rows), default=1)
        body = []
        for r in rows:
            padded = r + ["<mrow></mrow>"] * (ncols - len(r))
            body.append("<mtr>" + "".join(f"<mtd>{c}</mtd>" for c in padded) + "</mtr>")
        table = "<mtable>" + "".join(body) + "</mtable>"
        if env == "aligned":
            aligns = " ".join(["right", "left"] * ((ncols + 1) // 2))[: 100]
            # better: explicit columnalign
            columnalign = " ".join(("right" if i % 2 == 0 else "left") for i in range(ncols))
            table = f'<mtable columnalign="{columnalign}" columnspacing="0 0.8em">' + "".join(body) + "</mtable>"
            return table
        if env == "pmatrix":
            return f"<mrow><mo>(</mo>{table}<mo>)</mo></mrow>"
        if env in {"bmatrix", "Bmatrix"}:
            l, r = ("[", "]") if env == "bmatrix" else ("{", "}")
            return f"<mrow><mo>{l}</mo>{table}<mo>{r}</mo></mrow>"
        if env == "vmatrix":
            return f"<mrow><mo>|</mo>{table}<mo>|</mo></mrow>"
        if env == "cases":
            table = f'<mtable columnalign="left left" columnspacing="0.8em">{"".join(body)}</mtable>'
            return f"<mrow><mo>{{</mo>{table}</mrow>"
        self.warnings.append(f"unknown env {env}")
        return table


def latex_to_mathml(tex: str, display: bool = False) -> tuple[str, list[str]]:
    p = Parser(tokenize(tex), display=display)
    inner = p.parse_expr()
    if p.kind() not in {"end"}:
        # leftover alignment etc.
        rest = p.parse_expr()
        inner = _mrow([inner, rest])
    disp = "block" if display else "inline"
    math = (
        f'<math xmlns="{NS}" display="{disp}">'
        f"{inner}"
        "</math>"
    )
    return math, p.warnings


_FENCE_RE = re.compile(r"(```.*?```|`[^`]+`)", re.S)
_DISPLAY_RE = re.compile(r"\\\[(.+?)\\\]|\$\$(.+?)\$\$", re.S)
_INLINE_PAREN_RE = re.compile(r"\\\((.+?)\\\)", re.S)
_INLINE_DOLLAR_RE = re.compile(r"(?<!\\)\$(?!\$)(.+?)(?<!\\)\$(?!\$)", re.S)


def extract_and_convert(markdown: str) -> tuple[str, list[dict]]:
    """Replace TeX delimiters outside code with MathML placeholders.

    Returns (new_markdown, list of {placeholder, mathml, display, tex, warnings}).
    """
    records: list[dict] = []
    pieces: list[str] = []
    last = 0
    # First protect code by splitting
    slots: list[tuple[str, str]] = []  # (kind, text) kind in {code, text}
    pos = 0
    for m in _FENCE_RE.finditer(markdown):
        if m.start() > pos:
            slots.append(("text", markdown[pos:m.start()]))
        slots.append(("code", m.group(0)))
        pos = m.end()
    if pos < len(markdown):
        slots.append(("text", markdown[pos:]))

    def replace_in_text(text: str) -> str:
        def disp(m: re.Match) -> str:
            tex = (m.group(1) or m.group(2) or "").strip()
            math, warns = latex_to_mathml(tex, display=True)
            key = f"@@MATH{len(records)}@@"
            records.append({"placeholder": key, "mathml": math, "display": True, "tex": tex, "warnings": warns})
            return f"\n\n{key}\n\n"

        def inl_paren(m: re.Match) -> str:
            tex = m.group(1).strip()
            math, warns = latex_to_mathml(tex, display=False)
            key = f"@@MATH{len(records)}@@"
            records.append({"placeholder": key, "mathml": math, "display": False, "tex": tex, "warnings": warns})
            return key

        def inl_dollar(m: re.Match) -> str:
            tex = m.group(1).strip()
            math, warns = latex_to_mathml(tex, display=False)
            key = f"@@MATH{len(records)}@@"
            records.append({"placeholder": key, "mathml": math, "display": False, "tex": tex, "warnings": warns})
            return key

        text = _DISPLAY_RE.sub(disp, text)
        text = _INLINE_PAREN_RE.sub(inl_paren, text)
        text = _INLINE_DOLLAR_RE.sub(inl_dollar, text)
        return text

    out = []
    for kind, chunk in slots:
        out.append(chunk if kind == "code" else replace_in_text(chunk))
    return "".join(out), records


def restore_placeholders(html: str, records: list[dict]) -> str:
    # Drop wrapping <p> around a lone display math placeholder.
    for rec in records:
        key = rec["placeholder"]
        math = rec["mathml"]
        if rec["display"]:
            html = re.sub(
                rf"<p>\s*{re.escape(key)}\s*</p>",
                math,
                html,
            )
        html = html.replace(key, math)
    return html
