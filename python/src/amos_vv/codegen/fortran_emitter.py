"""Kind-disciplined SymPy CSE to Fortran 2018 `_R_P` expression emitter and static auditor."""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

import sympy as sp

from amos_vv.exceptions import CodegenParityError

if TYPE_CHECKING:
    from collections.abc import Sequence

log = logging.getLogger(__name__)

_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("double-precision d/D exponent literal", re.compile(r"\b\d+\.\d*[dD][+-]?\d+\b|\b\d+[dD][+-]?\d+\b")),
    (
        "legacy double-precision intrinsic",
        re.compile(r"\b(?:dsqrt|dexp|dlog|dabs|dcos|dsin|dtan|datan|datan2|dble|dmin1|dmax1)\s*\(", re.IGNORECASE),
    ),
    ("non-portable numeric kind real(4|8|16)", re.compile(r"\breal\s*\(\s*(?:4|8|16)\s*\)", re.IGNORECASE)),
    ("legacy double precision keyword", re.compile(r"\bdouble\s+precision\b", re.IGNORECASE)),
    (
        "integer-kinded real literal like 2_R_P",
        re.compile(r"(?<!\.)(?<![0-9eE])(?<![eE]\+)(?<![eE]-)\b\d+_R_P\b"),
    ),
)

_GENERIC_FUNCS: dict[str, str] = {
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "asin": "asin",
    "acos": "acos",
    "atan": "atan",
    "atan2": "atan2",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "exp": "exp",
    "log": "log",
    "sqrt": "sqrt",
    "Abs": "abs",
}


def emit_real_literal(value: sp.Expr | float | str, dps: int = 38) -> str:
    """Format a numeric constant as a kind-suffixed `_R_P` Fortran literal.

    Parameters
    ----------
    value : sp.Expr | float | str
        Numeric value to format.
    dps : int, optional
        Significant decimal digits for floating-point expansion (default 38 for `R16P`).

    Returns
    -------
    str
        Fortran kind-suffixed real literal (never using `d0`).
    """
    expr = sp.sympify(value)
    if expr.is_Integer:
        return f"{int(expr)}.0_R_P"
    if isinstance(expr, sp.Rational):
        p = int(expr.p)
        q = int(expr.q)
        # Terminating decimals with small denominators (2, 4, 5, 8, 10, 16, 20, 25) emit directly.
        rem = q
        while rem % 2 == 0:
            rem //= 2
        while rem % 5 == 0:
            rem //= 5
        if rem == 1 and q <= 100:
            dec = sp.N(expr, dps)
            text = format(float(dec), ".10f").rstrip("0")
            if text.endswith("."):
                text += "0"
            return f"{text}_R_P"
        if p < 0:
            return f"(-{-p}.0_R_P / {q}.0_R_P)"
        return f"({p}.0_R_P / {q}.0_R_P)"

    num_str = str(sp.N(expr, dps)).replace("D", "e").replace("d", "e")
    if "." not in num_str and "e" not in num_str:
        num_str += ".0"
    elif "." not in num_str and "e" in num_str:
        mant, exp_part = num_str.split("e", 1)
        num_str = f"{mant}.0e{exp_part}"
    return f"{num_str}_R_P"


def _needs_parens(child: sp.Expr, parent: sp.Expr) -> bool:
    """Determine whether `child` needs parentheses inside `parent`."""
    if isinstance(parent, sp.Mul):
        return isinstance(child, sp.Add)
    if isinstance(parent, sp.Pow):
        return not (child.is_Symbol or (child.is_Integer and int(child) >= 0))
    return False


def expr_to_fortran(expr: sp.Expr) -> str:
    """Convert a SymPy symbolic expression to strict `_R_P` free-form Fortran.

    Parameters
    ----------
    expr : sp.Expr
        Symbolic expression containing symbols, rationals, integers, `pi`, and elementary functions.

    Returns
    -------
    str
        Single-line Fortran expression string with `_R_P` literals and generic intrinsics.

    Raises
    ------
    CodegenParityError
        If an unsupported SymPy node or function is encountered.
    """
    if expr is sp.pi:
        return "AMOS_PI"
    if expr.is_Symbol:
        return str(expr)
    if expr.is_Number:
        return emit_real_literal(expr)

    if isinstance(expr, sp.Add):
        terms = list(expr.args)
        parts: list[str] = []
        for idx, term in enumerate(terms):
            coeff, rest = term.as_coeff_Mul()
            if coeff.is_Number and coeff < 0 and idx > 0:
                pos_term = (-coeff) * rest
                rendered = expr_to_fortran(pos_term)
                if isinstance(pos_term, sp.Add):
                    rendered = f"({rendered})"
                parts.append(f"- {rendered}")
            else:
                rendered = expr_to_fortran(term)
                if idx == 0:
                    parts.append(rendered)
                else:
                    parts.append(f"+ {rendered}")
        return " ".join(parts)

    if isinstance(expr, sp.Mul):
        coeff, args = expr.as_coeff_mul()
        if coeff == -1 and args:
            inner = sp.Mul(*args)
            rendered = expr_to_fortran(inner)
            if isinstance(inner, sp.Add):
                return f"-({rendered})"
            return f"-{rendered}"

        num_factors: list[str] = []
        den_factors: list[str] = []
        if coeff != 1:
            if isinstance(coeff, sp.Rational) and coeff.q != 1:
                rem = int(coeff.q)
                while rem % 2 == 0:
                    rem //= 2
                while rem % 5 == 0:
                    rem //= 5
                if rem == 1 and int(coeff.q) <= 100:
                    num_factors.append(emit_real_literal(coeff))
                else:
                    if int(coeff.p) != 1:
                        num_factors.append(f"{int(coeff.p)}.0_R_P")
                    den_factors.append(f"{int(coeff.q)}.0_R_P")
            else:
                num_factors.append(emit_real_literal(coeff))

        for arg in args:
            if isinstance(arg, sp.Pow) and arg.exp.is_Number and arg.exp < 0:
                pos_pow = sp.Pow(arg.base, -arg.exp)
                rendered = expr_to_fortran(pos_pow)
                if isinstance(pos_pow, (sp.Add, sp.Mul)):
                    rendered = f"({rendered})"
                den_factors.append(rendered)
            else:
                rendered = expr_to_fortran(arg)
                if _needs_parens(arg, expr):
                    rendered = f"({rendered})"
                num_factors.append(rendered)

        num_str = " * ".join(num_factors) if num_factors else "1.0_R_P"
        if not den_factors:
            return num_str
        if len(den_factors) == 1:
            return f"({num_str}) / {den_factors[0]}" if len(num_factors) > 1 else f"{num_str} / {den_factors[0]}"
        den_join = " * ".join(den_factors)
        return f"({num_str}) / ({den_join})"

    if isinstance(expr, sp.Pow):
        base, exp = expr.base, expr.exp
        b_str = expr_to_fortran(base)
        if _needs_parens(base, expr):
            b_str = f"({b_str})"
        if exp.is_Integer:
            n_exp = int(exp)
            if n_exp == -1:
                return f"(1.0_R_P / {b_str})"
            if n_exp < -1:
                return f"(1.0_R_P / {expr_to_fortran(sp.Pow(base, -n_exp))})"
            if n_exp == 2:
                return f"({b_str} * {b_str})"
            if n_exp == 3:
                return f"({b_str} * {b_str} * {b_str})"
            if n_exp == 4:
                return f"(({b_str} * {b_str}) * ({b_str} * {b_str}))"
            if n_exp == 5:
                return f"(({b_str} * {b_str}) * ({b_str} * {b_str}) * {b_str})"
            if n_exp == 6:
                return f"(({b_str} * {b_str} * {b_str}) * ({b_str} * {b_str} * {b_str}))"
            if n_exp == 7:
                return f"(({b_str} * {b_str} * {b_str}) * ({b_str} * {b_str} * {b_str}) * {b_str})"
            if n_exp == 8:
                sq2 = f"({b_str} * {b_str})"
                return f"(({sq2} * {sq2}) * ({sq2} * {sq2}))"
            return f"({b_str}**{n_exp}_I4P)"
        if exp == sp.Rational(1, 2):
            return f"sqrt({expr_to_fortran(base)})"
        if exp == sp.Rational(-1, 2):
            return f"(1.0_R_P / sqrt({expr_to_fortran(base)}))"
        if exp == sp.Rational(3, 2):
            inner = expr_to_fortran(base)
            return f"(({inner}) * sqrt({inner}))"
        e_str = expr_to_fortran(exp)
        if not (exp.is_Symbol or (exp.is_Number and exp >= 0)):
            e_str = f"({e_str})"
        return f"({b_str}**{e_str})"

    func_name = expr.func.__name__
    if func_name in _GENERIC_FUNCS:
        mapped = _GENERIC_FUNCS[func_name]
        rendered_args = ", ".join(expr_to_fortran(a) for a in expr.args)
        return f"{mapped}({rendered_args})"

    raise CodegenParityError(f"Unsupported SymPy node in Fortran emitter: {type(expr).__name__} ({expr!r})")


def wrap_fortran_assignment(lhs: str, rhs: str, indent: int = 3, max_col: int = 118) -> list[str]:
    """Wrap a free-form Fortran assignment `lhs = rhs` cleanly across continuation lines.

    Parameters
    ----------
    lhs : str
        Target variable or array element.
    rhs : str
        Right-hand-side Fortran expression.
    indent : int, optional
        Leading spaces on the first line (default 3).
    max_col : int, optional
        Maximum column width including trailing ` &` (default 118, well below 132).

    Returns
    -------
    list[str]
        Wrapped lines without trailing newline characters.
    """
    prefix = " " * indent + f"{lhs} = "
    cont_prefix = " " * (indent + 3)
    full = prefix + rhs
    if len(full) <= max_col:
        return [full]

    # Tokenize by binary operators surrounded by spaces (` + `, ` - `, ` * `, ` / `) so identifiers
    # and `_R_P` literals are never split mid-token.
    tokens = re.split(r"( [+\-*/] )", rhs)
    lines: list[str] = []
    cur = prefix
    for tok in tokens:
        if not tok:
            continue
        if len(cur) + len(tok) + 2 <= max_col or cur.strip().endswith("="):
            cur += tok
        else:
            lines.append(cur.rstrip() + " &")
            cur = cont_prefix + tok.lstrip()
    lines.append(cur.rstrip())
    return lines


def cse_fortran_block(
    outputs: Sequence[tuple[str, sp.Expr]],
    temp_prefix: str = "t",
    indent: int = 3,
    max_col: int = 118,
) -> tuple[list[str], list[str]]:
    """Run deterministic SymPy CSE on `outputs` and return temporaries plus assignment lines.

    Parameters
    ----------
    outputs : Sequence[tuple[str, sp.Expr]]
        Ordered `(fortran_lhs, sympy_expr)` pairs.
    temp_prefix : str, optional
        Prefix for CSE temporary variables (`t0`, `t1`, ...).
    indent : int, optional
        Indentation spaces for executable statements (default 3).
    max_col : int, optional
        Maximum line length (default 118).

    Returns
    -------
    tuple[list[str], list[str]]
        `(temp_names, executable_lines)` where `temp_names` lists every temporary scalar to declare `real(R_P)`.
    """
    exprs = [sp.simplify(item[1]) if item[1].is_Number else item[1] for item in outputs]
    syms = sp.numbered_symbols(prefix=temp_prefix)
    replacements, reduced = sp.cse(exprs, symbols=syms, optimizations="basic", order="canonical")

    temp_names: list[str] = []
    exec_lines: list[str] = []
    for sym, sub_expr in replacements:
        name = str(sym)
        temp_names.append(name)
        rhs = expr_to_fortran(sub_expr)
        exec_lines.extend(wrap_fortran_assignment(lhs=name, rhs=rhs, indent=indent, max_col=max_col))

    for (lhs, _), red_expr in zip(outputs, reduced, strict=True):
        rhs = expr_to_fortran(red_expr)
        exec_lines.extend(wrap_fortran_assignment(lhs=lhs, rhs=rhs, indent=indent, max_col=max_col))

    return temp_names, exec_lines


def format_declaration_list(
    var_names: Sequence[str],
    decl_prefix: str = "   real(R_P) :: ",
    max_col: int = 118,
) -> list[str]:
    """Pack scalar temporary declarations into compact lines under `max_col` columns.

    Parameters
    ----------
    var_names : Sequence[str]
        Variable names to declare.
    decl_prefix : str, optional
        Declaration prefix (default `"   real(R_P) :: "`).
    max_col : int, optional
        Maximum line width (default 118).

    Returns
    -------
    list[str]
        Fortran declaration lines.
    """
    if not var_names:
        return []
    lines: list[str] = []
    cur = decl_prefix + var_names[0]
    for name in var_names[1:]:
        cand = f"{cur}, {name}"
        if len(cand) <= max_col:
            cur = cand
        else:
            lines.append(cur)
            cur = decl_prefix + name
    lines.append(cur)
    return lines


def audit_fortran_source(source: str, path_label: str = "<generated>") -> None:
    """Audit Fortran source text against AMOS kind-discipline and free-form width rules.

    Parameters
    ----------
    source : str
        Complete `.F90` source text.
    path_label : str, optional
        Label included in error messages.

    Raises
    ------
    CodegenParityError
        If any line exceeds 132 characters or contains a forbidden kind/intrinsic pattern.
    """
    for lineno, raw_line in enumerate(source.splitlines(), start=1):
        if len(raw_line) > 132:
            raise CodegenParityError(f"{path_label}:{lineno}: line length {len(raw_line)} exceeds 132 columns")
        code_part = raw_line.split("!", 1)[0]
        if not code_part.strip() or code_part.lstrip().startswith("#"):
            continue
        for rule_name, pattern in _FORBIDDEN_PATTERNS:
            match = pattern.search(code_part)
            if match is not None:
                raise CodegenParityError(f"{path_label}:{lineno}: forbidden {rule_name} ({match.group(0)!r})")
