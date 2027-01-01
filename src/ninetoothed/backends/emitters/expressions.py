"""Pure expression helpers shared by backend emitters."""

import ast
import re
from collections.abc import Mapping

from ninetoothed.dtype import normalize_dtype as _normalize_dtype
from ninetoothed.naming import is_meta


def default_strides(shape: tuple[str, ...]) -> tuple[str, ...]:
    strides: list[str] = []
    acc = "1"

    for dim in reversed(shape):
        strides.append(acc)
        acc = dim if is_one_expr(acc) else f"({dim}) * ({acc})"
    return tuple(reversed(strides))


def is_zero_expr(expr: str) -> bool:
    return expr.strip("() ") == "0"


def is_one_expr(expr: str) -> bool:
    return expr.strip("() ") == "1"


def replace_index_symbol(expr: str, value: str) -> str:
    return re.sub(r"\bindex\b", f"({value})", expr)


def replace_symbols(expr: str, replacements: Mapping[str, str]) -> str:
    for name in sorted(replacements, key=len, reverse=True):
        expr = re.sub(rf"\b{re.escape(name)}\b", f"({replacements[name]})", expr)
    return expr


def shape_dim(axes: tuple[str, ...], dim) -> str:
    dim = int(dim or 0)

    if dim < 0:
        dim += len(axes)
    return axes[dim]


def stride_dim(axes: tuple[str, ...], dim) -> str:
    dim = int(dim or 0)

    if dim < 0:
        dim += len(axes)

    if dim >= len(axes):
        return "1"
    return product(axes[dim + 1 :])


def linearized_index(indices: tuple[str, ...], axes: tuple[str, ...]) -> str:
    if len(indices) == 1 and len(axes) <= 1:
        return indices[0]

    terms: list[str] = []

    for position, index in enumerate(indices):
        stride = product(axes[position + 1 :])
        terms.append(f"({index}) * ({stride})" if stride != "1" else f"({index})")
    return " + ".join(terms) if terms else "index"


def product(terms: tuple[str, ...]) -> str:
    items = tuple(str(term) for term in terms if str(term) not in {"", "1"})

    return " * ".join(factor(item) for item in items) if items else "1"


def factor(term: str) -> str:
    return term if valid_symbol(term) or term.isdecimal() else f"({term})"


def rewrite_index_math(expr: str, *, c_style: bool) -> str:
    previous = None
    current = expr

    while current != previous:
        previous = current
        current = _rewrite_named_call(
            current,
            "Mod",
            lambda args: f"(({args[0]}) % ({args[1]}))" if len(args) == 2 else None,
        )
        current = _rewrite_named_call(
            current,
            "floor",
            lambda args: (
                _rewrite_floor_arg(args[0], c_style=c_style) if len(args) == 1 else None
            ),
        )
    return current


def _rewrite_floor_arg(arg: str, *, c_style: bool) -> str:
    split = split_top_level_binary(arg, "/")

    if split is None:
        return f"floor({arg})"

    lhs, rhs = split
    operator = "/" if c_style else "//"

    return f"(({lhs}) {operator} ({rhs}))"


def _rewrite_named_call(expr: str, name: str, render) -> str:
    result: list[str] = []
    cursor = 0
    prefix = f"{name}("

    while True:
        start = expr.find(prefix, cursor)

        if start < 0:
            result.append(expr[cursor:])
            break

        result.append(expr[cursor:start])
        args_start = start + len(prefix)
        args_end = _matching_paren(expr, args_start - 1)

        if args_end is None:
            result.append(expr[start:])
            break

        args = _split_call_args(expr[args_start:args_end])
        rendered = render(args)
        result.append(expr[start : args_end + 1] if rendered is None else rendered)
        cursor = args_end + 1
    return "".join(result)


def _matching_paren(expr: str, open_index: int) -> int | None:
    depth = 0

    for index in range(open_index, len(expr)):
        if expr[index] == "(":
            depth += 1
        elif expr[index] == ")":
            depth -= 1

            if depth == 0:
                return index
    return None


def _split_call_args(args: str) -> list[str]:
    parts: list[str] = []
    start = 0
    depth = 0

    for index, char in enumerate(args):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(args[start:index].strip())
            start = index + 1

    tail = args[start:].strip()

    if tail:
        parts.append(tail)
    return parts


def split_top_level_binary(expr: str, operator: str) -> tuple[str, str] | None:
    depth = 0

    for index, char in enumerate(expr):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == operator and depth == 0:
            return expr[:index].strip(), expr[index + 1 :].strip()
    return None


def integer_expr(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+", value))


def valid_symbol(value: str) -> bool:
    return value.isidentifier()


def symbols_in_text(value: str) -> tuple[str, ...]:
    excluded = {
        "True",
        "False",
        "None",
        "index",
        "outer_index",
        "floor",
        "ceil",
        "ceiling",
        "Mod",
    }

    return tuple(
        symbol
        for symbol in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", value)
        if symbol not in excluded
        and not re.fullmatch(r"value_\d+", symbol)
        and not re.fullmatch(r"extract_\d+_\d+", symbol)
    )


def normalize_dtype(dtype: str | None) -> str:
    return _normalize_dtype(dtype) or "float32"


__all__ = [
    "default_strides",
    "integer_expr",
    "is_one_expr",
    "is_zero_expr",
    "linearized_index",
    "normalize_dtype",
    "product",
    "replace_index_symbol",
    "replace_symbols",
    "rewrite_index_math",
    "shape_dim",
    "simplify_python_index_expr",
    "simplify_python_mask_expr",
    "split_top_level_binary",
    "stride_dim",
    "symbols_in_text",
    "valid_symbol",
]


def _is_int_const(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) is int


def _is_pure_index_ast(node: ast.AST) -> bool:
    if _is_int_const(node):
        return True
    if isinstance(node, ast.Name):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_pure_index_ast(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)
    ):
        return _is_pure_index_ast(node.left) and _is_pure_index_ast(node.right)
    if isinstance(node, ast.Call) and not node.keywords:
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == "tl"
        ):
            if func.attr in {"program_id", "num_programs"} and len(node.args) == 1:
                return _is_int_const(node.args[0])
            if func.attr == "arange" and len(node.args) == 2:
                return _is_pure_index_ast(node.args[0]) and _is_pure_index_ast(
                    node.args[1]
                )
    return False


def _is_pos_index_ast(node: ast.AST) -> bool:
    if not _is_pure_index_ast(node):
        return False
    if _is_int_const(node):
        return node.value >= 1
    if isinstance(node, ast.Name):
        return node.id == "BLOCK" or is_meta(node.id)
    if isinstance(node, ast.Call):
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == "tl"
            and func.attr == "num_programs"
        ):
            return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _is_pos_index_ast(node.operand)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Mult):
            return _is_pos_index_ast(node.left) and _is_pos_index_ast(node.right)
        if isinstance(node.op, ast.Add):
            return (
                _is_pos_index_ast(node.left) and _is_nonneg_index_ast(node.right)
            ) or (_is_nonneg_index_ast(node.left) and _is_pos_index_ast(node.right))
    return False


def _is_nonneg_index_ast(node: ast.AST) -> bool:
    if not _is_pure_index_ast(node):
        return False
    if _is_int_const(node):
        return node.value >= 0
    if _is_pos_index_ast(node):
        return True
    if isinstance(node, ast.Name):
        return node.id in {"offsets", "index", "ninetoothed_program_id"}
    if isinstance(node, ast.Call):
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == "tl"
        ):
            if func.attr in {"program_id", "num_programs"}:
                return True
            if (
                func.attr == "arange"
                and len(node.args) == 2
                and _is_int_const(node.args[0])
                and node.args[0].value >= 0
                and _is_nonneg_index_ast(node.args[1])
            ):
                return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _is_nonneg_index_ast(node.operand)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, (ast.Add, ast.Mult)):
            return _is_nonneg_index_ast(node.left) and _is_nonneg_index_ast(node.right)
        if isinstance(node.op, (ast.FloorDiv, ast.Mod)):
            return _is_nonneg_index_ast(node.left) and _is_pos_index_ast(node.right)
    return False


def _match_div_times_divisor(node: ast.AST) -> tuple[ast.AST, ast.AST] | None:
    if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult)):
        return None
    for q_side, d_side in ((node.left, node.right), (node.right, node.left)):
        if isinstance(q_side, ast.BinOp) and isinstance(q_side.op, ast.FloorDiv):
            if ast.dump(q_side.right) == ast.dump(d_side):
                return q_side.left, d_side
    return None


def _simplify_index_ast(node: ast.AST) -> tuple[ast.AST, bool]:
    changed = False
    if isinstance(node, ast.UnaryOp):
        opnd, c = _simplify_index_ast(node.operand)
        changed |= c
        if isinstance(node.op, ast.UAdd) and _is_pure_index_ast(opnd):
            return opnd, True
        if isinstance(node.op, ast.USub) and _is_int_const(opnd):
            return ast.Constant(-opnd.value), True
        return (ast.UnaryOp(op=node.op, operand=opnd) if c else node), changed

    if isinstance(node, ast.BinOp):
        left, cl = _simplify_index_ast(node.left)
        right, cr = _simplify_index_ast(node.right)
        changed |= cl or cr
        op = node.op

        if _is_int_const(left) and _is_int_const(right):
            lv, rv = left.value, right.value
            if isinstance(op, ast.Add):
                return ast.Constant(lv + rv), True
            if isinstance(op, ast.Sub):
                return ast.Constant(lv - rv), True
            if isinstance(op, ast.Mult):
                return ast.Constant(lv * rv), True
            if isinstance(op, ast.FloorDiv) and lv >= 0 and rv > 0:
                return ast.Constant(lv // rv), True
            if isinstance(op, ast.Mod) and lv >= 0 and rv > 0:
                return ast.Constant(lv % rv), True

        if isinstance(op, ast.Add):
            # Preserve `ptr + 0 * offsets` vector-broadcast idioms; only fold literal `+ 0`.
            if _is_int_const(right) and right.value == 0 and _is_pure_index_ast(left):
                return left, True
            if _is_int_const(left) and left.value == 0 and _is_pure_index_ast(right):
                return right, True
            # (x // d) * d + (x % d) -> x  (for x >= 0, d >= 1)
            for prod_side, mod_side in ((left, right), (right, left)):
                if isinstance(mod_side, ast.BinOp) and isinstance(
                    mod_side.op, ast.Mod
                ):
                    dm = _match_div_times_divisor(prod_side)
                    if (
                        dm is not None
                        and _is_nonneg_index_ast(dm[0])
                        and _is_pos_index_ast(dm[1])
                        and ast.dump(dm[0]) == ast.dump(mod_side.left)
                        and ast.dump(dm[1]) == ast.dump(mod_side.right)
                    ):
                        return dm[0], True

        elif isinstance(op, ast.Sub):
            if _is_int_const(right) and right.value == 0 and _is_pure_index_ast(left):
                return left, True

        elif isinstance(op, ast.Mult):
            if _is_int_const(right) and right.value == 1 and _is_pure_index_ast(left):
                return left, True
            if _is_int_const(left) and left.value == 1 and _is_pure_index_ast(right):
                return right, True

        elif isinstance(op, ast.FloorDiv):
            if _is_int_const(right) and right.value == 1 and _is_pure_index_ast(left):
                return left, True
            # (x % k) // m -> 0  when x >= 0 and 0 < k <= m
            if (
                isinstance(left, ast.BinOp)
                and isinstance(left.op, ast.Mod)
                and _is_nonneg_index_ast(left.left)
                and _is_int_const(left.right)
                and _is_int_const(right)
                and 0 < left.right.value <= right.value
            ):
                return ast.Constant(0), True

        elif isinstance(op, ast.Mod):
            if _is_int_const(right) and right.value == 1 and _is_nonneg_index_ast(left):
                return ast.Constant(0), True
            # (x % k) % m -> x % k  when x >= 0 and 0 < k <= m
            if (
                isinstance(left, ast.BinOp)
                and isinstance(left.op, ast.Mod)
                and _is_nonneg_index_ast(left.left)
                and _is_int_const(left.right)
                and _is_int_const(right)
                and 0 < left.right.value <= right.value
            ):
                return left, True

        return (ast.BinOp(left=left, op=op, right=right) if (cl or cr) else node), changed

    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        left, cl = _simplify_index_ast(node.left)
        right, cr = _simplify_index_ast(node.comparators[0])
        if cl or cr:
            return ast.Compare(left=left, ops=node.ops, comparators=[right]), True
        return node, False

    return node, False


def simplify_python_index_expr(expr: str) -> str:
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return expr
    new_body, changed = _simplify_index_ast(tree.body)
    if not changed:
        return expr
    return ast.unparse(new_body)


def _flatten_bitand_ast(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd):
        return _flatten_bitand_ast(node.left) + _flatten_bitand_ast(node.right)
    return [node]


def _is_mask_clause_tautology(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and node.value is True:
        return True
    if not (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and len(node.comparators) == 1
    ):
        return False
    op = node.ops[0]
    lhs = node.left
    rhs = node.comparators[0]

    if _is_int_const(lhs) and _is_int_const(rhs):
        lv, rv = lhs.value, rhs.value
        if isinstance(op, ast.Eq):
            return lv == rv
        if isinstance(op, ast.NotEq):
            return lv != rv
        if isinstance(op, ast.Lt):
            return lv < rv
        if isinstance(op, ast.LtE):
            return lv <= rv
        if isinstance(op, ast.Gt):
            return lv > rv
        if isinstance(op, ast.GtE):
            return lv >= rv

    # nonneg >= 0  or  0 <= nonneg
    if (
        isinstance(op, ast.GtE)
        and _is_int_const(rhs)
        and rhs.value <= 0
        and _is_nonneg_index_ast(lhs)
    ):
        return True
    if (
        isinstance(op, ast.LtE)
        and _is_int_const(lhs)
        and lhs.value <= 0
        and _is_nonneg_index_ast(rhs)
    ):
        return True

    # tl.arange(0, N) < N
    if isinstance(op, ast.Lt) and isinstance(lhs, ast.Call) and not lhs.keywords:
        func = lhs.func
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == "tl"
            and func.attr == "arange"
            and len(lhs.args) == 2
            and _is_int_const(lhs.args[0])
            and lhs.args[0].value == 0
            and ast.dump(lhs.args[1]) == ast.dump(rhs)
        ):
            return True

    # (x % d) < m  where x >= 0, d >= 1:
    #   - identical symbolic divisor d == m (e.g. (pid % BLOCK_SIZE_0) < BLOCK_SIZE_0)
    #   - constant 0 < k <= m
    if (
        isinstance(op, ast.Lt)
        and isinstance(lhs, ast.BinOp)
        and isinstance(lhs.op, ast.Mod)
        and _is_nonneg_index_ast(lhs.left)
        and _is_pos_index_ast(lhs.right)
    ):
        if ast.dump(lhs.right) == ast.dump(rhs):
            return True
        if (
            _is_int_const(lhs.right)
            and _is_int_const(rhs)
            and 0 < lhs.right.value <= rhs.value
        ):
            return True

    return False


def _extract_cdiv_numerator(rhs: ast.AST, divisor_dump: str) -> list[str]:
    """Return candidate AST dumps of `M` when `rhs` has the form `(M + B - 1) // B`."""
    if not (isinstance(rhs, ast.BinOp) and isinstance(rhs.op, ast.FloorDiv)):
        return []
    if ast.dump(rhs.right) != divisor_dump:
        return []
    num = rhs.left
    b_node = rhs.right
    candidates: list[str] = []
    # Case 1: ((M + B) - 1) // B
    if (
        isinstance(num, ast.BinOp)
        and isinstance(num.op, ast.Sub)
        and _is_int_const(num.right)
        and num.right.value == 1
        and isinstance(num.left, ast.BinOp)
        and isinstance(num.left.op, ast.Add)
    ):
        if ast.dump(num.left.right) == divisor_dump:
            candidates.append(ast.dump(num.left.left))
        if ast.dump(num.left.left) == divisor_dump:
            candidates.append(ast.dump(num.left.right))
    # Case 2: (M + (B_const - 1)) // B_const
    if (
        _is_int_const(b_node)
        and isinstance(num, ast.BinOp)
        and isinstance(num.op, ast.Add)
    ):
        bm1 = b_node.value - 1
        if _is_int_const(num.right) and num.right.value == bm1:
            candidates.append(ast.dump(num.left))
        if _is_int_const(num.left) and num.left.value == bm1:
            candidates.append(ast.dump(num.right))
    return candidates


def simplify_python_mask_expr(mask_expr: str) -> str | None:
    try:
        tree = ast.parse(mask_expr, mode="eval")
    except SyntaxError:
        return None

    raw_clauses = _flatten_bitand_ast(tree.body)
    kept: list[tuple[str, ast.AST]] = []
    seen_dumps: set[str] = set()

    for cl in raw_clauses:
        simp, _ = _simplify_index_ast(cl)
        if _is_mask_clause_tautology(simp):
            continue
        dmp = ast.dump(simp)
        if dmp not in seen_dumps:
            seen_dumps.add(dmp)
            kept.append((dmp, simp))

    if not kept:
        return "True"

    # Record strict upper bounds `(X < M)` where X is proved non-negative
    upper_bounds_const: dict[str, int] = {}
    upper_bounds_symbolic: set[tuple[str, str]] = set()
    for _dmp, cl in kept:
        if (
            isinstance(cl, ast.Compare)
            and len(cl.ops) == 1
            and isinstance(cl.ops[0], ast.Lt)
            and len(cl.comparators) == 1
            and _is_nonneg_index_ast(cl.left)
        ):
            x_dmp = ast.dump(cl.left)
            rhs = cl.comparators[0]
            upper_bounds_symbolic.add((x_dmp, ast.dump(rhs)))
            if _is_int_const(rhs) and rhs.value >= 1:
                prev = upper_bounds_const.get(x_dmp)
                if prev is None or rhs.value < prev:
                    upper_bounds_const[x_dmp] = rhs.value

    if upper_bounds_const or upper_bounds_symbolic:
        pruned: list[ast.AST] = []
        for _dmp, cl in kept:
            if (
                isinstance(cl, ast.Compare)
                and len(cl.ops) == 1
                and isinstance(cl.ops[0], ast.Lt)
                and len(cl.comparators) == 1
                and isinstance(cl.left, ast.BinOp)
                and isinstance(cl.left.op, ast.FloorDiv)
                and _is_nonneg_index_ast(cl.left.left)
                and _is_pos_index_ast(cl.left.right)
            ):
                x_dmp = ast.dump(cl.left.left)
                b_node = cl.left.right
                b_dmp = ast.dump(b_node)
                rhs = cl.comparators[0]
                # (X < K) & ((X // D) < C) with K <= D and C >= 1 -> implied True
                if (
                    _is_int_const(b_node)
                    and _is_int_const(rhs)
                    and rhs.value >= 1
                    and x_dmp in upper_bounds_const
                    and upper_bounds_const[x_dmp] <= b_node.value
                ):
                    continue
                # (X < M) & ((X // B) < ((M + B - 1) // B)) -> implied True
                if any(
                    (x_dmp, m_dmp) in upper_bounds_symbolic
                    for m_dmp in _extract_cdiv_numerator(rhs, b_dmp)
                ):
                    continue
            pruned.append(cl)
    else:
        pruned = [cl for _dmp, cl in kept]

    if not pruned:
        return "True"
    if len(pruned) == 1:
        return ast.unparse(pruned[0])
    return " & ".join(f"({ast.unparse(cl)})" for cl in pruned)


def c_integer_expr(expr: str) -> str:
    previous = None
    current = rewrite_index_math(expr, c_style=True).replace("//", "/")
    current = re.sub(r"\bTrue\b", "true", current)
    current = re.sub(r"\bFalse\b", "false", current)
    pattern = re.compile(r"floor\(\(([^()]+)\)/([A-Za-z_][A-Za-z0-9_]*)\)")

    while current != previous:
        previous = current
        current = pattern.sub(r"((\1)/(\2))", current)
    return current
