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


_POS_SIZE_SYMBOL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*_size_\d+$")
_NONNEG_SYMBOL_RE = re.compile(
    r"^(?:offsets|index|ninetoothed_program_id|nt_group_row|nt_outer_index|"
    r"nt_matrix_row|nt_matrix_col|transfer_program|transfer_tile_row|"
    r"transfer_tile_column|vacc_[A-Za-z0-9_]*_i|[A-Za-z_][A-Za-z0-9_]*_size_\d+)$"
)


def _is_int_const(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) is int


def _is_arange_call(node: ast.AST) -> bool:
    if not (isinstance(node, ast.Call) and not node.keywords and len(node.args) == 2):
        return False
    func = node.func
    return (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == "tl"
        and func.attr == "arange"
    )


def _extract_broadcast_slices(slice_node: ast.AST) -> tuple[bool, ...] | None:
    elts = slice_node.elts if isinstance(slice_node, ast.Tuple) else [slice_node]
    flags: list[bool] = []
    for elem in elts:
        if (
            isinstance(elem, ast.Slice)
            and elem.lower is None
            and elem.upper is None
            and elem.step is None
        ):
            flags.append(True)
        elif isinstance(elem, ast.Constant) and elem.value is None:
            flags.append(False)
        else:
            return None
    if sum(flags) != 1:
        return None
    return tuple(flags)


def _merge_shape_axes(
    lhs: tuple[str, ...], rhs: tuple[str, ...]
) -> tuple[str, ...] | None:
    if not lhs:
        return rhs
    if not rhs:
        return lhs
    if len(lhs) != len(rhs):
        return None
    merged: list[str] = []
    for x, y in zip(lhs, rhs):
        if x == y:
            merged.append(x)
        elif x == "1":
            merged.append(y)
        elif y == "1":
            merged.append(x)
        else:
            return None
    return tuple(merged)


def _triton_shape_axes(node: ast.AST) -> tuple[str, ...] | None:
    if _is_int_const(node) or (
        isinstance(node, ast.Constant) and isinstance(node.value, (bool, float))
    ):
        return ()
    if isinstance(node, ast.Name):
        return ()
    if isinstance(node, ast.UnaryOp):
        return _triton_shape_axes(node.operand)
    if _is_arange_call(node):
        if _is_int_const(node.args[0]) and node.args[0].value == 0:
            return (ast.unparse(node.args[1]),)
        return (f"arange({ast.unparse(node.args[0])},{ast.unparse(node.args[1])})",)
    if isinstance(node, ast.Subscript) and _is_arange_call(node.value):
        flags = _extract_broadcast_slices(node.slice)
        base = _triton_shape_axes(node.value)
        if flags is None or base is None or len(base) != 1:
            return None
        return tuple(base[0] if f else "1" for f in flags)
    if isinstance(node, ast.Call) and not node.keywords:
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == "tl"
            and func.attr in {"program_id", "num_programs"}
            and len(node.args) == 1
        ):
            return ()
        return None
    if isinstance(node, ast.BinOp):
        la = _triton_shape_axes(node.left)
        ra = _triton_shape_axes(node.right)
        if la is None or ra is None:
            return None
        return _merge_shape_axes(la, ra)
    if (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and len(node.comparators) == 1
    ):
        la = _triton_shape_axes(node.left)
        ra = _triton_shape_axes(node.comparators[0])
        if la is None or ra is None:
            return None
        return _merge_shape_axes(la, ra)
    return None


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
    if _is_arange_call(node):
        return _is_pure_index_ast(node.args[0]) and _is_pure_index_ast(node.args[1])
    if isinstance(node, ast.Subscript) and _is_arange_call(node.value):
        return _extract_broadcast_slices(node.slice) is not None and _is_pure_index_ast(
            node.value
        )
    if isinstance(node, ast.Call) and not node.keywords:
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == "tl"
            and func.attr in {"program_id", "num_programs"}
            and len(node.args) == 1
        ):
            return _is_int_const(node.args[0])
    return False


def _flatten_mult_nodes(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _flatten_mult_nodes(node.left) + _flatten_mult_nodes(node.right)
    if _is_int_const(node) and node.value == 1:
        return []
    return [node]


def _flatten_mult_dumps(node: ast.AST) -> list[str]:
    return [ast.dump(n) for n in _flatten_mult_nodes(node)]


def _mult_factors_equal_product(
    prod_node: ast.AST, factor_a: ast.AST, factor_b: ast.AST
) -> bool:
    return sorted(_flatten_mult_dumps(prod_node)) == sorted(
        _flatten_mult_dumps(factor_a) + _flatten_mult_dumps(factor_b)
    )


def _min_index_value(
    node: ast.AST,
    extra_pos_dumps: frozenset[str] = frozenset(),
    nonneg_symbols: frozenset[str] = frozenset(),
) -> int | None:
    if not _is_pure_index_ast(node):
        return None
    if extra_pos_dumps and ast.dump(node) in extra_pos_dumps:
        return 1
    if _is_int_const(node):
        return node.value
    if isinstance(node, ast.Name):
        if (
            node.id == "BLOCK"
            or is_meta(node.id)
            or _POS_SIZE_SYMBOL_RE.match(node.id) is not None
        ):
            return 1
        if (
            (nonneg_symbols and node.id in nonneg_symbols)
            or _NONNEG_SYMBOL_RE.match(node.id) is not None
        ):
            return 0
        return None
    if _is_arange_call(node):
        lo = _min_index_value(node.args[0], extra_pos_dumps, nonneg_symbols)
        hi = _min_index_value(node.args[1], extra_pos_dumps, nonneg_symbols)
        return lo if (lo is not None and lo >= 0 and hi is not None) else None
    if isinstance(node, ast.Subscript) and _is_arange_call(node.value):
        if _extract_broadcast_slices(node.slice) is not None:
            return _min_index_value(node.value, extra_pos_dumps, nonneg_symbols)
        return None
    if isinstance(node, ast.Call):
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == "tl"
        ):
            if func.attr == "num_programs":
                return 1
            if func.attr == "program_id":
                return 0
        return None
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.UAdd):
            return _min_index_value(node.operand, extra_pos_dumps, nonneg_symbols)
        if isinstance(node.op, ast.USub) and _is_int_const(node.operand):
            return -node.operand.value
        return None
    if isinstance(node, ast.BinOp):
        la = _min_index_value(node.left, extra_pos_dumps, nonneg_symbols)
        ra = _min_index_value(node.right, extra_pos_dumps, nonneg_symbols)
        if isinstance(node.op, ast.Add):
            return (la + ra) if (la is not None and ra is not None) else None
        if isinstance(node.op, ast.Sub):
            if la is not None and _is_int_const(node.right):
                return la - node.right.value
            return None
        if isinstance(node.op, ast.Mult):
            if _is_int_const(node.left) and node.left.value >= 0 and ra is not None:
                return node.left.value * ra
            if _is_int_const(node.right) and node.right.value >= 0 and la is not None:
                return la * node.right.value
            if la is not None and ra is not None and la >= 0 and ra >= 0:
                return la * ra
            return None
        if isinstance(node.op, ast.FloorDiv):
            if ra is not None and ra >= 1:
                b_dmp = ast.dump(node.right)
                for num_cand in _extract_cdiv_numerator_nodes(node, b_dmp):
                    cand_min = _min_index_value(
                        num_cand, extra_pos_dumps, nonneg_symbols
                    )
                    if cand_min is not None and cand_min >= 1:
                        return 1
                if _is_int_const(node.right) and la is not None:
                    return la // node.right.value
                if la is not None and la >= 0:
                    return 0
            return None
        if isinstance(node.op, ast.Mod):
            if la is not None and la >= 0 and ra is not None and ra >= 1:
                return 0
            return None
    return None


def _is_pos_index_ast(
    node: ast.AST,
    extra_pos_dumps: frozenset[str] = frozenset(),
    nonneg_symbols: frozenset[str] = frozenset(),
) -> bool:
    lo = _min_index_value(node, extra_pos_dumps, nonneg_symbols)
    return lo is not None and lo >= 1


def _is_nonneg_index_ast(
    node: ast.AST,
    extra_pos_dumps: frozenset[str] = frozenset(),
    nonneg_symbols: frozenset[str] = frozenset(),
) -> bool:
    lo = _min_index_value(node, extra_pos_dumps, nonneg_symbols)
    return lo is not None and lo >= 0


def _is_strictly_less_than_divisor(
    rem: ast.AST,
    div: ast.AST,
    extra_pos_dumps: frozenset[str] = frozenset(),
    nonneg_symbols: frozenset[str] = frozenset(),
) -> bool:
    if not (
        _is_nonneg_index_ast(rem, extra_pos_dumps, nonneg_symbols)
        and _is_pos_index_ast(div, extra_pos_dumps, nonneg_symbols)
    ):
        return False
    div_dmp = ast.dump(div)
    if _is_int_const(rem) and _is_int_const(div):
        return 0 <= rem.value < div.value
    arange_node = (
        rem.value
        if (isinstance(rem, ast.Subscript) and _is_arange_call(rem.value))
        else (rem if _is_arange_call(rem) else None)
    )
    if (
        arange_node is not None
        and _is_int_const(arange_node.args[0])
        and arange_node.args[0].value == 0
    ):
        if ast.dump(arange_node.args[1]) == div_dmp:
            return True
        if (
            _is_int_const(arange_node.args[1])
            and _is_int_const(div)
            and arange_node.args[1].value <= div.value
        ):
            return True
    if (
        isinstance(rem, ast.BinOp)
        and isinstance(rem.op, ast.Mod)
        and _is_nonneg_index_ast(rem.left, extra_pos_dumps, nonneg_symbols)
        and _is_pos_index_ast(rem.right, extra_pos_dumps, nonneg_symbols)
    ):
        if ast.dump(rem.right) == div_dmp:
            return True
        if (
            _is_int_const(rem.right)
            and _is_int_const(div)
            and rem.right.value <= div.value
        ):
            return True
    return False


def _match_quot_times_div_plus_rem(
    expr: ast.AST,
    divisor: ast.AST,
    nonneg_symbols: frozenset[str] = frozenset(),
) -> tuple[ast.AST, ast.AST] | None:
    div_dmp = ast.dump(divisor)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
        for q_side, d_side in ((expr.left, expr.right), (expr.right, expr.left)):
            if ast.dump(d_side) == div_dmp and _is_nonneg_index_ast(
                q_side, nonneg_symbols=nonneg_symbols
            ):
                return q_side, ast.Constant(0)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        for prod_side, rem_side in ((expr.left, expr.right), (expr.right, expr.left)):
            if not _is_strictly_less_than_divisor(
                rem_side, divisor, nonneg_symbols=nonneg_symbols
            ):
                continue
            if isinstance(prod_side, ast.BinOp) and isinstance(prod_side.op, ast.Mult):
                for q_side, d_side in (
                    (prod_side.left, prod_side.right),
                    (prod_side.right, prod_side.left),
                ):
                    if ast.dump(d_side) == div_dmp and _is_nonneg_index_ast(
                        q_side, nonneg_symbols=nonneg_symbols
                    ):
                        return q_side, rem_side
    return None


def _make_offset_ast(base: ast.AST, delta: int) -> ast.AST:
    if delta == 0:
        return base
    if delta > 0:
        return ast.BinOp(left=base, op=ast.Add(), right=ast.Constant(delta))
    return ast.BinOp(left=base, op=ast.Sub(), right=ast.Constant(-delta))


def _match_div_times_divisor(node: ast.AST) -> tuple[ast.AST, ast.AST] | None:
    if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult)):
        return None
    for q_side, d_side in ((node.left, node.right), (node.right, node.left)):
        if isinstance(q_side, ast.BinOp) and isinstance(q_side.op, ast.FloorDiv):
            if ast.dump(q_side.right) == ast.dump(d_side):
                return q_side.left, d_side
    return None


def _split_const_offset(node: ast.AST) -> tuple[ast.AST, int]:
    if _is_int_const(node):
        return ast.Constant(0), node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        if _is_int_const(node.right) and _is_pure_index_ast(node.left):
            delta = (
                node.right.value
                if isinstance(node.op, ast.Add)
                else -node.right.value
            )
            return node.left, delta
        if (
            isinstance(node.op, ast.Add)
            and _is_int_const(node.left)
            and _is_pure_index_ast(node.right)
        ):
            return node.right, node.left.value
    return node, 0


def _simplify_index_ast(
    node: ast.AST,
    nonneg_symbols: frozenset[str] = frozenset(),
) -> tuple[ast.AST, bool]:
    changed = False
    if isinstance(node, ast.UnaryOp):
        opnd, c = _simplify_index_ast(node.operand, nonneg_symbols)
        changed |= c
        if isinstance(node.op, ast.UAdd) and _is_pure_index_ast(opnd):
            return opnd, True
        if isinstance(node.op, ast.USub) and _is_int_const(opnd):
            return ast.Constant(-opnd.value), True
        return (ast.UnaryOp(op=node.op, operand=opnd) if c else node), changed

    if isinstance(node, ast.BinOp):
        left, cl = _simplify_index_ast(node.left, nonneg_symbols)
        right, cr = _simplify_index_ast(node.right, nonneg_symbols)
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

        # Associative constant folding: (X +/- C1) +/- C2
        if (
            isinstance(op, (ast.Add, ast.Sub))
            and _is_int_const(right)
            and _is_pure_index_ast(left)
        ):
            c2 = right.value if isinstance(op, ast.Add) else -right.value
            if c2 == 0:
                return left, True
            if isinstance(left, ast.BinOp) and isinstance(
                left.op, (ast.Add, ast.Sub)
            ):
                if _is_int_const(left.right) and _is_pure_index_ast(left.left):
                    c1 = (
                        left.right.value
                        if isinstance(left.op, ast.Add)
                        else -left.right.value
                    )
                    return _make_offset_ast(left.left, c1 + c2), True
                if (
                    isinstance(left.op, ast.Add)
                    and _is_int_const(left.left)
                    and _is_pure_index_ast(left.right)
                ):
                    return _make_offset_ast(left.right, left.left.value + c2), True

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
                        and _is_nonneg_index_ast(
                            dm[0], nonneg_symbols=nonneg_symbols
                        )
                        and _is_pos_index_ast(dm[1], nonneg_symbols=nonneg_symbols)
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
            if _is_pos_index_ast(right, nonneg_symbols=nonneg_symbols):
                qr = _match_quot_times_div_plus_rem(left, right, nonneg_symbols)
                if qr is not None:
                    return qr[0], True
                if _is_strictly_less_than_divisor(
                    left, right, nonneg_symbols=nonneg_symbols
                ):
                    return ast.Constant(0), True
            # (x % k) // m -> 0  when x >= 0 and 0 < k <= m
            if (
                isinstance(left, ast.BinOp)
                and isinstance(left.op, ast.Mod)
                and _is_nonneg_index_ast(left.left, nonneg_symbols=nonneg_symbols)
                and _is_int_const(left.right)
                and _is_int_const(right)
                and 0 < left.right.value <= right.value
            ):
                return ast.Constant(0), True

        elif isinstance(op, ast.Mod):
            if (
                _is_int_const(right)
                and right.value == 1
                and _is_nonneg_index_ast(left, nonneg_symbols=nonneg_symbols)
            ):
                return ast.Constant(0), True
            if _is_pos_index_ast(right, nonneg_symbols=nonneg_symbols):
                qr = _match_quot_times_div_plus_rem(left, right, nonneg_symbols)
                if qr is not None:
                    return qr[1], True
                if _is_strictly_less_than_divisor(
                    left, right, nonneg_symbols=nonneg_symbols
                ):
                    return left, True

        return (ast.BinOp(left=left, op=op, right=right) if changed else node), changed

    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        left, cl = _simplify_index_ast(node.left, nonneg_symbols)
        right, cr = _simplify_index_ast(node.comparators[0], nonneg_symbols)
        if cl or cr:
            return ast.Compare(left=left, ops=node.ops, comparators=[right]), True
        return node, False

    return node, False


def simplify_python_index_expr(
    expr: str,
    *,
    nonneg_symbols: frozenset[str] = frozenset(),
) -> str:
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return expr
    orig_axes = _triton_shape_axes(tree.body)
    new_body, changed = _simplify_index_ast(tree.body, nonneg_symbols)
    if not changed:
        return expr
    if orig_axes is not None and _triton_shape_axes(new_body) != orig_axes:
        return expr
    return ast.unparse(new_body)


def _flatten_bitand_ast(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd):
        return _flatten_bitand_ast(node.left) + _flatten_bitand_ast(node.right)
    return [node]


def _is_mask_clause_tautology(
    node: ast.AST,
    extra_pos_dumps: frozenset[str] = frozenset(),
    nonneg_symbols: frozenset[str] = frozenset(),
) -> bool:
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

    # nonneg >= c  where _min_index_value(lhs) >= c  (includes nonneg >= 0)
    if isinstance(op, ast.GtE) and _is_int_const(rhs):
        lo = _min_index_value(lhs, extra_pos_dumps, nonneg_symbols)
        if lo is not None and lo >= rhs.value:
            return True
    if isinstance(op, ast.LtE) and _is_int_const(lhs):
        lo = _min_index_value(rhs, extra_pos_dumps, nonneg_symbols)
        if lo is not None and lo >= lhs.value:
            return True
    if isinstance(op, ast.Gt) and _is_int_const(rhs):
        lo = _min_index_value(lhs, extra_pos_dumps, nonneg_symbols)
        if lo is not None and lo > rhs.value:
            return True
    if isinstance(op, ast.Lt) and _is_int_const(lhs):
        lo = _min_index_value(rhs, extra_pos_dumps, nonneg_symbols)
        if lo is not None and lo > lhs.value:
            return True

    # tl.arange(0, N)[...] < N  or  (x % d) < m  where x >= 0, d >= 1
    if isinstance(op, ast.Lt) and _is_strictly_less_than_divisor(
        lhs, rhs, extra_pos_dumps, nonneg_symbols
    ):
        return True

    # (x // D) < M  when D, M are positive constants and x < D * M (e.g. arange(0, 4) // 2 < 2, (y % 9) // 3 < 3)
    if (
        isinstance(op, ast.Lt)
        and isinstance(lhs, ast.BinOp)
        and isinstance(lhs.op, ast.FloorDiv)
        and _is_int_const(lhs.right)
        and _is_int_const(rhs)
        and lhs.right.value >= 1
        and rhs.value >= 1
        and _is_strictly_less_than_divisor(
            lhs.left,
            ast.Constant(lhs.right.value * rhs.value),
            extra_pos_dumps,
            nonneg_symbols,
        )
    ):
        return True

    # ((x % P) // B) < A  where x >= 0, A >= 1, B >= 1, and P == A * B (up to Mult associativity/commutativity)
    if (
        isinstance(op, ast.Lt)
        and isinstance(lhs, ast.BinOp)
        and isinstance(lhs.op, ast.FloorDiv)
        and isinstance(lhs.left, ast.BinOp)
        and isinstance(lhs.left.op, ast.Mod)
        and _is_nonneg_index_ast(lhs.left.left, extra_pos_dumps, nonneg_symbols)
        and _is_pos_index_ast(lhs.left.right, extra_pos_dumps, nonneg_symbols)
        and _is_pos_index_ast(lhs.right, extra_pos_dumps, nonneg_symbols)
        and _is_pos_index_ast(rhs, extra_pos_dumps, nonneg_symbols)
        and _mult_factors_equal_product(lhs.left.right, lhs.right, rhs)
    ):
        return True

    if (
        isinstance(op, ast.Lt)
        and isinstance(lhs, ast.BinOp)
        and isinstance(lhs.op, ast.Mod)
        and _is_nonneg_index_ast(lhs.left, extra_pos_dumps, nonneg_symbols)
        and _is_pos_index_ast(lhs.right, extra_pos_dumps, nonneg_symbols)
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


def _extract_cdiv_numerator_nodes(rhs: ast.AST, divisor_dump: str) -> list[ast.AST]:
    """Return candidate AST nodes of `M` when `rhs` has the form `(M + B - 1) // B`."""
    if not (isinstance(rhs, ast.BinOp) and isinstance(rhs.op, ast.FloorDiv)):
        return []
    if ast.dump(rhs.right) != divisor_dump:
        return []
    num = rhs.left
    b_node = rhs.right
    candidates: list[ast.AST] = []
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
            candidates.append(num.left.left)
        if ast.dump(num.left.left) == divisor_dump:
            candidates.append(num.left.right)
    # Case 2: (M + (B_const - 1)) // B_const
    if (
        _is_int_const(b_node)
        and isinstance(num, ast.BinOp)
        and isinstance(num.op, ast.Add)
    ):
        bm1 = b_node.value - 1
        if _is_int_const(num.right) and num.right.value == bm1:
            candidates.append(num.left)
        if _is_int_const(num.left) and num.left.value == bm1:
            candidates.append(num.right)
    # Case 3: (B + (M_const - 1)) // B  (after associative folding of `(M_const + B) - 1`)
    if isinstance(num, ast.BinOp) and isinstance(num.op, ast.Add):
        if (
            ast.dump(num.left) == divisor_dump
            and _is_int_const(num.right)
            and num.right.value >= 0
        ):
            candidates.append(ast.Constant(num.right.value + 1))
        if (
            ast.dump(num.right) == divisor_dump
            and _is_int_const(num.left)
            and num.left.value >= 0
        ):
            candidates.append(ast.Constant(num.left.value + 1))
    return candidates


def _extract_cdiv_numerator(rhs: ast.AST, divisor_dump: str) -> list[str]:
    return [ast.dump(n) for n in _extract_cdiv_numerator_nodes(rhs, divisor_dump)]


def simplify_python_mask_expr(
    mask_expr: str,
    *,
    nonneg_symbols: frozenset[str] = frozenset(),
    upper_bounds: tuple[tuple[str, str], ...] = (),
) -> str | None:
    try:
        tree = ast.parse(mask_expr, mode="eval")
    except SyntaxError:
        return None

    orig_axes = _triton_shape_axes(tree.body)
    raw_clauses = _flatten_bitand_ast(tree.body)
    simp_clauses = [_simplify_index_ast(cl, nonneg_symbols)[0] for cl in raw_clauses]

    # Parse outer loop upper-bound invariants `0 <= iv < bound`
    seeded_upper_const: dict[str, int] = {}
    seeded_upper_symbolic: set[tuple[str, str]] = set()
    seeded_upper_nodes: dict[str, list[ast.AST]] = {}
    seeded_diff_bounds: dict[tuple[str, str], int] = {}
    for var_expr_str, bound_expr_str in upper_bounds:
        try:
            v_ast = _simplify_index_ast(
                ast.parse(var_expr_str, mode="eval").body, nonneg_symbols
            )[0]
            b_ast = _simplify_index_ast(
                ast.parse(bound_expr_str, mode="eval").body, nonneg_symbols
            )[0]
        except SyntaxError:
            continue
        if not (_is_pure_index_ast(v_ast) and _is_pure_index_ast(b_ast)):
            continue
        v_dmp = ast.dump(v_ast)
        b_dmp = ast.dump(b_ast)
        seeded_upper_symbolic.add((v_dmp, b_dmp))
        seeded_upper_nodes.setdefault(v_dmp, []).append(b_ast)
        if _is_int_const(b_ast) and b_ast.value >= 1:
            prev_c = seeded_upper_const.get(v_dmp)
            if prev_c is None or b_ast.value < prev_c:
                seeded_upper_const[v_dmp] = b_ast.value
        bv, cv = _split_const_offset(v_ast)
        bb, cb = _split_const_offset(b_ast)
        dk = (ast.dump(bv), ast.dump(bb))
        dval = cb - cv
        prev_d = seeded_diff_bounds.get(dk)
        if prev_d is None or dval < prev_d:
            seeded_diff_bounds[dk] = dval

    # Pre-scan strict upper bounds `(X < P)` where X >= 0 and all factors of P are >= 0:
    # on any lane where `X < P` holds, every non-negative factor of P is strictly >= 1.
    pos_factor_dumps: set[str] = set()
    for cl in simp_clauses:
        if (
            isinstance(cl, ast.Compare)
            and len(cl.ops) == 1
            and isinstance(cl.ops[0], ast.Lt)
            and len(cl.comparators) == 1
            and _is_nonneg_index_ast(cl.left, nonneg_symbols=nonneg_symbols)
        ):
            factors = _flatten_mult_nodes(cl.comparators[0])
            if factors and all(
                _is_nonneg_index_ast(f, nonneg_symbols=nonneg_symbols) for f in factors
            ):
                for f in factors:
                    pos_factor_dumps.add(ast.dump(f))
    extra_pos = frozenset(pos_factor_dumps)

    kept: list[tuple[str, ast.AST]] = []
    seen_dumps: set[str] = set()

    for simp in simp_clauses:
        if _is_mask_clause_tautology(simp, extra_pos, nonneg_symbols):
            continue
        if (
            isinstance(simp, ast.Compare)
            and len(simp.ops) == 1
            and len(simp.comparators) == 1
            and isinstance(simp.ops[0], (ast.Lt, ast.Gt))
        ):
            lt_lhs = simp.left if isinstance(simp.ops[0], ast.Lt) else simp.comparators[0]
            lt_rhs = simp.comparators[0] if isinstance(simp.ops[0], ast.Lt) else simp.left
            if _is_pure_index_ast(lt_lhs) and _is_pure_index_ast(lt_rhs):
                l_dmp = ast.dump(lt_lhs)
                if (l_dmp, ast.dump(lt_rhs)) in seeded_upper_symbolic:
                    continue
                if (
                    _is_int_const(lt_rhs)
                    and l_dmp in seeded_upper_const
                    and seeded_upper_const[l_dmp] <= lt_rhs.value
                ):
                    continue
                bx, cx = _split_const_offset(lt_lhs)
                by, cy = _split_const_offset(lt_rhs)
                dk = (ast.dump(bx), ast.dump(by))
                if dk in seeded_diff_bounds and seeded_diff_bounds[dk] <= (cy - cx):
                    continue
        dmp = ast.dump(simp)
        if dmp not in seen_dumps:
            seen_dumps.add(dmp)
            kept.append((dmp, simp))

    if not kept:
        return mask_expr if orig_axes and len(orig_axes) >= 2 else "True"

    # Z-exact linear offset dominance pruning across kept clauses:
    # 1) Base + c >= k  <==>  Base >= k - c   (stronger max(k - c) implies weaker)
    # 2) BaseX + cx < BaseY + cy  <==>  BaseX - BaseY < cy - cx  (tighter min(cy - cx) implies looser)
    if len(kept) >= 2:
        zero_dmp = ast.dump(ast.Constant(0))
        best_lb: dict[str, tuple[int, int]] = {}
        lb_of_idx: dict[int, str] = {}
        best_diff: dict[tuple[str, str], tuple[int, int]] = {}
        diff_of_idx: dict[int, tuple[str, str]] = {}

        for idx, (_dmp, cl) in enumerate(kept):
            if not (
                isinstance(cl, ast.Compare)
                and len(cl.ops) == 1
                and len(cl.comparators) == 1
            ):
                continue
            op0 = cl.ops[0]
            lhs0 = cl.left
            rhs0 = cl.comparators[0]
            if isinstance(op0, ast.GtE) and _is_pure_index_ast(lhs0) and _is_int_const(rhs0):
                b_node, c_off = _split_const_offset(lhs0)
                b_dmp = ast.dump(b_node)
                if b_dmp != zero_dmp:
                    req = rhs0.value - c_off
                    lb_of_idx[idx] = b_dmp
                    prev_lb = best_lb.get(b_dmp)
                    if prev_lb is None or req > prev_lb[0]:
                        best_lb[b_dmp] = (req, idx)
            elif isinstance(op0, ast.LtE) and _is_int_const(lhs0) and _is_pure_index_ast(rhs0):
                b_node, c_off = _split_const_offset(rhs0)
                b_dmp = ast.dump(b_node)
                if b_dmp != zero_dmp:
                    req = lhs0.value - c_off
                    lb_of_idx[idx] = b_dmp
                    prev_lb = best_lb.get(b_dmp)
                    if prev_lb is None or req > prev_lb[0]:
                        best_lb[b_dmp] = (req, idx)
            elif isinstance(op0, (ast.Lt, ast.Gt)) and _is_pure_index_ast(lhs0) and _is_pure_index_ast(rhs0):
                xl = lhs0 if isinstance(op0, ast.Lt) else rhs0
                yr = rhs0 if isinstance(op0, ast.Lt) else lhs0
                bx, cx = _split_const_offset(xl)
                by, cy = _split_const_offset(yr)
                pk = (ast.dump(bx), ast.dump(by))
                dval = cy - cx
                diff_of_idx[idx] = pk
                prev_df = best_diff.get(pk)
                if prev_df is None or dval < prev_df[0]:
                    best_diff[pk] = (dval, idx)

        if lb_of_idx or diff_of_idx:
            kept = [
                pair
                for idx, pair in enumerate(kept)
                if not (
                    idx in lb_of_idx and best_lb[lb_of_idx[idx]][1] != idx
                )
                and not (
                    idx in diff_of_idx and best_diff[diff_of_idx[idx]][1] != idx
                )
            ]

    # Record strict upper bounds `(X < M)` where X is proved non-negative
    upper_bounds_const: dict[str, int] = dict(seeded_upper_const)
    upper_bounds_symbolic: set[tuple[str, str]] = set(seeded_upper_symbolic)
    upper_bounds_nodes: dict[str, list[ast.AST]] = {
        k: list(v) for k, v in seeded_upper_nodes.items()
    }
    for _dmp, cl in kept:
        if (
            isinstance(cl, ast.Compare)
            and len(cl.ops) == 1
            and isinstance(cl.ops[0], ast.Lt)
            and len(cl.comparators) == 1
            and _is_nonneg_index_ast(cl.left, extra_pos, nonneg_symbols)
        ):
            x_dmp = ast.dump(cl.left)
            rhs = cl.comparators[0]
            upper_bounds_symbolic.add((x_dmp, ast.dump(rhs)))
            upper_bounds_nodes.setdefault(x_dmp, []).append(rhs)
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
                and _is_nonneg_index_ast(cl.left.left, extra_pos, nonneg_symbols)
                and _is_pos_index_ast(cl.left.right, extra_pos, nonneg_symbols)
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
                # (X < P) & ((X // B) < A) where P == A * B and A, B >= 1 -> implied True
                if _is_pos_index_ast(rhs, extra_pos, nonneg_symbols) and any(
                    _mult_factors_equal_product(p_bound, b_node, rhs)
                    for p_bound in upper_bounds_nodes.get(x_dmp, ())
                ):
                    continue
            pruned.append(cl)
    else:
        pruned = [cl for _dmp, cl in kept]

    if not pruned:
        return mask_expr if orig_axes and len(orig_axes) >= 2 else "True"
    if orig_axes:
        pruned_axes: tuple[str, ...] | None = ()
        for cl in pruned:
            cl_axes = _triton_shape_axes(cl)
            if cl_axes is None or pruned_axes is None:
                pruned_axes = None
                break
            pruned_axes = _merge_shape_axes(pruned_axes, cl_axes)
        if pruned_axes != orig_axes:
            return mask_expr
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
