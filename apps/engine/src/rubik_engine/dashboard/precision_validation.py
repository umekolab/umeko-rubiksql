"""Use executed SQL and its result to detect premature measure rounding."""
from decimal import Decimal, InvalidOperation

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.scope import Scope, build_scope


def _number(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = Decimal(str(value))
        return number if number.is_finite() else None
    except InvalidOperation:
        return None


def _integer(node):
    if isinstance(node, exp.Neg):
        value = _integer(node.this)
        return -value if value is not None else None
    if isinstance(node, exp.Literal) and node.is_int:
        return int(node.this)
    return None


def _type_scale(datatype, dialect):
    if not isinstance(datatype, exp.DataType):
        return None
    if datatype.this in exp.DataType.INTEGER_TYPES:
        return 0
    if datatype.this == exp.DataType.Type.DECIMAL:
        params = datatype.expressions
        if len(params) >= 2:
            return _integer(params[1].this)
        if params or dialect in {"mysql", "tsql"}:
            return 0
    return None


def _source_scale(datatype, dialect):
    scale = _type_scale(datatype, dialect)
    if scale is None and datatype.this in {exp.DataType.Type.DECIMAL, exp.DataType.Type.FLOAT, exp.DataType.Type.DOUBLE}:
        return float("inf")
    return scale


def _output(scope, name, index=None):
    projections = scope.expression.selects
    if index is not None:
        return projections[index].unalias()
    for names in (scope.outer_columns, [item.alias_or_name for item in projections]):
        matches = [i for i, alias in enumerate(names) if alias.casefold() == name.casefold()]
        if len(matches) == 1 and matches[0] < len(projections):
            return projections[matches[0]].unalias()
    return exp.column(name) if any(item.is_star for item in projections) else None


def _origin(scope, column):
    sources = [source for alias, (_, source) in scope.selected_sources.items()
               if not column.table or alias.casefold() == column.table.casefold()]
    if len(sources) == 1:
        return sources[0]
    if all(isinstance(source, Scope) for source in sources):
        matches = [source for source in sources if _output(source, column.name) is not None]
        if len(matches) == 1:
            return matches[0]
    return None


def _scale(node, scope, dialect, column_type, depth=0):
    """An upper bound on fractional digits only when supported by SQL or schema."""
    if node is None or depth >= 32:
        return None
    if isinstance(node, exp.Column):
        source = _origin(scope, node)
        if isinstance(source, Scope):
            return _scale(_output(source, node.name), source, dialect, column_type, depth + 1)
        if isinstance(source, exp.Table) and column_type is not None:
            raw = column_type(".".join(part.name for part in source.parts), node.name)
            if raw:
                try:
                    return _source_scale(exp.DataType.build(raw, dialect=dialect), dialect)
                except SqlglotError:
                    return None
    if isinstance(node, exp.Cast):
        scale = _source_scale(node.to, dialect)
        if scale == float("inf") and node.to.this == exp.DataType.Type.DECIMAL:
            operand_scale = _scale(node.this, scope, dialect, column_type, depth + 1)
            return operand_scale if operand_scale is not None else scale
        return scale
    if isinstance(node, exp.Count):
        return 0
    if isinstance(node, exp.Literal) and not node.is_string:
        number = _number(node.this)
        return max(0, -number.as_tuple().exponent) if number is not None else None
    if isinstance(node, (exp.Paren, exp.Neg, exp.Sum, exp.Min, exp.Max)):
        return _scale(node.this, scope, dialect, column_type, depth + 1)
    if isinstance(node, (exp.Div, exp.Avg)):
        return float("inf")  # A ratio or average has no fixed scale inherited from its operands.
    if isinstance(node, (exp.Add, exp.Sub, exp.Mul)):
        left = _scale(node.left, scope, dialect, column_type, depth + 1)
        right = _scale(node.right, scope, dialect, column_type, depth + 1)
        if left is not None and right is not None:
            return left + right if isinstance(node, exp.Mul) else max(left, right)
    return None


def _integer_division(node, scope, dialect, column_type, rows, columns):
    # With two integer operands, these dialects discard a fractional remainder.
    # Require a known discarded remainder, not just a result with trailing zeros.
    if dialect not in {"postgres", "sqlite", "tsql"}:
        return False
    operands = (node.left, node.right)
    if any(_scale(operand, scope, dialect, column_type) != 0 for operand in operands):
        return False
    projections = scope.expression.selects
    bindings = [next((i for i, item in enumerate(projections)
                      if item.unalias() == operand), None) for operand in operands]
    if len(projections) != len(columns):
        bindings = [None, None]
    for row in rows:
        numbers = [_number(row[index]) if index is not None else _number(_integer(operand))
                   for operand, index in zip(operands, bindings)]
        left, right = numbers
        if (left is not None and right and left == left.to_integral_value()
                and right == right.to_integral_value() and int(left) % int(right)):
            return True
    return False


def _loss(node, scope, context, depth=0):
    dialect, column_type, rows, columns = context
    if node is None or depth >= 32:
        return None
    if isinstance(node, exp.Column):
        source = _origin(scope, node)
        if isinstance(source, Scope):
            return _loss(_output(source, node.name), source, (dialect, column_type, [], []), depth + 1)
        return None
    if isinstance(node, (exp.Round, exp.Trunc, exp.Cast)):
        operand = node.this
        available = _scale(operand, scope, dialect, column_type)
        if isinstance(node, exp.Cast):
            limit = _type_scale(node.to, dialect)
            if limit is not None and available is not None and available > limit:
                return node.to.sql(dialect=dialect)
        else:
            decimals = node.args.get("decimals")
            limit = _integer(decimals) if decimals is not None else 0
            if available is None or limit is None or available > limit:
                return node.sql_name()
    if isinstance(node, exp.Div) and _integer_division(node, scope, dialect, column_type, rows, columns):
        return "整数除法丢失余数"
    # Follow result arithmetic and value branches, without judging grouping
    # expressions or changing business operations inside aggregate arguments.
    if isinstance(node, (exp.Paren, exp.Neg, exp.Cast, exp.Nullif)):
        values = [node.this]
    elif isinstance(node, exp.If):
        values = [node.args.get("true"), node.args.get("false")]
    elif isinstance(node, exp.Case):
        values = [*node.args.get("ifs", []), node.args.get("default")]
    elif isinstance(node, (exp.Add, exp.Sub, exp.Mul, exp.Div, exp.Coalesce)):
        values = node.iter_expressions()
    else:
        return None
    return next((loss for value in values if (loss := _loss(value, scope, context, depth + 1))), None)


def _branches(scope):
    if scope.union_scopes:
        for branch in scope.union_scopes:
            yield from _branches(branch)
    else:
        yield scope


def validate_sql_precision(sql, data, *, dimensions=(), measures=(), decimals=None, dialect=None, column_type=None):
    """Report numeric output fields with evidence that SQL reduced their precision."""
    try:
        scope = build_scope(sqlglot.parse_one(sql, read=dialect))
    except SqlglotError:
        return
    if scope is None or not data.rows:
        return
    findings = {}
    for i, field in enumerate(data.columns):
        if field in dimensions and field not in measures:
            continue
        values = [_number(row[i]) for row in data.rows if row[i] is not None]
        if not values or None in values:
            continue
        integer_rows = data.rows if all(value == value.to_integral_value() for value in values) else []
        for branch in _branches(scope):
            fields = branch.expression.selects
            positional = len(fields) == len(data.columns) and not any(item.is_star for item in fields)
            node = _output(branch, field, i if positional else None)
            if loss := _loss(node, branch, (dialect, column_type, integer_rows if branch is scope else [], data.columns)):
                findings[field] = loss
                break
    if findings:
        fields = "；".join(f"字段 {field!r} 使用 {reason}" +
                          (f"（encoding.decimals={decimals[field]}）" if decimals and field in decimals else "")
                          for field, reason in findings.items())
        raise ValueError(f"查询结果精度校验失败：{fields}。请让这些列保留计算精度，修改 SQL 后重新查询并提交。"
                         "显示精度和单位换算只由 encoding.decimals 和 encoding.scale 控制，导出和解读使用原始计算值。")
