"""Bounded decimal arithmetic shared by diagnosis and normal answers.

This is the diagnosis calculator's grammar and exact rational evaluator. It
never evaluates Python; named calls are a small arithmetic-only allowlist.
"""
from __future__ import annotations

import re
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction

CALCULATOR_CHARS = 1024
CALCULATOR_DEPTH = 64
CALCULATOR_PRECISION = 50
_FUNCTIONS = {"sum", "diff", "ratio", "percent", "average", "round"}


def calculate_decimal(expression):
    """Parse decimal literals and keep exact rational intermediates.

    Finite decimal outputs are exact even beyond Decimal's default context.
    Nonterminating outputs retain their exact fraction and label the decimal
    representation as an approximation. round uses ties-to-even.
    """
    result = {"ok": False, "expression": expression, "result": None, "exact": None,
              "approximate": None, "decimal_precision": None, "exact_fraction": None}
    if not isinstance(expression, str) or not expression.strip() or len(expression) > CALCULATOR_CHARS:
        return {**result, "error": {"code": "invalid_expression", "message": "需要1至1024字符的普通十进制算式"}}
    normalized = expression.translate(str.maketrans({"−": "-", "×": "*", "÷": "/"}))
    tokens, position = [], 0
    number = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")
    name = re.compile(r"[a-z]+")
    while position < len(normalized):
        if normalized[position].isspace():
            position += 1
            continue
        match = number.match(normalized, position)
        function = name.match(normalized, position)
        if match:
            tokens.append(match.group())
            position = match.end()
        elif function and function.group() in _FUNCTIONS:
            tokens.append(function.group())
            position = function.end()
        elif normalized[position] in "+-*/(),":
            tokens.append(normalized[position])
            position += 1
        else:
            return {**result, "error": {"code": "invalid_syntax", "message": "仅支持十进制四则运算、括号及sum/diff/ratio/percent/average/round；不支持其他名字或代码"}}
    index = 0

    def function_value(function, arguments):
        if not arguments:
            raise ValueError("函数至少需要一个操作数")
        if function == "sum":
            return sum(arguments, Fraction(0))
        if function == "average":
            return sum(arguments, Fraction(0)) / len(arguments)
        if function == "diff":
            if len(arguments) < 2:
                raise ValueError("diff需要至少两个操作数")
            return arguments[0] - sum(arguments[1:], Fraction(0))
        if function in {"ratio", "percent"}:
            if len(arguments) != 2:
                raise ValueError(function + "需要两个操作数")
            return arguments[0] / arguments[1] * (100 if function == "percent" else 1)
        if len(arguments) not in {1, 2}:
            raise ValueError("round需要数值和可选的小数位数")
        digits = arguments[1] if len(arguments) == 2 else Fraction(0)
        if digits.denominator != 1 or abs(digits) > CALCULATOR_CHARS:
            raise ValueError("round的小数位数必须为-1024至1024的整数")
        places = int(digits)
        factor = Fraction(10 ** places) if places >= 0 else Fraction(1, 10 ** -places)
        # Fraction.__round__ implements exact ties-to-even, including negatives.
        return Fraction(round(arguments[0] * factor)) / factor

    def atom(depth):
        nonlocal index
        if depth > CALCULATOR_DEPTH:
            raise ValueError("括号或一元运算嵌套超过64层")
        if index >= len(tokens):
            raise ValueError("算式缺少操作数")
        token = tokens[index]
        index += 1
        if token in {"+", "-"}:
            value = atom(depth + 1)
            return value if token == "+" else -value
        if token in _FUNCTIONS:
            if index >= len(tokens) or tokens[index] != "(":
                raise ValueError("函数名后需要括号")
            index += 1
            arguments = [addition(depth + 1)]
            while index < len(tokens) and tokens[index] == ",":
                index += 1
                arguments.append(addition(depth + 1))
            if index >= len(tokens) or tokens[index] != ")":
                raise ValueError("函数括号不匹配")
            index += 1
            return function_value(token, arguments)
        if token == "(":
            value = addition(depth + 1)
            if index >= len(tokens) or tokens[index] != ")":
                raise ValueError("括号不匹配")
            index += 1
            return value
        if token in {"*", "/", ")", ","}:
            raise ValueError("操作数位置不合法")
        return Fraction(Decimal(token))

    def multiplication(depth):
        nonlocal index
        value = atom(depth)
        while index < len(tokens) and tokens[index] in {"*", "/"}:
            operator = tokens[index]
            index += 1
            right = atom(depth)
            value = value * right if operator == "*" else value / right
        return value

    def addition(depth):
        nonlocal index
        value = multiplication(depth)
        while index < len(tokens) and tokens[index] in {"+", "-"}:
            operator = tokens[index]
            index += 1
            right = multiplication(depth)
            value = value + right if operator == "+" else value - right
        return value

    try:
        value = addition(0)
        if index != len(tokens):
            raise ValueError("相邻数值或括号间缺少运算符")
        denominator, twos, fives = value.denominator, 0, 0
        while denominator % 2 == 0:
            denominator //= 2
            twos += 1
        while denominator % 5 == 0:
            denominator //= 5
            fives += 1
        finite = denominator == 1
        if finite:
            scale = max(twos, fives)
            scaled = value.numerator * 2 ** (scale - twos) * 5 ** (scale - fives)
            decimal = Decimal((int(scaled < 0), tuple(int(digit) for digit in str(abs(scaled))), -scale))
        else:
            with localcontext() as context:
                context.prec = CALCULATOR_PRECISION
                context.rounding = ROUND_HALF_EVEN
                decimal = Decimal(value.numerator) / Decimal(value.denominator)
        return {**result, "ok": True, "result": format(decimal, "f"), "exact": finite,
                "approximate": not finite, "decimal_precision": None if finite else CALCULATOR_PRECISION,
                "exact_fraction": f"{value.numerator}/{value.denominator}",
                "note": "有限十进制结果精确；循环小数按50位有效数字四舍六入五成双并标记近似，exact_fraction保留精确分数；round按指定小数位四舍六入五成双；未使用float或执行代码", "error": None}
    except ZeroDivisionError:
        return {**result, "error": {"code": "division_by_zero", "message": "除数为零，无法计算"}}
    except (ValueError, ArithmeticError, RecursionError) as exc:
        return {**result, "error": {"code": "invalid_expression", "message": str(exc)}}


def calculate(*, expression=None, expressions=None):
    """Return one stable result row per supplied expression, including errors."""
    if (expression is None) == (expressions is None):
        return {"ok": False, "results": [], "error": {"code": "bad_args", "message": "expression和expressions必须且只能提供一项"}}
    if expressions is None:
        expressions = [expression]
    if not isinstance(expressions, list) or not expressions:
        return {"ok": False, "results": [], "error": {"code": "bad_args", "message": "expressions必须是非空算式数组"}}
    results = []
    for item in expressions:
        row = calculate_decimal(item)
        results.append({**row, "value": row["result"]})
    ok = all(row["ok"] for row in results)
    return {"ok": ok, "results": results,
            "error": None if ok else {"code": "calculation_failed", "message": "部分算式无法计算，详见每项error"}}
