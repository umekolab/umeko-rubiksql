"""产品自定义的 sqlglot 方言（import 即注册）：Elasticsearch 的两种引号风格。

- ``rubikesxpack``：X-Pack SQL，标识符只认双引号，字符串只认单引号。
- ``rubikesbacktick``：OpenSearch / OpenDistro SQL 与 NLPchina，标识符只认反引号（opendistro 的双引号是字符串字面量；
  nlpcn 不认任何引号，驱动在发出前去掉，见 ``hb/database/elasticsearch/pseudo_schema.py``）。

两者都从 sqlglot 的通用方言派生，只改三处：引号、去掉 ``MATCH … AGAINST`` 的特殊解析（ES 的 ``MATCH(field, 'q')`` 是普通函数），
``RLIKE`` 原样往返。守卫注入 LIMIT 或补全伪 schema 时会按方言重新生成 SQL，所以生成也要尽量保持原写法：函数名不改大小写、
``INTERVAL 1 MONTH`` 不给数字加引号、``x IS NOT NULL`` 不改写成 ``NOT x IS NULL``。
"""

from __future__ import annotations

from sqlglot import exp, generator, parser, tokens
from sqlglot.dialects.dialect import Dialect
from sqlglot.tokens import TokenType

__all__ = ["ES_ANY_QUOTE", "ES_BACKTICK", "ES_XPACK", "RubikEsAnyQuote", "RubikEsBacktick", "RubikEsXpack"]

ES_XPACK = "rubikesxpack"
ES_BACKTICK = "rubikesbacktick"
#: 只给 HeavenBase 的方言规格用：知识核心执行外部 SQL 前按它解析一遍（只读与表范围检查）。一个 ES 方言规格要同时服务
#: 双引号与反引号两种风味，所以两种引号都当标识符；引号写得对不对由产品守卫按这条连接的风味先查过
ES_ANY_QUOTE = "rubikesanyquote"


def _interval_sql(self: generator.Generator, expression: exp.Interval) -> str:
    value = expression.this
    unit = expression.args.get("unit")
    unit_sql = f" {self.sql(unit)}" if unit is not None else ""
    if isinstance(value, exp.Literal) and value.is_string and value.this.strip().lstrip("-").isdigit():
        return f"INTERVAL {value.this.strip()}{unit_sql}"
    return f"INTERVAL {self.sql(value)}{unit_sql}"


def _not_sql(self: generator.Generator, expression: exp.Not) -> str:
    inner = expression.this
    if isinstance(inner, exp.Is) and isinstance(inner.expression, exp.Null):
        return f"{self.sql(inner, 'this')} IS NOT NULL"
    return f"NOT {self.sql(expression, 'this')}"


class _EsTokenizer(tokens.Tokenizer):
    QUOTES = ["'"]
    KEYWORDS = {**tokens.Tokenizer.KEYWORDS, "RLIKE": TokenType.RLIKE}


class _EsParser(parser.Parser):
    FUNCTION_PARSERS = {name: fn for name, fn in parser.Parser.FUNCTION_PARSERS.items() if name != "MATCH"}


class _EsGenerator(generator.Generator):
    TRANSFORMS = {
        **generator.Generator.TRANSFORMS,
        exp.RegexpLike: lambda self, e: f"{self.sql(e, 'this')} RLIKE {self.sql(e, 'expression')}",
        exp.Interval: _interval_sql,
        exp.Not: _not_sql,
    }


class RubikEsXpack(Dialect):
    NORMALIZE_FUNCTIONS = False

    class Tokenizer(_EsTokenizer):
        IDENTIFIERS = ['"']

    class Parser(_EsParser):
        pass

    class Generator(_EsGenerator):
        TYPE_MAPPING = {**_EsGenerator.TYPE_MAPPING, exp.DataType.Type.INT: "INTEGER"}


class RubikEsBacktick(Dialect):
    NORMALIZE_FUNCTIONS = False

    class Tokenizer(_EsTokenizer):
        IDENTIFIERS = ["`"]

    class Parser(_EsParser):
        pass

    class Generator(_EsGenerator):
        pass


class RubikEsAnyQuote(Dialect):
    NORMALIZE_FUNCTIONS = False

    class Tokenizer(_EsTokenizer):
        IDENTIFIERS = ['"', "`"]

    class Parser(_EsParser):
        pass

    class Generator(_EsGenerator):
        pass
