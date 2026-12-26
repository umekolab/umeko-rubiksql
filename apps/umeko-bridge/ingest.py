"""Stream a workbook twice to determine types before creating SQLite tables."""
import csv
import datetime
import math
import os
import re
import sqlite3
from pathlib import Path
from contextlib import contextmanager, closing
from itertools import chain


NUMBER = re.compile(r'[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?')


def ident(s):
    return '"' + s.replace('"', '""') + '"'


# https://sqlite.org/lang_keywords.html (all builds, including optional features)
SQLITE_WORDS = set("""ABORT ACTION ADD AFTER ALL ALTER ALWAYS ANALYZE AND AS ASC ATTACH AUTOINCREMENT
BEFORE BEGIN BETWEEN BY CASCADE CASE CAST CHECK COLLATE COLUMN COMMIT CONFLICT
CONSTRAINT CREATE CROSS CURRENT CURRENT_DATE CURRENT_TIME CURRENT_TIMESTAMP DATABASE
DEFAULT DEFERRABLE DEFERRED DELETE DESC DETACH DISTINCT DO DROP EACH ELSE END ESCAPE
EXCEPT EXCLUDE EXCLUSIVE EXISTS EXPLAIN FAIL FILTER FIRST FOLLOWING FOR FOREIGN FROM
FULL GENERATED GLOB GROUP GROUPS HAVING IF IGNORE IMMEDIATE IN INDEX INDEXED
INITIALLY INNER INSERT INSTEAD INTERSECT INTO IS ISNULL JOIN KEY LAST LEFT LIKE
LIMIT MATCH MATERIALIZED NATURAL NO NOT NOTHING NOTNULL NULL NULLS OF OFFSET ON OR
ORDER OTHERS OUTER OVER PARTITION PLAN PRAGMA PRECEDING PRIMARY QUERY RAISE RANGE
RECURSIVE REFERENCES REGEXP REINDEX RELEASE RENAME REPLACE RESTRICT RETURNING RIGHT
ROLLBACK ROW ROWS SAVEPOINT SELECT SET TABLE TEMP TEMPORARY THEN TIES TO TRANSACTION
TRIGGER UNBOUNDED UNION UNIQUE UPDATE USING VACUUM VALUES VIEW VIRTUAL WHEN WHERE
WINDOW WITH WITHOUT""".split())


def safe_name(value, index, used, prefix):
    from sqlglot.dialects.sqlite import SQLite
    base=re.sub(r'[\W_]+','_',str(value if value is not None else '')).strip('_') or f'{prefix}{index}'
    if (base[0].isdigit() or base.upper() in SQLITE_WORDS or
            base.lower() in SQLite.Generator.RESERVED_KEYWORDS or
            base.upper() in SQLite.Generator.RESERVED_KEYWORDS or base.lower().startswith('sqlite_')):
        base='_'+base
    name=base[:64]
    n=2
    while name.casefold() in used:
        suffix=f'_{n}'
        name=base[:64-len(suffix)]+suffix
        n+=1
    used.add(name.casefold())
    return name


def headers(values):
    used=set()
    return [safe_name(v,i,used,'列') for i,v in enumerate(values,1)]


def cell(x):
    if x is None or x == '':
        return None, 0
    if isinstance(x, (datetime.date, datetime.time)):
        return x.isoformat(), 3
    if isinstance(x, bool):
        return int(x), 1
    if isinstance(x, str) and NUMBER.fullmatch(x.strip()):
        n = x.strip().replace(',', '')
        if re.fullmatch(r'[+-]?0[0-9]+', n):
            return x, 3
        x = float(n) if any(c in n for c in '.eE') else int(n)
    if isinstance(x, int) and -(2**63) <= x < 2**63:
        return x, 1
    if isinstance(x, float) and math.isfinite(x):
        return x, 2
    return str(x), 3


@contextmanager
def sheets(path, csv_info):
    if path.suffix.lower() == '.csv':
        if not csv_info:
            for enc in ('utf-8-sig','gb18030'):
                try:
                    with path.open(encoding=enc) as f:
                        csv_info.extend((enc,sum(1 for _ in f)))
                    break
                except UnicodeDecodeError:
                    if enc=='gb18030':
                        raise
        encoding,line_count=csv_info
        with path.open(encoding=encoding, newline='') as f:
            yield [(path.stem, csv.reader(f), line_count)]
    elif path.suffix.lower() == '.xls':
        import xlrd
        book=xlrd.open_workbook(str(path),on_demand=True)
        def legacy_rows(sheet):
            for i in range(sheet.nrows):
                yield [xlrd.xldate_as_datetime(c.value,book.datemode) if c.ctype==xlrd.XL_CELL_DATE
                       else None if c.ctype in (xlrd.XL_CELL_ERROR,xlrd.XL_CELL_BLANK,xlrd.XL_CELL_EMPTY)
                       else int(c.value) if c.ctype==xlrd.XL_CELL_NUMBER and c.value.is_integer()
                       else c.value for c in sheet.row(i)]
        try:
            yield [(sheet.name,legacy_rows(sheet),sheet.nrows) for sheet in book.sheets()]
        finally:
            book.release_resources()
    elif path.suffix.lower() == '.xlsx':
        import openpyxl

        with closing(openpyxl.load_workbook(path, read_only=True, data_only=True)) as book:
            yield [(sheet.title, sheet.iter_rows(values_only=True), sheet.max_row) for sheet in book]
    else:
        raise ValueError(path.suffix)


def batched(rows, phase, index, count, estimate, progress):
    # Both passes have equal weight. Write-only XLSX files can omit dimensions.
    def report(fraction):
        if progress:
            progress(15 * phase + int(15 * (index + fraction) / count), 30)

    report(0)
    for i, row in enumerate(rows, 1):
        if i % 1000 == 0:
            fraction = i / estimate if estimate else i / (i + 10000)
            report(min(.99, fraction))
        yield row
    report(1)


def records(rows):
    for i, row in enumerate(rows):
        if any(v is not None and str(v).strip() for v in row):
            yield i, row


def remove_temp(tmp):
    for suffix in ('-journal', '-wal', '-shm', ''):
        tmp.with_name(tmp.name + suffix).unlink(missing_ok=True)


def _copy_sqlite(path: Path, dest: Path, progress=None):
    """Copy a validated SQLite input with the Online Backup API.

    Bridge-managed source snapshots are preferred, but accepting SQLite here
    keeps the lower-level conversion worker safe when recovering an existing
    row or when the standalone bridge imports a database directly.
    """
    tmp = dest.with_name(dest.name + '.tmp')
    remove_temp(tmp)
    try:
        with path.open('rb') as stream:
            if stream.read(16) != b'SQLite format 3\x00':
                raise ValueError('invalid sqlite header')
        uri = path.resolve().as_uri() + '?mode=ro'
        with closing(sqlite3.connect(uri, uri=True)) as source:
            source.execute('PRAGMA query_only=ON')
            check = source.execute('PRAGMA integrity_check').fetchone()
            if not check or str(check[0]).lower() != 'ok':
                raise ValueError('corrupt sqlite database')
            tables = [row[0] for row in source.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )]
            if not tables or not any(source.execute(
                    'SELECT COUNT(*) FROM "' + name.replace('"', '""') + '"'
                ).fetchone()[0] for name in tables):
                raise ValueError('empty sqlite database')
            with closing(sqlite3.connect(tmp)) as target:
                source.backup(target)
                target.commit()
        os.replace(tmp, dest)
        if progress:
            progress(30, 30)
        return tables
    finally:
        remove_temp(tmp)


def convert(path: Path, dest: Path, progress=None):
    if path.suffix.lower() in {'.sqlite', '.sqlite3', '.db'}:
        return _copy_sqlite(path, dest, progress)
    tmp = dest.with_name(dest.name + '.tmp')
    remove_temp(tmp)
    layout = {}
    used=set()
    csv_info = []
    with sheets(path, csv_info) as tables:
        for index, (title, rows, estimate) in enumerate(tables):
            rows = batched(rows, 0, index, len(tables), estimate, progress)
            first, start, header, kinds = None, -1, (), []
            for pos, row in records(rows):
                if first is None:
                    first = (pos, row)
                if start < 0:
                    if sum(v is not None and bool(str(v).strip()) for v in row) < 2:
                        if pos != first[0]:
                            kinds = [max(kinds[0] if kinds else 0, cell(row[0])[1])]
                        continue
                    start, header, kinds = pos, row, []
                kinds.extend([0] * (len(row) - len(kinds)))
                if pos > start:
                    for i, v in enumerate(row):
                        kinds[i] = max(kinds[i], cell(v)[1])
            if first is None:
                continue
            if start < 0:
                start, header = first
                kinds.extend([0] * (len(header) - len(kinds)))
            names = headers([*header, *([None] * (len(kinds) - len(header)))])
            layout[index] = safe_name(title,index+1,used,"表"), start, names, kinds, pos + 1
    if not layout:
        raise ValueError('empty workbook')
    try:
        with closing(sqlite3.connect(tmp)) as db, db, sheets(path, csv_info) as tables:
            for index, (title, rows, _) in enumerate(tables):
                if index not in layout:
                    continue
                title, start, names, kinds, count = layout[index]
                rows = batched(rows, 1, index, len(tables), count, progress)
                types = ('TEXT', 'INTEGER', 'REAL', 'TEXT')
                defs = ','.join(f'{ident(n)} {types[k]}' for n, k in zip(names, kinds))
                db.execute(f'CREATE TABLE {ident(title)} ({defs})')
                def data():
                    for pos, row in records(rows):
                        if pos > start:
                            yield tuple((cell(v)[0] if k != 3 or not isinstance(v, str) else v)
                                        for v, k in zip(chain(row, [None]*len(names)), kinds))
                db.executemany(f'INSERT INTO {ident(title)} VALUES ({",".join("?"*len(names))})', data())
        if progress:
            progress(30, 30)
        os.replace(tmp, dest)
    finally:
        remove_temp(tmp)
    return [row[0] for row in layout.values()]
