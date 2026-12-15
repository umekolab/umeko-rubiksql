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
from uuid import uuid4

import openpyxl

NUMBER = re.compile(r'[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?')


def ident(s):
    return '"' + s.replace('"', '""') + '"'


def headers(values):
    names, used = [], set()
    for i, value in enumerate(values, 1):
        stem = str(value).strip() if value is not None else ''
        stem = stem or f'列{i}'
        name, n = stem, 1
        while name.casefold() in used:
            n += 1
            name = f'{stem}_{n}'
        used.add(name.casefold())
        names.append(name)
    return names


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
def sheets(path):
    if path.suffix.lower() == '.csv':
        encoding = 'utf-8-sig'
        try:
            with path.open(encoding=encoding) as f:
                for _ in f:
                    pass
        except UnicodeDecodeError:
            encoding = 'gb18030'
        with path.open(encoding=encoding, newline='') as f:
            yield [(path.stem, csv.reader(f))]
    elif path.suffix.lower() == '.xlsx':
        with closing(openpyxl.load_workbook(path, read_only=True, data_only=True)) as book:
            yield [(sheet.title, sheet.iter_rows(values_only=True)) for sheet in book]
    else:
        raise ValueError('仅支持 .xlsx 和 .csv')


def records(rows):
    for i, row in enumerate(rows):
        if any(v is not None and str(v).strip() for v in row):
            yield i, row


def convert(path: Path, dest: Path, progress=None):
    tmp = dest.with_name(uuid4().hex + '.tmp')
    layout = {}
    with sheets(path) as tables:
        for sheet_index, (title, rows) in enumerate(tables, 1):
            if progress:
                progress(sheet_index, len(tables))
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
            layout[title] = start, names, kinds
    if not layout:
        raise ValueError('文件没有非空工作表')
    try:
        with closing(sqlite3.connect(tmp)) as db, db, sheets(path) as tables:
            for title, rows in tables:
                if title not in layout:
                    continue
                start, names, kinds = layout[title]
                types = ('TEXT', 'INTEGER', 'REAL', 'TEXT')
                defs = ','.join(f'{ident(n)} {types[k]}' for n, k in zip(names, kinds))
                db.execute(f'CREATE TABLE {ident(title)} ({defs})')
                def data():
                    for pos, row in records(rows):
                        if pos > start:
                            yield tuple((cell(v)[0] if k != 3 or not isinstance(v, str) else v)
                                        for v, k in zip(chain(row, [None]*len(names)), kinds))
                db.executemany(f'INSERT INTO {ident(title)} VALUES ({",".join("?"*len(names))})', data())
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return list(layout)
