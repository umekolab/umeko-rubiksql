"""Windows output names for chat attachments."""
from datetime import datetime
import unittest

from rubik import export_filename


class ExportNames(unittest.TestCase):
    def test_stems(self):
        for value in ("销售汇总.xlsx", "年" * 85 + ".csv", "📊" * 81 + ".xls",
                      "a*?<>|.xlsx", "abc\x01.xlsx", " .xlsx", ""):
            with self.subTest(value=value):
                filename = export_filename(value)
                self.assertLessEqual(len(filename.encode("utf-16-le")) // 2, 55)
                self.assertRegex(filename, r"^.+_结果_\d{8}_\d{6}_[0-9a-f]{4}\.csv$")
                self.assertNotRegex(filename, r'[<>:"/\\|?*\x00-\x1f]')
        self.assertTrue(export_filename("销售汇总.xlsx").startswith("销售汇总_结果_"))
        self.assertTrue(export_filename("").startswith("数据_结果_"))

    def test_devices(self):
        for stem in ("con", "PRN", "aux", "NUL", "com1", "LPT9", "CON.extra"):
            self.assertTrue(export_filename(stem + ".csv").startswith("_"), stem)

    def test_same_second(self):
        when = datetime(2026, 1, 2, 3, 4, 5)
        names = {export_filename("账单.xls", when, nonce) for nonce in ("abcd", "4321")}
        self.assertEqual(names, {"账单_结果_20260102_030405_abcd.csv",
                                 "账单_结果_20260102_030405_4321.csv"})
