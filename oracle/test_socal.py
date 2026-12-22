"""The recorded-feeder script refuses files it was not written for and averages with gaps."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import socal

ROW = "2024-11-14T07:00:{:02d}.{},2024-11-14T07:00:00.0,60.0,{},{},{},0,0"


class SocalTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "7-L1.csv"

    def write(self, *lines, header=None):
        self.path.write_text("\n".join([header or ",".join(socal.HEADER) + ",a1,m1", *lines]) + "\n")

    def test_a_download_of_another_size_stops(self):
        socal.checked(b"1234", 4, "7-L1.csv")
        for data in (b"123", b"12345"):
            with self.assertRaisesRegex(socal.Changed, "7-L1.csv"):
                socal.checked(data, 4, "7-L1.csv")

    def test_another_table_stops(self):
        self.write(header="<html>")
        with self.assertRaisesRegex(socal.Changed, "7-L1.csv does not start"):
            socal.phasors(self.path)
        self.write(ROW.format(0, "0", "high", "0", "1"))
        with self.assertRaisesRegex(socal.Changed, "7-L1.csv line 2"):
            socal.phasors(self.path)

    def test_captures_are_turned_to_a_common_instant(self):
        # 1/240 s later a 60 Hz phasor has moved on by 90 degrees.
        self.write(ROW.format(0, "0", 230, 10, 5), ROW.format(10, "004166667", 230, 100, 5))
        u = socal.phasors(self.path)
        self.assertAlmostEqual(abs(u[0]), 230)
        self.assertAlmostEqual(np.degrees(np.angle(u[1] / u[0])), 0, places=4)

    def test_a_mean_needs_half_of_its_samples(self):
        x = np.full(180, 5.0)
        x[:45] = np.nan
        x[90:136] = np.nan
        mean = socal.average(x)
        self.assertEqual(mean[0], 5.0)
        self.assertTrue(np.isnan(mean[1]))


if __name__ == "__main__":
    unittest.main()
