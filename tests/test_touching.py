"""Exercise both directions with actual RGB projections and no OCR."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'CLI'))
from videocr.temporal_refinement import _review_touching


class TouchingTests(unittest.TestCase):
    def setUp(self):
        shape = (48, 240, 3)
        self.blank = np.full(shape, 50, dtype=np.uint8)
        self.a = self.blank.copy()
        self.b = self.blank.copy()
        for x in range(0, 240, 24):
            self.a[6:42, x+2:x+7] = 230
            self.b[6:42, x+14:x+19] = 230

    def check_cut(self, before, after, expected, texts=('AAA', 'BBB'), gap=0):
        def track(start, end, text):
            anchor = SimpleNamespace(rects=((0, 4, 240, 44),))
            edge = SimpleNamespace(zone=0, anchor=anchor, template=True)
            return SimpleNamespace(start=start, end=end, subtitle=SimpleNamespace(text=text),
                                   verified=True, opening=edge, closing=edge)
        a, b = track(0, 3, texts[0]), track(3+gap, 6, texts[1])
        frames = [self.a, self.a, before, after, self.b, self.b]
        reader = SimpleNamespace(read=lambda ids, zones: {(0, i): frames[i] for i in ids})
        _review_touching(reader, a, b)
        self.assertEqual((a.end, b.start), (expected, expected+gap))

    def test_onset_and_tail(self):
        self.check_cut(self.b // 5, self.b, 2)
        self.check_cut(self.a, self.a // 5, 4)

    def test_ambiguous_or_protected(self):
        self.check_cut(self.a, self.b, 3)
        self.check_cut(self.blank, self.b, 3)
        self.check_cut(self.blank, self.b, 3, gap=1)
        self.check_cut(self.a // 3 + self.b // 3, self.b, 3)
        self.check_cut(np.roll(self.a, 5, axis=1), self.b, 3)
        for texts in [('ABC', 'ABC'), ('ABCDEFG', 'ABCDEFH')]:
            self.check_cut(self.b // 5, self.b, 3, texts)
