import unittest
from pathlib import Path
import numpy as np
from metrics import evaluate, choose


class Evaluation(unittest.TestCase):
    def test_no_reject_everything(self):
        curve = [dict(limit=0,known_rejected=1,strangers_accepted=0),
                 dict(limit=.4,known_rejected=.45,strangers_accepted=.5)]
        self.assertEqual(choose(curve)['limit'],.4)

    def test_camera_junk_and_frozen_limit(self):
        q = [Path('1_c1'), Path('2_c1')]
        g = [Path('1_c1'),Path('-1_c2'),Path('1_c2'),Path('2_c2')]
        feats = np.array([[1,0],[0,1],[1,0],[1,0],[.6,.8],[.8,.6]])
        result = evaluate(q,g,feats,.25)
        self.assertEqual(result['rank1'],0)
        self.assertEqual(result['mAP'],.5)
        self.assertEqual(result['strangers_accepted'],1)
        self.assertEqual(result['known_rejected'],1)
        self.assertNotIn('curve',result)

