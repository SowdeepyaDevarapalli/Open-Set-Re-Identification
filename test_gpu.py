import random
import unittest
from pathlib import Path
import numpy as np
import torch
from gpu_train import batches, objective
from calibrate import calibrate


class TrainingTests(unittest.TestCase):
    def test_batch_and_gradients(self):
        groups = {i:list(range(i*4,i*4+4)) for i in range(16)}
        indices, = batches(groups,random.Random(42))
        self.assertEqual(len(set(indices)),64)
        labels = torch.tensor(indices)//4
        z = torch.randn(64,512,requires_grad=True)
        loss = objective(z,torch.nn.Linear(512,16),labels)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_absent_identity(self):
        paths = [Path(f'{i}_c{c}') for i in [1,2] for c in [1,2]]
        result = calibrate(paths,np.repeat(np.eye(2),2,axis=0))
        self.assertEqual(result['identities'],2)
        self.assertEqual(result['strangers_accepted'],0)
        self.assertEqual(result['known_rejected'],0)
