"""BO model reuse must preserve weights, outputs, and exclusive ownership."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vit'))
import torch
from src.models.task_vectors import NonLinearTaskVector
from src.models.trial_model_pool import TrialModelPool


class TinyEncoder(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.LayerNorm(5), torch.nn.Linear(5, 2))
        self.register_buffer('offset', torch.randn(2))

    def forward(self, x):
        return self.net(x) + self.offset


class PoolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = str(Path(self.tmp.name) / 'base.pt')
        torch.manual_seed(42)
        self.base = TinyEncoder('ViT-B-32').state_dict()
        torch.save(self.base, self.path)
        self.vector = {k: torch.randn_like(v) * .1 for k, v in self.base.items()}
        self.x = torch.randn(4, 3)

    def pool(self, factory=TinyEncoder):
        pool = TrialModelPool('ViT-B-32', self.path, encoder_factory=factory)
        self.addCleanup(pool.close)
        return pool

    def test_fresh_reference_equals_reuse_a_b_a_weights_and_outputs(self):
        calls = []
        def factory(name):
            calls.append(name)
            return TinyEncoder(name)
        pool = self.pool(factory)
        identities = []
        first_output = None
        for scale in (1.0, .25, 1.0):
            with patch('src.models.task_vectors.ImageEncoder', TinyEncoder):
                fresh = NonLinearTaskVector('ViT-B-32', vector=self.vector).apply_to(
                    self.path, scale, SimpleNamespace(device='cpu')).eval()
            with pool.acquire('cpu', self.vector, scale) as reused, torch.no_grad():
                identities.append(id(reused))
                for k, v in fresh.state_dict().items():
                    torch.testing.assert_close(reused.state_dict()[k], v, rtol=0, atol=0)
                torch.testing.assert_close(reused(self.x), fresh(self.x), rtol=0, atol=0)
                if first_output is None:
                    first_output = reused(self.x).clone()
                elif len(identities) == 3:
                    torch.testing.assert_close(first_output, reused(self.x), rtol=0, atol=0)
        self.assertEqual(len(set(identities)), 1)
        self.assertEqual(len(calls), 1)
        for k, v in torch.load(self.path, weights_only=True).items():
            torch.testing.assert_close(v, self.base[k], rtol=0, atol=0)

    def test_failed_trial_mutations_and_eval_mode_are_reset(self):
        pool = self.pool()
        with self.assertRaisesRegex(RuntimeError, 'evaluation failed'):
            with pool.acquire('cpu', self.vector) as model:
                model.train()
                with torch.no_grad():
                    for tensor in model.state_dict().values():
                        tensor.fill_(1000)
                raise RuntimeError('evaluation failed')
        zeros = {k: torch.zeros_like(v) for k, v in self.base.items()}
        with pool.acquire('cpu', zeros) as model:
            self.assertFalse(model.training)
            for k, v in model.state_dict().items():
                torch.testing.assert_close(v, self.base[k], rtol=0, atol=0)

    def test_incomplete_or_wrong_shape_vector_is_rejected(self):
        pool = self.pool()
        broken = dict(self.vector)
        broken.pop(next(iter(broken)))
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            with pool.acquire('cpu', broken):
                self.fail('Must not yield an incomplete model')
        broken = dict(self.vector)
        broken['offset'] = torch.zeros(3)
        with self.assertRaisesRegex(ValueError, 'shape mismatch'):
            with pool.acquire('cpu', broken):
                self.fail('Must not yield mismatched weights')
        with pool.acquire('cpu', self.vector):
            pass

    def test_same_device_lease_covers_evaluation(self):
        pool = self.pool()
        attempting, entered = threading.Event(), threading.Event()
        def second():
            attempting.set()
            with pool.acquire('cpu:0', self.vector, .5):
                entered.set()
        with ThreadPoolExecutor(1) as executor:
            with pool.acquire('cpu', self.vector) as first:
                before = first(self.x).detach().clone()
                future = executor.submit(second)
                self.assertTrue(attempting.wait(2))
                self.assertFalse(entered.wait(.05))
                torch.testing.assert_close(before, first(self.x), rtol=0, atol=0)
            future.result(timeout=5)
        self.assertTrue(entered.is_set())

    def test_close_rejects_new_work(self):
        pool = self.pool()
        with pool.acquire('cpu', self.vector):
            pass
        pool.close()
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            with pool.acquire('cpu', self.vector):
                self.fail('Closed pool accepted work')


if __name__ == '__main__':
    unittest.main()
