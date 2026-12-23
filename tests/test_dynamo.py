import gc
import unittest
import weakref

import torch
from k200.dynamo import compile_inference
from tests.test_graph_ops import RefDevice
from tests.compat_torch import models


class Dynamo(unittest.TestCase):
    @torch.no_grad()
    def test_plan_lifetime(self):
        m=torch.nn.Linear(10,6).eval()
        d=RefDevice()
        run=compile_inference(m,d)
        for rows in (2,3,2):
            x=torch.randn(rows,10)
            torch.testing.assert_close(run(x),m(x))
        self.assertEqual(run.backend.compilations,2)
        ref=weakref.ref(run.backend.active[1])
        run.close()
        gc.collect()
        self.assertIsNone(ref())
        with self.assertRaisesRegex(ValueError,'closed'):
            run(x)
        run=compile_inference(m,d)
        run(x)
        ref=weakref.ref(run.backend)
        del run
        gc.collect()
        self.assertIsNone(ref())

    @torch.no_grad()
    def test_independent_models(self):
        for _ in range(4):
            m=torch.nn.Sequential(torch.nn.Linear(4,16),torch.nn.ReLU()).eval()
            run=compile_inference(m,RefDevice())
            for rows in (2,3,4):
                x=torch.randn(rows,4)
                torch.testing.assert_close(run(x),m(x))
            run.close()

    @torch.no_grad()
    def test_compile(self):
        for name in ('decoder','causal','masked','cnn','mixed','resnet18','mobilenet_v2'):
            with self.subTest(name=name):
                model,b=models(name)
                run=compile_inference(model.eval(),RefDevice())
                x=b[0]
                for _ in range(2):
                    torch.testing.assert_close(run(*x),model(*x),atol=1e-5,rtol=1e-4)
                self.assertEqual(run.backend.runs,2)
                self.assertEqual(run.backend.compilations,1)
                if name=='cnn':
                    self.assertEqual(run.backend.receipt['folded_batchnorm'],2)

    @torch.no_grad()
    def test_changed_weights(self):
        m,b=models('cnn')
        run=compile_inference(m.eval(),RefDevice())
        run(*b[0])
        m[0].weight.zero_()
        with self.assertRaisesRegex(ValueError,'changed'):
            run(*b[0])
