"""Check the explanation with small inputs whose answers we know."""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from grad_cam import explain_photo, grad_cam


class GradCamTests(unittest.TestCase):
    def test_different_classes_highlight_opposite_corners(self):
        features = torch.tensor([[[[2., 0.], [0., 1.]], [[0., 0.], [0., 2.]]]])
        classifier = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            classifier.weight.copy_(torch.tensor([[1., -1.], [-1., 1.]]))
        first = grad_cam(features, classifier, 0, (2, 2))
        second = grad_cam(features, classifier, 1, (2, 2))
        torch.testing.assert_close(first, torch.tensor([[1., 0.], [0., 0.]]))
        torch.testing.assert_close(second, torch.tensor([[0., 0.], [0., 1.]]))
        self.assertIsNone(classifier.weight.grad)

    def test_no_positive_evidence_and_unchanged_scores(self):
        model = SimpleNamespace(features=nn.Identity(), classifier=nn.Linear(3, 3))
        with torch.no_grad():
            model.classifier.weight.fill_(-1)
            model.classifier.bias.copy_(torch.tensor([0., 2., 1.]))
        transform = SimpleNamespace(mean=[0.] * 3, std=[1.] * 3)
        result = explain_photo(model, ["a", "b", "c"], torch.ones(3, 4, 4), transform)
        guesses = result["guesses"]
        self.assertEqual([g["dish"] for g in guesses], ["b", "c", "a"])
        self.assertTrue(all(g["overlay"] is None for g in guesses))
        self.assertAlmostEqual(guesses[0]["score"], torch.softmax(model.classifier.bias, 0)[1].item())
