import unittest
from pathlib import Path

import torch
import yaml

from stage2 import Stage2Model, fit_anchors, stage2_losses
from stage2_v2 import RelationStage2Model, positive_phi, prototype_discrimination, relation_stage2_losses


class Stage2RelationTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.config = yaml.safe_load(Path(__file__).with_name("stage2.yaml").read_text())
        self.config.update(patient_evidence_enabled=True, prototype_discrimination_enabled=True)
        self.labels = torch.tensor([[1., 1., 0., 1.], [0., 0., 1., 1.],
                                    [1., 1., 0., 1.], [0., 0., 1., 1.]])
        self.shared = torch.randn(4, 7)
        self.specific = torch.randn(4, 3, 5)
        self.base = torch.randn(4, 4, requires_grad=True)

    def model(self, **overrides):
        model = RelationStage2Model(4, 7, 5, config={**self.config, **overrides}, gate_mode="cosine")
        model.global_relation.copy_(positive_phi(self.labels))
        fit_anchors(model, self.shared, self.labels, self.config["ridge_gamma"])
        return model

    def test_variants_and_gradients(self):
        expected = torch.zeros(4, 4)
        expected[0, 1] = expected[1, 0] = 1
        torch.testing.assert_close(positive_phi(self.labels), expected.double())
        for dynamic, discrimination in ((False, False), (True, False), (True, True)):
            with self.subTest(dynamic=dynamic, discrimination=discrimination):
                model = self.model(patient_evidence_enabled=dynamic,
                                   prototype_discrimination_enabled=discrimination)
                output = model(self.shared, self.specific, self.base)
                self.assertEqual(output["mu"].shape, (4, 7))
                self.assertEqual(output["dynamic_mu"].shape, (4, 4, 7))
                self.assertEqual(output["gates"].shape, (4, 4, 3))
                self.assertTrue((output["dynamic_sigma"] > 0).all())
                self.assertTrue((output["relation"].sum(-1) <= 1).all())
                expected = 0.5 * self.base[:, 1].sigmoid() if dynamic else torch.full((4,), 0.5)
                torch.testing.assert_close(output["relation"][:, 0, 1], expected)
                self.assertIsNone(torch.autograd.grad(output["relation"].sum(), self.base,
                                                      allow_unused=True, retain_graph=True)[0])
                loss, raw, *_ = relation_stage2_losses(model, output, self.labels, self.base, model.config)
                if not discrimination:
                    self.assertEqual(raw["prototype_discrimination"].item(), 0)
                self.assertTrue(loss.isfinite())
                loss.backward()
                self.assertTrue(all(p.grad.isfinite().all() for p in model.parameters()))
                self.assertGreater(model.relation_logits.grad.abs().sum().item(), 0)
                model.eval()
                with torch.no_grad():
                    first = model(self.shared, self.specific, self.base)
                    second = model(self.shared, self.specific, self.base)
                    self.assertTrue(torch.equal(first["scores"], second["scores"]))

    def test_zero_semantics_and_degenerate_anchors(self):
        model = self.model(detach_patient_evidence=False)
        output = model(self.shared, self.specific, self.base)
        self.assertGreater(torch.autograd.grad(output["relation"].sum(), self.base)[0].abs().sum().item(), 0)
        model.global_relation.zero_()
        output = model(self.shared, self.specific, self.base)
        for key in ("mu", "sigma"):
            self.assertTrue(torch.equal(output["dynamic_" + key], output[key].expand(4, -1, -1)))
        for classes in (1, 6):
            self.assertEqual(positive_phi(torch.ones(3, classes)).count_nonzero().item(), 0)
            loss = prototype_discrimination(torch.zeros(3, classes, 7),
                                            torch.zeros(classes, 7), 0.2, 1e-8)
            self.assertEqual(loss.item(), 0)
        anchors = torch.eye(2)
        means = anchors.flip(0)[None]
        torch.testing.assert_close(prototype_discrimination(means, anchors, 0.2, 1e-8),
                                   torch.tensor(1.1))

    def test_disabled_matches_v1(self):
        old = Stage2Model(4, 7, 5, gate_mode="cosine")
        new = self.model(relation_enabled=False, prototype_discrimination_enabled=False, lambda_base=0)
        new.load_state_dict({**new.state_dict(), **old.state_dict()})
        for training in (True, False):
            old.train(training)
            new.train(training)
            torch.manual_seed(7)
            expected = old(self.shared, self.specific, self.base)
            torch.manual_seed(7)
            actual = new(self.shared, self.specific, self.base)
            for key in expected:
                self.assertTrue(torch.equal(expected[key], actual[key]), key)
            v1_loss = stage2_losses(old, expected, self.labels, self.config)[0]
            v2_loss = relation_stage2_losses(new, actual, self.labels, self.base, new.config)[0]
            self.assertTrue(torch.equal(v1_loss, v2_loss))

    def test_shared_concat_classifier(self):
        model = RelationStage2Model(4, 7, 5, config=self.config, gate_mode="cosine",
                                    classification="shared_concat")
        model.global_relation.copy_(positive_phi(self.labels))
        fit_anchors(model, self.shared, self.labels, self.config["ridge_gamma"])
        output = model(self.shared, self.specific, self.base)
        self.assertEqual(model.heads[0].in_features, 28)
        # Zero-initialized heads expose any accidental base-logit addition.
        self.assertEqual(output["logits"].count_nonzero().item(), 0)
        loss, *_ = relation_stage2_losses(model, output, self.labels, self.base, self.config)
        loss.backward()
        self.assertTrue(model.heads[0].weight.grad.isfinite().all())
        self.assertGreater(self.base.grad.abs().sum().item(), 0)
