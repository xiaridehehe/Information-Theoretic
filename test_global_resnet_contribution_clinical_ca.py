"""Evaluate a clinical CA checkpoint. Run tensor checks with python -m unittest on this module."""
import unittest

import torch
import yaml

from global_resnet_contribution_clinical import ClinicalStage2
from global_resnet_contribution_clinical_ca import ClinicalCA, MODES
from train_global_resnet_contribution_clinical_ca import CONFIG, main


class ClinicalAttentionTest(unittest.TestCase):
    def test_four_modes(self):
        config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        torch.manual_seed(19)
        shared = torch.randn(4, 512)
        specific = torch.randn(4, 3, 512)
        labels = torch.eye(4)[:, :3]
        base = torch.zeros_like(labels)
        for mode in MODES:
            with self.subTest(mode=mode):
                config["prototype_mode"] = mode
                torch.manual_seed(42)
                model = ClinicalCA(3, 512, config)
                torch.manual_seed(42)
                control = ClinicalStage2(3, 512, config)
                for network in (model, control):
                    network.fit_reference(specific, labels)
                # E5 starts its linear heads at zero. Use trained-like heads to
                # exercise both classification gradients and non-tied coalitions.
                for head in model.heads:
                    torch.nn.init.normal_(head.weight, std=.05)
                torch.manual_seed(23)
                result = model(shared, specific, base)
                torch.manual_seed(23)
                original = control(shared, specific, base)
                for key in ("mu", "sigma", "scores", "clinical_loss", "values"):
                    torch.testing.assert_close(result[key], original[key], atol=0, rtol=0)
                torch.testing.assert_close(model.tokenize(specific).mean(-2), specific)
                self.assertEqual(result["attention"].shape, (4, 3, 3, 8))
                self.assertEqual(result["attended"].shape, (4, 3, 3, 512))
                matches = result["rank_scores"]
                torch.testing.assert_close(result["attention"].sum(-1), torch.ones_like(matches))
                self.assertIsNone(torch.autograd.grad(result["logits"].sum(), matches, allow_unused=True)[0])
                loss, raw, _, extra = model.training_objective(shared, base, labels, result, 30)
                self.assertFalse(extra["contribution"].requires_grad)
                gradient = torch.autograd.grad(raw["contribution"], matches, retain_graph=True)[0]
                self.assertGreater(gradient.abs().sum().item(), 0)
                loss.backward()
                for layer in (model.query, model.key, model.value, *model.token_maps):
                    self.assertGreater(layer.weight.grad.norm().item(), 0)
                with torch.no_grad():
                    model.eval()
                    model.query.weight.zero_()
                    model.query.bias.zero_()
                    result = model(shared, specific, base)
                    torch.testing.assert_close(result["attention"], torch.full_like(result["attention"], 1 / 8))
                    expected = model.value(specific)[:, None].expand_as(result["attended"])
                    torch.testing.assert_close(result["attended"], expected, atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    main(evaluate_only=True)
