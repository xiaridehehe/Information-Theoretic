"""Evaluate a BI checkpoint, or run the interaction tests with python -m unittest."""
import unittest

import torch
import yaml

from global_resnet_contribution_clinical import ClinicalStage2
from global_resnet_contribution_clinical_lowdim_bi import LowDimClinicalBI, INTERACTION_DIMS, MODES
from train_global_resnet_contribution_clinical_lowdim_bi import CONFIG, gradient_norms, main


class BilinearTests(unittest.TestCase):
    def test_unnormalized_equation(self):
        config = dict(yaml.safe_load(CONFIG.read_text()), interaction_layer_norm=False, interaction_alpha=.4)
        model = LowDimClinicalBI(3, 512, config).eval()
        x, p = torch.randn(2, 3, 512), torch.randn(2, 3, 512)
        output = model.interact(x, p)
        q, k = model.query(p)[:, :, None], model.key(x)[:, None]
        expected = model.value(x)[:, None] + .4 * model.output_projection(q * k)
        torch.testing.assert_close(output["features"], expected)
        torch.testing.assert_close(output["rank_scores"], torch.nn.functional.cosine_similarity(q, k, dim=-1))

    def test_dimensions(self):
        cfg = yaml.safe_load(CONFIG.read_text())
        for width in INTERACTION_DIMS:
            with self.subTest(width=width):
                model = LowDimClinicalBI(3, 512, dict(cfg, interaction_dim=width))
                x = torch.randn(2, 3, 512)
                p = torch.randn(3, 512)
                out = model.interact(x, p)
                self.assertEqual(out["product"].shape, (2, 3, 3, width))
                self.assertEqual(out["values"].shape, (2, 3, 512))
                self.assertEqual(out["features"].shape, (2, 3, 3, 512))
                out["features"].sum().backward()
                self.assertGreater(model.output_projection.weight.grad.norm(), 0)

    def test_modes(self):
        torch.manual_seed(125)
        config = yaml.safe_load(CONFIG.read_text())
        shared, specific = torch.randn(4, 512), torch.randn(4, 3, 512)
        labels = torch.eye(4)[:, :3]
        base = torch.zeros_like(labels)
        for mode in MODES:
            with self.subTest(mode=mode):
                cfg = dict(config, prototype_mode=mode)
                torch.manual_seed(14)
                model = LowDimClinicalBI(3, 512, cfg)
                torch.manual_seed(14)
                control = ClinicalStage2(3, 512, cfg)
                for net in (control, model):
                    net.fit_reference(specific, labels)
                # A learned-like head exercises the classification gradient on the first test batch.
                for head in model.heads:
                    torch.nn.init.normal_(head.weight, std=.03)
                torch.manual_seed(81)
                result = model(shared, specific, base)
                torch.manual_seed(81)
                original = control(shared, specific, base)
                for key in ("mu", "sigma", "values", "scores", "clinical_loss"):
                    torch.testing.assert_close(result[key], original[key], rtol=0, atol=0)
                self.assertEqual(result["features"].shape, (4, 3, 3, 512))
                self.assertEqual(result["rank_scores"].shape, (4, 3, 3))
                self.assertLessEqual(result["rank_scores"].abs().max(), 1)
                logits = result["logits"].sum()
                grad_q, grad_score = torch.autograd.grad(logits, (model.query.weight, result["rank_scores"]),
                                                         retain_graph=True, allow_unused=True)
                self.assertGreater(grad_q.norm(), 0)
                self.assertIsNone(grad_score)
                loss, _, weights, extra = model.training_objective(shared, base, labels, result, 30)
                self.assertFalse(extra["contribution"].requires_grad)
                self.assertGreater(weights["contribution"], 0)
                model.config["lambda_contrib"] = 0
                _, _, disabled, _ = model.training_objective(shared, base, labels, result, 30)
                self.assertEqual(disabled["contribution"], 0)
                loss.backward()
                for norm in gradient_norms(model).values():
                    self.assertGreater(norm, 0)
                model.eval()
                with torch.no_grad():
                    full = model(shared, specific, base)
                    for intervention in ("shuffle_prototype", "mean_prototype", "no_interaction"):
                        model.intervention = intervention
                        changed = model(shared, specific, base)
                        if intervention == "shuffle_prototype":
                            expected = full["features"].roll(1, dims=1)
                        elif intervention == "mean_prototype":
                            expected = changed["features"][:, :1].expand_as(changed["features"])
                        else:
                            expected = full["values"][:, None].expand_as(full["features"])
                        torch.testing.assert_close(changed["features"], expected, rtol=0, atol=0)
                    model.intervention = "full"
                    model.scale = 0
                    torch.testing.assert_close(model(shared, specific, base)["features"], expected, rtol=0, atol=0)


if __name__ == "__main__":
    main(evaluate_only=True)
