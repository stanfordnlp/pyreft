import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from transformers.modeling_outputs import CausalLMOutputWithPast, SequenceClassifierOutput

from pyreft import ReftTrainerForCausalLM, ReftTrainerForSequenceClassification


class TestTrainerLoss(unittest.TestCase):
    def setUp(self):
        self.inputs = {
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.ones(1, 2),
            "labels": torch.tensor([[1, 2]]),
        }

    def test_causal_lm_evaluation_returns_loss_and_outputs(self):
        trainer = object.__new__(ReftTrainerForCausalLM)
        base = CausalLMOutputWithPast(loss=torch.tensor(1.0))
        counterfactual = CausalLMOutputWithPast(loss=torch.tensor(2.0))
        for intervention in (counterfactual, None):
            with self.subTest(intervention=intervention is not None):
                model = Mock(return_value=(base, intervention))
                expected = base if intervention is None else intervention
                loss, output = trainer.compute_loss(model, self.inputs, return_outputs=True)
                self.assertIs(output, expected)
                self.assertIs(loss, expected.loss)
                self.assertIs(trainer.compute_loss(model, self.inputs), loss)

    def test_classifier_accepts_trainer_batch_item_count(self):
        trainer = object.__new__(ReftTrainerForSequenceClassification)
        output = SequenceClassifierOutput(logits=torch.tensor([[0.0, 1.0]]))
        model = Mock(return_value=(None, output))
        model.model = SimpleNamespace(config=SimpleNamespace(problem_type=None), num_labels=2)
        trainer.model = model
        self.inputs["labels"] = torch.tensor([1])
        loss = trainer.compute_loss(model, self.inputs, num_items_in_batch=1)
        expected = torch.nn.functional.cross_entropy(output.logits, self.inputs["labels"])
        torch.testing.assert_close(loss, expected)
