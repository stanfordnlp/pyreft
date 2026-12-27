import unittest

import torch

from pyreft.dataset import ReftClassificationDataset, ReftRawDataset


class Tokenizer:
    eos_token = "!"
    pad_token_id = 0
    model_max_length = 32

    def __call__(self, text, **kwargs):
        return {"input_ids": torch.arange(1, len(text) + 1).unsqueeze(0)}


class TestSubspaces(unittest.TestCase):
    def test_one_subspace_per_intervention(self):
        data = [{"instruction": "abcdefgh", "output": "xyz", "subspaces": [0, 2]}]
        for cls in (ReftClassificationDataset, ReftRawDataset):
            for shared, count in ((True, 1), (True, 12), (False, 4)):
                with self.subTest(dataset=cls.__name__, shared=shared, count=count):
                    sample = cls(
                        task="test",
                        data_path=None,
                        tokenizer=Tokenizer(),
                        dataset=data,
                        input_field="instruction",
                        label_field="output",
                        num_interventions=count,
                        position="f3+l3",
                        share_weights=shared,
                    )[0]
                    self.assertEqual(len(sample["intervention_locations"]), count)
                    self.assertEqual(sample["subspaces"], [[0, 2]] * count)
