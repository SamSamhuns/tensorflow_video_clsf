"""Run from the project home directory: python -m unittest discover tests"""
import os
import tempfile
import unittest

import numpy as np
import tensorflow as tf

from utils.model_builder import build_video_clsf_model
from utils.models import BACKBONE_MODELS


class TestBuildVideoClsfModel(unittest.TestCase):
    def test_checkpoint_round_trip(self):
        """Keras 3 could not save the model, so training stopped at the first checkpoint"""
        def backbone(weights, **kwargs):  # do not download the imagenet weights
            return BACKBONE_MODELS["mobilenet_v2"](weights=None, **kwargs)

        model = build_video_clsf_model("test", backbone, 2, 32, 4, 3)
        frames = np.random.default_rng(0).random((2, 2, 32, 32, 3), dtype="float32")
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "model.keras")
            model.save(path)
            loaded = tf.keras.models.load_model(path)
        np.testing.assert_allclose(loaded.predict(frames), model.predict(frames), rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
