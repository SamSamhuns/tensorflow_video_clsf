"""Run from the project home directory: python -m unittest discover tests"""
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import tensorflow as tf

from convert_savemodel_for_inference import export_model
from utils.model_builder import build_video_clsf_model
from utils.models import BACKBONE_MODELS, PREPROCESS_FUNCS
from utils.places365 import resnet50


def build_model():
    def backbone(weights, **kwargs):  # do not download the imagenet weights
        return BACKBONE_MODELS["mobilenet_v2"](weights=None, **kwargs)

    return build_video_clsf_model("test", backbone, 2, 32, 4, 3)


class TestBuildVideoClsfModel(unittest.TestCase):
    def test_checkpoint_round_trip(self):
        """Keras 3 could not save the model, so training stopped at the first checkpoint"""
        model = build_model()
        frames = np.random.default_rng(0).random((2, 2, 32, 32, 3), dtype="float32")
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "model.keras")
            model.save(path)
            loaded = tf.keras.models.load_model(path)
        np.testing.assert_allclose(loaded.predict(frames), model.predict(frames), rtol=1e-4)

    def test_export_for_inference(self):
        """The export script had a wrong import, and accepted only models with 15 frames"""
        model = build_model()
        frames = np.random.default_rng(0).integers(0, 256, (2, 2, 32, 32, 3), dtype="uint8")
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "model.keras")
            model.save(path)
            export_model(path, tmp_dir, "mobilenet_v2")
            exported = tf.saved_model.load(os.path.join(tmp_dir, "mobilenet_v2/1/model.savedmodel"))
            output = exported.signatures["serving_default"](tf.constant(frames))["predictions"]
        expected = model.predict(PREPROCESS_FUNCS["mobilenet_v2"](frames.astype("float32")))
        np.testing.assert_allclose(output, expected, rtol=1e-4)

    def test_places365_backbone(self):
        """A model file with its output in a list, as Keras 2 writes it, stopped the model build"""
        image = tf.keras.Input((32, 32, 3))
        backbone = tf.keras.Model(image, [tf.keras.layers.GlobalAveragePooling2D()(image)])
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "model.h5")
            backbone.save(path)
            with mock.patch.object(resnet50, "MODEL_PATH", path):
                model = build_video_clsf_model("test", BACKBONE_MODELS["resnet50_places365"], 2, 32, 4, 3)
        self.assertEqual(model.output_shape, (None, 3))


if __name__ == "__main__":
    unittest.main()
