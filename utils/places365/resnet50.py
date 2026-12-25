import os.path as osp

import numpy as np
import tensorflow as tf

MODEL_PATH = osp.join(osp.dirname(__file__), "resnet50_places365.h5")


def load_resnet50_places365_model(input_shape, weights, include_top, pooling):
    """
    Returns a resnet50 tf.keras.models.Model with an input_shape of (224, 224, 3)
    README.md tells how to get the model file
    """
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    # Keras 2 files hold the output in a list, which TimeDistributed cannot use
    return tf.keras.Model(model.inputs, model.outputs[0])


def preprocess_input(image_rgb):
    image_rgb = np.array(image_rgb) / 255.
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    img_whitened_np = (image_rgb - mean) / std
    return img_whitened_np
