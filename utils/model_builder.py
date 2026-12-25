from tensorflow.keras.models import Model
from tensorflow.keras.layers import GRU, Dense, Input, TimeDistributed, Dropout


def build_video_clsf_model(model_name, backbone_model, MAX_FRAMES, img_size, gru_units, n_classes):
    cnn = backbone_model(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(img_size, img_size, 3))

    input_layer = Input((MAX_FRAMES, img_size, img_size, 3))
    model = TimeDistributed(cnn)(input_layer)
    model = GRU(gru_units)(model)
    model = Dense(gru_units // 2, activation="relu")(model)
    model = Dropout(0.2)(model)
    # import to set final dtype to float32 when using mixed_float16
    output = Dense(n_classes, activation="softmax",
                   dtype="float32")(model)

    model._name = model_name
    return Model([input_layer], output)
