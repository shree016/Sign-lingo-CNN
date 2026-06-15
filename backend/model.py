# backend/model.py

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

IMG_SIZE = 64   # CNN input resolution (height = width in pixels)


def build_cnn_model(num_classes: int, img_size: int = IMG_SIZE) -> keras.Model:
    """
    4-block CNN for ASL sign classification.

    Accepts images in [0, 255] — the Rescaling layer handles normalisation
    internally, so callers never need to divide by 255 manually.

    Architecture:
        Rescaling → Conv(32)×2 → Pool → Conv(64)×2 → Pool
        → Conv(128)×2 → Pool → Conv(256) → Pool
        → GlobalAvgPool → Dense(512) → Dense(num_classes)
    """
    model = keras.Sequential([
        layers.Input(shape=(img_size, img_size, 3)),
        layers.Rescaling(1. / 255),           # [0, 255] → [0, 1]

        # Block 1  64×64 → 32×32
        layers.Conv2D(32, 3, padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(32, 3, padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),

        # Block 2  32×32 → 16×16
        layers.Conv2D(64, 3, padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(64, 3, padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),

        # Block 3  16×16 → 8×8
        layers.Conv2D(128, 3, padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(128, 3, padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),

        # Block 4  8×8 → 4×4
        layers.Conv2D(256, 3, padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),

        # Classifier head
        layers.GlobalAveragePooling2D(),
        layers.Dense(512, use_bias=False),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax'),

    ], name="sign_lingo_cnn")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def build_mobilenet_model(num_classes: int, img_size: int = 96) -> keras.Model:
    """
    MobileNetV2 transfer learning — achieves ~99%+ on this dataset.
    The base is frozen for initial training; unfreeze for fine-tuning:

        model.layers[3].trainable = True
        model.compile(optimizer=Adam(1e-5), ...)
        model.fit(...)

    Note: MobileNetV2.preprocess_input expects [0, 255] and converts
    internally to [-1, 1], so pass raw pixel values here too.
    """
    base = keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights='imagenet'
    )
    base.trainable = False

    inputs  = keras.Input(shape=(img_size, img_size, 3), name="image_input")
    x       = keras.applications.mobilenet_v2.preprocess_input(inputs)
    x       = base(x, training=False)
    x       = layers.GlobalAveragePooling2D()(x)
    x       = layers.Dense(256, activation='relu')(x)
    x       = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = keras.Model(inputs, outputs, name="sign_lingo_mobilenet")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


if __name__ == "__main__":
    m = build_cnn_model(num_classes=27)
    m.summary()
