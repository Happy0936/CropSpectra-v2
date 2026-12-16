"""Convert the trained Keras model into the files the web app loads.

    pip install tensorflow==2.13.0 scikit-learn
    python tools/convert_to_tflite.py

Writes:
  crop_disease_model.tflite  - one model with two outputs: the class
                               probabilities and the MobileNetV2 feature vector
  train_features.npy         - (only if train_features.pkl exists) the training
                               images' feature vectors, normalised to length 1,
                               stored as float16

Run this again whenever crop_disease_model.h5 is retrained. The classifier's
MobileNetV2 base must stay frozen (ImageNet weights) for the feature vectors
to match train_features.
"""
import os
import pickle

import numpy as np
import tensorflow as tf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model = tf.keras.models.load_model(os.path.join(ROOT, "crop_disease_model.h5"))
pooling = next(l for l in model.layers if isinstance(l, tf.keras.layers.GlobalAveragePooling2D))
both = tf.keras.Model(model.inputs, [model.output, pooling.output])

converter = tf.lite.TFLiteConverter.from_keras_model(both)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]  # float16 weights: half the size, same answers
tflite = converter.convert()
with open(os.path.join(ROOT, "crop_disease_model.tflite"), "wb") as f:
    f.write(tflite)
print(f"crop_disease_model.tflite: {len(tflite) / 1e6:.1f} MB")

pkl = os.path.join(ROOT, "train_features.pkl")
if os.path.exists(pkl):
    with open(pkl, "rb") as f:
        feats = np.asarray(pickle.load(f), dtype=np.float32)
    feats /= np.linalg.norm(feats, axis=1, keepdims=True)
    np.save(os.path.join(ROOT, "train_features.npy"), feats.astype(np.float16))
    print(f"train_features.npy: {feats.shape[0]} vectors")
