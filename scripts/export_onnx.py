"""Convert models/dog_breed_model.keras -> docs/model/dog_breed.onnx (for the GitHub Pages site)."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf

model = tf.keras.models.load_model("models/dog_breed_model.keras", compile=False)
os.makedirs("docs/model", exist_ok=True)
# Keras 3 -> SavedModel -> ONNX (tf2onnx.from_keras fails on Keras 3 graphs)
model.export("outputs/saved_model")
import subprocess, sys
subprocess.run([sys.executable, "-m", "tf2onnx.convert", "--saved-model", "outputs/saved_model",
                "--opset", "17", "--output", "docs/model/dog_breed.onnx"], check=True)
print("saved", os.path.getsize("docs/model/dog_breed.onnx") // 1024, "KB")
