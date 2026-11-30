"""Predict the waste category for one image."""
import argparse
import json
from pathlib import Path
import numpy as np
import tensorflow as tf

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to an image")
    parser.add_argument("--model", default="./artifacts/waste_classifier.keras")
    parser.add_argument("--classes", default="./artifacts/class_names.json")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(image_path)
    model = tf.keras.models.load_model(args.model)
    class_names = json.loads(Path(args.classes).read_text())

    image = tf.keras.utils.load_img(image_path, target_size=(128, 128))
    array = tf.keras.utils.img_to_array(image)
    array = np.expand_dims(array, axis=0)
    probabilities = model.predict(array, verbose=0)[0]
    index = int(np.argmax(probabilities))

    print(f"Predicted category: {class_names[index]}")
    print(f"Model confidence: {probabilities[index] * 100:.2f}%")
    print("\nAll class scores:")
    for name, score in zip(class_names, probabilities):
        print(f"{name:10s}: {score*100:.2f}%")

if __name__ == "__main__":
    main()
