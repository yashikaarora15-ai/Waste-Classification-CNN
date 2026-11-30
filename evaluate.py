"""Evaluate the saved model on the held-out test set."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="./data")
    parser.add_argument("--model", default="./artifacts/waste_classifier.keras")
    parser.add_argument("--output", default="./artifacts")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    model_path = Path(args.model)
    names_path = out / "class_names.json"
    test_dir = Path(args.data) / "test"
    if not model_path.exists() or not names_path.exists() or not test_dir.exists():
        raise FileNotFoundError("Model, class_names.json or test folder missing. Train and prepare data first.")

    class_names = json.loads(names_path.read_text())
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir, image_size=(128, 128), batch_size=args.batch_size,
        label_mode="int", shuffle=False
    )
    if test_ds.class_names != class_names:
        raise ValueError("Test folder class order differs from training class order.")

    model = tf.keras.models.load_model(model_path)
    loss, accuracy = model.evaluate(test_ds, verbose=1)
    y_true = np.concatenate([labels.numpy() for _, labels in test_ds])
    probabilities = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)

    report = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
    print(f"\nTest loss: {loss:.4f}")
    print(f"Test accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print("\nClassification report:\n", report)

    (out / "classification_report.txt").write_text(
        f"Test loss: {loss:.4f}\nTest accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)\n\n{report}"
    )

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(8, 8))
    disp.plot(ax=ax, xticks_rotation=45, colorbar=False)
    plt.title("Waste Classification Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print(f"\nEvaluation files saved in: {out.resolve()}")

if __name__ == "__main__":
    main()
