"""Train a simple CNN for six-class waste image classification."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import tensorflow as tf

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42

def make_model(num_classes):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(128, 128, 3)),
        tf.keras.layers.Rescaling(1./255),

        # Small random changes help the model generalize.
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.10),

        tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(128, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(num_classes, activation="softmax")
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="./data")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--output", default="./artifacts")
    args = parser.parse_args()

    data_dir = Path(args.data)
    train_dir, val_dir = data_dir / "train", data_dir / "val"
    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError("Training/validation folders missing. Run prepare_dataset.py first.")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, image_size=IMG_SIZE, batch_size=args.batch_size,
        label_mode="int", shuffle=True, seed=SEED
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir, image_size=IMG_SIZE, batch_size=args.batch_size,
        label_mode="int", shuffle=False
    )
    class_names = train_ds.class_names
    if val_ds.class_names != class_names:
        raise ValueError("Train and validation class folders do not match.")

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)

    model = make_model(len(class_names))
    model.summary()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(out / "waste_classifier.keras", monitor="val_loss",
                                           save_best_only=True)
    ]

    history = model.fit(
        train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks
    )

    # Save class order: prediction must use exactly this order.
    (out / "class_names.json").write_text(json.dumps(class_names, indent=2))

    # Save training curves.
    plt.figure()
    plt.plot(history.history["accuracy"], label="Training accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "accuracy_curve.png", dpi=150)
    plt.close()

    plt.figure()
    plt.plot(history.history["loss"], label="Training loss")
    plt.plot(history.history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "loss_curve.png", dpi=150)
    plt.close()

    print("\nTraining completed.")
    print(f"Model and files saved in: {out.resolve()}")
    print("Use evaluate.py to measure performance on the separate test set.")

if __name__ == "__main__":
    main()
