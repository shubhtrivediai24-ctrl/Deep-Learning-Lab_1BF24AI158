"""
Generate Grad-CAM separately for an already-trained MobileNetV2 CIFAR-10 model.

Run this from the same project folder where outputs/mobilenet_finetuned.keras
was saved:
    python gradcam_only.py

This avoids retraining the CNNs after a Grad-CAM visualization error.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

OUTPUT_DIR = Path("outputs")
MODEL_PATH = OUTPUT_DIR / "mobilenet_finetuned.keras"
SEED = 42
TEST_LIMIT = 2000

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {MODEL_PATH}. Run the main training program first "
            "and confirm that mobilenet_finetuned.keras was saved."
        )

    print("Loading the already-trained MobileNetV2 model...")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    # Find the nested MobileNetV2 backbone in the outer Functional model.
    backbone = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and "mobilenetv2" in layer.name.lower():
            backbone = layer
            break

    if backbone is None:
        candidates = [
            layer.name for layer in model.layers
            if isinstance(layer, tf.keras.Model)
        ]
        raise RuntimeError(
            "Could not identify the nested MobileNetV2 backbone. "
            f"Nested models found: {candidates}"
        )

    # Find the outer classification-head layers by type.
    gap_layer = next(
        (layer for layer in model.layers
         if isinstance(layer, tf.keras.layers.GlobalAveragePooling2D)),
        None
    )
    dropout_layer = next(
        (layer for layer in model.layers
         if isinstance(layer, tf.keras.layers.Dropout)),
        None
    )
    dense_layers = [
        layer for layer in model.layers
        if isinstance(layer, tf.keras.layers.Dense)
    ]

    if gap_layer is None or not dense_layers:
        raise RuntimeError("Could not identify the classifier head layers.")

    classifier_layer = dense_layers[-1]

    # Recreate the outer model's preprocessing explicitly.
    resize_layer = model.get_layer("resize_for_mobilenet")
    preprocess_layer = model.get_layer("mobilenet_preprocess")

    # Use the exact same deterministic CIFAR-10 test subset selection.
    (_, _), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    rng = np.random.default_rng(SEED)
    test_indices = rng.choice(
        len(x_test), size=min(TEST_LIMIT, len(x_test)), replace=False
    )
    x_test = x_test[test_indices].astype("float32") / 255.0
    y_test = y_test[test_indices].reshape(-1)

    image = x_test[0]
    true_label = int(y_test[0])
    input_tensor = tf.convert_to_tensor(image[np.newaxis, ...])

    # Gradients are computed through the backbone and classifier head in
    # one connected eager-mode computation, avoiding the disconnected
    # nested Functional graph that caused the original exception.
    with tf.GradientTape() as tape:
        resized = resize_layer(input_tensor)
        preprocessed = preprocess_layer(resized)

        conv_outputs = backbone(preprocessed, training=False)
        tape.watch(conv_outputs)

        pooled = gap_layer(conv_outputs)
        if dropout_layer is not None:
            pooled = dropout_layer(pooled, training=False)

        predictions = classifier_layer(pooled)
        predicted_class = tf.argmax(predictions[0])
        class_score = predictions[:, predicted_class]

    gradients = tape.gradient(class_score, conv_outputs)

    if gradients is None:
        raise RuntimeError(
            "Grad-CAM gradients are None. Check that the loaded model "
            "contains the expected MobileNetV2 classification head."
        )

    # Grad-CAM: average gradients spatially to obtain channel weights.
    channel_weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
    feature_maps = conv_outputs[0]

    heatmap = tf.reduce_sum(
        feature_maps * channel_weights[tf.newaxis, tf.newaxis, :],
        axis=-1
    )
    heatmap = tf.maximum(heatmap, 0.0)
    max_value = tf.reduce_max(heatmap)
    heatmap = tf.where(
        max_value > 0,
        heatmap / (max_value + 1e-8),
        heatmap
    )

    heatmap = tf.image.resize(
        heatmap[..., tf.newaxis], (32, 32)
    ).numpy().squeeze()

    predicted_label = int(predicted_class.numpy())
    confidence = float(tf.reduce_max(predictions).numpy())

    # Save original image, heatmap, and overlay.
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(image)
    plt.title(f"Original\nTrue: {CLASS_NAMES[true_label]}")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(heatmap, cmap="jet", vmin=0, vmax=1)
    plt.title("Grad-CAM heatmap")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(image)
    plt.imshow(heatmap, cmap="jet", alpha=0.40, vmin=0, vmax=1)
    plt.title(
        f"Prediction: {CLASS_NAMES[predicted_label]}\n"
        f"Confidence: {confidence:.2%}"
    )
    plt.axis("off")

    plt.tight_layout()
    output_path = OUTPUT_DIR / "gradcam.png"
    plt.savefig(output_path, dpi=150)
    plt.close()

    print("\nGrad-CAM generated successfully.")
    print("True class:", CLASS_NAMES[true_label])
    print("Predicted class:", CLASS_NAMES[predicted_label])
    print(f"Confidence: {confidence:.2%}")
    print("Saved to:", output_path.resolve())


if __name__ == "__main__":
    main()
