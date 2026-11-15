"""Train a new dish classifier on frozen TensorFlow MobileNetV2 features."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf

from recognition_data import (
    BATCH_SIZE, arguments, load_dataset, print_batch_predictions, read_labels, save_run, show_prediction,
)


IMAGE_SIZE = (224, 224)
MODEL_FILE = "mobilenet_v2.keras"


def load_photo(filename):
    image = tf.io.decode_jpeg(tf.io.read_file(filename), channels=3)
    return prepare_photo(image)


def prepare_photo(image):
    image = tf.image.resize(image, IMAGE_SIZE, antialias=True)
    return tf.keras.applications.mobilenet_v2.preprocess_input(image)


def batches(examples):
    filenames = [filename for filename, _ in examples]
    images = tf.data.Dataset.from_tensor_slices(filenames)
    return images.map(load_photo, num_parallel_calls=2).batch(BATCH_SIZE).prefetch(1)


def extract_features(encoder, examples):
    features = encoder.predict(batches(examples), verbose=0)
    return features, np.array([label for _, label in examples], dtype=np.int32)


def build_models(class_count):
    base = tf.keras.applications.MobileNetV2(
        weights="imagenet", include_top=False, input_shape=(*IMAGE_SIZE, 3), pooling="avg",
    )
    base.trainable = False
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    encoder = tf.keras.Model(inputs, base(inputs, training=False))
    classifier = tf.keras.Sequential([
        tf.keras.Input(shape=(encoder.output_shape[-1],)),
        tf.keras.layers.Dense(class_count),
    ])
    return encoder, classifier


def train_classifier(classifier, training, validation, epochs):
    classifier.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    best = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=epochs, restore_best_weights=True,
    )
    history = classifier.fit(
        *training, validation_data=validation, batch_size=BATCH_SIZE,
        epochs=epochs, callbacks=[best], verbose=2,
    ).history
    return [
        {"epoch": index + 1, **{metric: float(values[index]) for metric, values in history.items()}}
        for index in range(len(history["loss"]))
    ]


def predict_photo(model, labels, filename):
    image = load_photo(str(filename.resolve()))
    logits = model(image[None, ...], training=False)[0]
    show_prediction(filename, labels, tf.nn.softmax(logits).numpy())


def phone_probabilities(model, filename):
    with Image.open(filename) as image:
        pixels = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    image = prepare_photo(pixels)
    logits = model(image[None, ...], training=False)[0]
    return tf.nn.softmax(logits).numpy()


def main():
    args = arguments("tensorflow")
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(args.seed)
    checkpoint = args.output_dir / MODEL_FILE

    if args.predict or args.predict_batch:
        model = tf.keras.models.load_model(checkpoint, compile=False)
        labels = read_labels(args.output_dir)
        if args.predict_batch:
            print_batch_predictions(labels, lambda filename: phone_probabilities(model, filename))
        else:
            predict_photo(model, labels, args.predict)
        return

    labels, splits = load_dataset(args.manifest)
    print(f"TensorFlow {tf.__version__} on CPU. Dishes: {', '.join(labels)}")
    encoder, classifier = build_models(len(labels))
    print("Extracting training and validation features")
    training = extract_features(encoder, splits["train"])
    validation = extract_features(encoder, splits["validation"])
    history = train_classifier(classifier, training, validation, args.epochs)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    model = tf.keras.Model(inputs, classifier(encoder(inputs, training=False)))
    model.save(checkpoint)
    model = tf.keras.models.load_model(checkpoint, compile=False)
    predict_photo(model, labels, Path(splits["validation"][0][0]))

    predictions = None
    if not args.smoke_test:
        print("Evaluating the selected checkpoint on the test split")
        logits = model.predict(batches(splits["test"]), verbose=0)
        predictions = np.argmax(logits, axis=1).tolist()
    save_run(
        args, "TensorFlow", tf.__version__, "Keras MobileNetV2 ImageNet", labels, splits, history, predictions,
    )


if __name__ == "__main__":
    main()
