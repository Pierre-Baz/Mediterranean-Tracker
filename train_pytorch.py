"""Train a new dish classifier on frozen Torchvision MobileNetV2 features."""

from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from recognition_data import (
    BATCH_SIZE,
    arguments,
    load_dataset,
    print_batch_predictions,
    read_labels,
    save_run,
    show_prediction,
)


WEIGHTS = MobileNet_V2_Weights.IMAGENET1K_V1
MODEL_FILE = "mobilenet_v2.pt"


def load_photo(filename, transform):
    with Image.open(filename) as image:
        return transform(image.convert("RGB"))


class FoodPhotos(Dataset):
    def __init__(self, examples):
        self.examples = examples
        self.transform = WEIGHTS.transforms()

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        filename, label = self.examples[index]
        return load_photo(filename, self.transform), label


def build_model(class_count, weights):
    model = mobilenet_v2(weights=weights)
    model.features.requires_grad_(False)
    model.classifier = nn.Linear(model.last_channel, class_count)
    return model.eval()


def extract_features(model, examples):
    feature_batches = []
    label_batches = []
    loader = DataLoader(FoodPhotos(examples), batch_size=BATCH_SIZE)

    with torch.no_grad():
        for images, labels in loader:
            feature_maps = model.features(images)
            # Average each map down to one number. Together they describe one photo.
            feature_batches.append(feature_maps.mean(dim=(2, 3)))
            label_batches.append(labels)

    return TensorDataset(torch.cat(feature_batches), torch.cat(label_batches))


def train_classifier(classifier, training, validation, args):
    generator = torch.Generator().manual_seed(args.seed)
    train_batches = DataLoader(training, batch_size=BATCH_SIZE, shuffle=True, generator=generator)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(classifier.parameters(), lr=0.001)
    validation_features, validation_labels = validation.tensors

    history = []
    best_validation_loss = float("inf")
    best_weights = None

    for epoch in range(1, args.epochs + 1):
        classifier.train()
        train_loss = 0.0
        train_correct = 0
        for features, labels in train_batches:
            optimizer.zero_grad()
            logits = classifier(features)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(labels)
            train_correct += (logits.argmax(dim=1) == labels).sum().item()

        classifier.eval()
        with torch.no_grad():
            validation_logits = classifier(validation_features)
            val_loss = loss_function(validation_logits, validation_labels).item()
            correct = validation_logits.argmax(dim=1) == validation_labels
            val_accuracy = correct.float().mean().item()

        if val_loss < best_validation_loss:
            best_validation_loss = val_loss
            # Save a copy so the next epoch can't change our best weights.
            best_weights = {name: tensor.clone() for name, tensor in classifier.state_dict().items()}

        history.append({
            "epoch": epoch,
            "loss": train_loss / len(training),
            "accuracy": train_correct / len(training),
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        })
        print(
            f"Epoch {epoch}/{args.epochs} | val loss {val_loss:.4f} "
            f"| val accuracy {val_accuracy:.1%}"
        )

    if best_weights is None:
        raise ValueError("Training did not produce a checkpoint with finite validation loss.")
    classifier.load_state_dict(best_weights)
    return history


def load_checkpoint(path, label_count):
    model = build_model(label_count, weights=None)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


def predict_photo(model, labels, filename):
    # Angelo, issue #1 is the top-three option for this command. The batch code already ranks the guesses.
    photo = load_photo(filename, WEIGHTS.transforms())
    show_prediction(filename, labels, probabilities(model, photo))


def probabilities(model, photo):
    with torch.no_grad():
        return model(photo.unsqueeze(0))[0].softmax(dim=0).tolist()


def phone_tensor(transform, filename):
    with Image.open(filename) as image:
        return transform(ImageOps.exif_transpose(image).convert("RGB"))


def phone_probabilities(model, transform, filename):
    return probabilities(model, phone_tensor(transform, filename))


def main():
    args = arguments("pytorch")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    checkpoint = args.output_dir / MODEL_FILE

    if args.predict or args.predict_batch:
        labels = read_labels(args.output_dir)
        model = load_checkpoint(checkpoint, len(labels))
        if args.predict_batch:
            transform = WEIGHTS.transforms()
            print_batch_predictions(
                labels,
                lambda filename: phone_probabilities(model, transform, filename),
            )
        else:
            predict_photo(model, labels, args.predict)
        return

    labels, splits = load_dataset(args.manifest)
    print(f"PyTorch {torch.__version__} on CPU. Dishes: {', '.join(labels)}")
    model = build_model(len(labels), weights=WEIGHTS)
    print("Extracting training and validation features")
    # The feature layers are frozen, so we can reuse their output every epoch.
    training = extract_features(model, splits["train"])
    validation = extract_features(model, splits["validation"])
    history = train_classifier(model.classifier, training, validation, args)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint)
    model = load_checkpoint(checkpoint, len(labels))
    predict_photo(model, labels, Path(splits["validation"][0][0]))

    predictions = None
    if not args.smoke_test:
        print("Evaluating the selected checkpoint on the test split")
        test_batches = DataLoader(FoodPhotos(splits["test"]), batch_size=BATCH_SIZE)
        predictions = []
        with torch.no_grad():
            for images, _ in test_batches:
                predictions.extend(model(images).argmax(dim=1).tolist())
    save_run(args, "PyTorch", torch.__version__, WEIGHTS.name, labels, splits, history, predictions)


if __name__ == "__main__":
    main()
