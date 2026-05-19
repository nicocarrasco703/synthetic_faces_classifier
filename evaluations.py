import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os
import random
from sklearn.metrics import confusion_matrix, classification_report, f1_score
import seaborn as sns


def evaluate_predictions(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device).float()
            outputs = model(images).squeeze(1)
            preds = torch.where(outputs >= 0, 1, -1)
            true_labels = torch.where(labels >= 0.5, 1, -1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(true_labels.cpu().numpy())

    f1_macro = f1_score(all_labels, all_preds, average="macro")
    return np.array(all_preds), np.array(all_labels), f1_macro

    
def predict_single_image(model, image_path, transform, device):
    model.eval()
    image = Image.open(image_path).convert("RGB")
    img_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img_tensor).squeeze().item()  # logit (float)
        pred = 1 if output >= 0 else -1

    class_names = {-1: "Synthetic", 1: "Real"}
    prediction = class_names[pred]
    print(f"\nPrediction: {prediction} (logit = {output:.4f})")

    plt.imshow(image)
    plt.title(f"Prediction: {prediction}")
    plt.axis("off")
    plt.show()

    return prediction


def get_random_image_path(directory):

    all_files = os.listdir(directory)

    ext = ('.jpg', '.jpeg')
    image_files = [f for f in all_files if f.lower().endswith(ext)]

    if not image_files:
        raise FileNotFoundError(f"No se encontraron imágenes en el directorio: {directory}")

    random_filename = random.choice(image_files)
    random_path = os.path.join(directory, random_filename)

    return random_path

def predict_single_random_image(model, dir, transform, device):
    model.eval()

    image_path = get_random_image_path(dir)
    image = Image.open(image_path).convert("RGB")
    img_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img_tensor).squeeze().item()  # logit (float)
        pred = 1 if output >= 0 else -1

    class_names = {-1: "Synthetic", 1: "Real"}
    prediction = class_names[pred]
    print(f"\nPrediction: {prediction} (logit = {output:.4f})")

    plt.imshow(image)
    plt.title(f"Prediction: {prediction}")
    plt.axis("off")
    plt.show()

    return prediction

def plot_confusion_matrix(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",xticklabels=classes, yticklabels=classes)
                
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.show()

def per_class_accuracy(y_true, y_pred, classes):
    report = classification_report(y_true, y_pred, target_names=classes, digits=4)
    print(report)