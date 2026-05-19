import torch
from tqdm import tqdm
from sklearn.metrics import f1_score
import matplotlib.pyplot as plt



def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    for imgs, labels in tqdm(loader):
        imgs, labels = imgs.to(device), labels.to(device).float()
        optimizer.zero_grad()
        outputs = model(imgs).squeeze(1)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()*labels.size(0)
        preds = torch.where(outputs >= 0, 1, -1)
        true_labels = torch.where(labels >= 0.5, 1, -1)

        correct += (preds == true_labels).sum().item()
        total += labels.size(0)

        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    f1 = f1_score(all_labels, all_preds, average="macro")

    return running_loss / total, correct / total, f1


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device).float()
            outputs = model(imgs).squeeze(1)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * labels.size(0)
            preds = torch.where(outputs >= 0, 1, -1)
            true_labels = torch.where(labels >= 0.5, 1, -1)
            correct += (preds == true_labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    f1 = f1_score(all_labels, all_preds, average="macro")

    return running_loss / total, correct / total, f1


def train_model(model, train_loader, val_loader, criterion, optimizer, device, num_epochs=10, patience=5, min_delta=1e-4):
    best_val_loss = float("inf")
    best_val_acc = 0.0
    history = {"train_loss": [], "train_acc": [], "train_f1": [],
               "val_loss": [], "val_acc": [], "val_f1": []}
    patience_counter = 0

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")

        train_loss, train_acc, train_f1 = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_f1 = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["train_f1"].append(train_f1)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)

        print(f"Train Loss: {train_loss:.4f} | Acc: {train_acc*100:.2f}% | F1: {train_f1:.2f}")
        print(f"Val   Loss: {val_loss:.4f} | Acc: {val_acc*100:.2f}% | F1: {val_f1:.2f}")

        # Early stopping
        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_val_acc = val_acc
            patience_counter = 0
            save_path = "best_model.pth"
            torch.save(model.module.state_dict(), save_path)
            print(f"Best model saved to {save_path}")
        else:
            patience_counter += 1
            print(f" No improvement. Patience counter: {patience_counter}/{patience}")

        if patience_counter >= patience:
            print("\n Early stopping triggered.")
            break

    print(f"\n Training complete. Best Val Loss = {best_val_loss:.4f}, Best Val Acc = {best_val_acc*100:.2f}%")
    return history

def plot_training_curves(history):
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(18, 5))

    # Loss curve
    plt.subplot(1, 3, 1)
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curve")
    plt.legend()

    # Accuracy curve
    plt.subplot(1, 3, 2)
    plt.plot(epochs, [a * 100 for a in history["train_acc"]], label="Train Acc")
    plt.plot(epochs, [a * 100 for a in history["val_acc"]], label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy Curve")
    plt.legend()

    # F1 curve
    plt.subplot(1, 3, 3)
    plt.plot(epochs, history["train_f1"], label="Train F1")
    plt.plot(epochs, history["val_f1"], label="Val F1")
    plt.xlabel("Epoch")
    plt.ylabel("F1-score")
    plt.title("F1 Curve")
    plt.legend()

    plt.show()