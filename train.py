import os
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix
from torch.utils.tensorboard import SummaryWriter

device = torch.device("cpu")

def train(
    model,
    train_loader,
    val_loader,
    epochs=50,
    lr=1e-3,
    run_name="experiment",
    log_root="runs"
):

    model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.fc.parameters(),
        lr=lr
    )

    writer = SummaryWriter(
        log_dir=os.path.join(log_root, run_name)
    )

    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)

    best_val_acc = 0

    for epoch in range(epochs):

        model.train()

        total_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.long().to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            preds = torch.argmax(outputs, 1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = total_loss / len(train_loader)
        train_acc = correct / total

        # Validation
        model.eval()

        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.long().to(device)

                outputs = model(images)

                loss = criterion(outputs, labels)

                val_loss += loss.item()

                preds = torch.argmax(outputs, 1)

                val_correct += (
                    preds == labels
                ).sum().item()

                val_total += labels.size(0)

        val_loss /= len(val_loader)
        val_acc = val_correct / val_total

        if val_acc > best_val_acc:

            best_val_acc = val_acc

            torch.save(
                model.state_dict(),
                f"checkpoints/{run_name}_best.pth"
            )

        writer.add_scalar(
            "Loss/Train",
            train_loss,
            epoch
        )

        writer.add_scalar(
            "Loss/Validation",
            val_loss,
            epoch
        )

        writer.add_scalar(
            "Accuracy/Train",
            train_acc,
            epoch
        )

        writer.add_scalar(
            "Accuracy/Validation",
            val_acc,
            epoch
        )

        print(f"Epoch {epoch+1}")
        print(
            f"Train Loss {train_loss:.4f} "
            f"| Train Acc {train_acc:.4f}"
        )
        print(
            f"Val Loss {val_loss:.4f} "
            f"| Val Acc {val_acc:.4f}"
        )

    writer.close()

def load_checkpoint(model, path):
    model.load_state_dict(
        torch.load(path, map_location=device)
    )
    return model

def evaluate(model, loader):

    model.eval()
    model.to(device)

    all_preds = []
    all_labels = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)

            outputs = model(images)

            preds = torch.argmax(outputs, 1)

            all_preds.extend(
                preds.cpu().numpy()
            )

            all_labels.extend(
                labels.numpy()
            )

    acc = accuracy_score(
        all_labels,
        all_preds
    )

    cm = confusion_matrix(
        all_labels,
        all_preds
    ).tolist()

    return acc, cm