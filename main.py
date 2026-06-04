import os
import json
import numpy as np

import torchvision.transforms as transforms

from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import GroupKFold

from dataset import CentreDataset
from model import get_model
from train import train, evaluate, load_checkpoint

DATA_ROOT = "data"
CENTRES = ["centre_A", "centre_B", "centre_C"]

BATCH_SIZE = 32
EPOCHS = 50
N_FOLDS = 5

base_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

aug_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2
    ),
    transforms.ToTensor()
])

def run_experiment(
    transform,
    label,
    log_root="runs_5fold"
):

    print(f"\n=== {label} ===")

    dataset = CentreDataset(
        DATA_ROOT,
        CENTRES,
        transform=transform
    )

    centreA_idx = [
        i
        for i,c in enumerate(dataset.centres)
        if c == "centre_A"
    ]

    groups = [
        dataset.groups[i]
        for i in centreA_idx
    ]

    gkf = GroupKFold(
        n_splits=N_FOLDS
    )

    fold_accs = []

    for fold, (train_ids, val_ids) in enumerate(
        gkf.split(
            centreA_idx,
            groups=groups
        )
    ):

        print(f"\nFold {fold+1}")

        train_subset = [
            centreA_idx[i]
            for i in train_ids
        ]

        val_subset = [
            centreA_idx[i]
            for i in val_ids
        ]

        train_loader = DataLoader(
            Subset(dataset, train_subset),
            batch_size=BATCH_SIZE,
            shuffle=True
        )

        val_loader = DataLoader(
            Subset(dataset, val_subset),
            batch_size=BATCH_SIZE
        )

        model = get_model()

        run_name = f"{label}_fold{fold+1}"

        train(
            model,
            train_loader,
            val_loader,
            epochs=EPOCHS,
            run_name=run_name,
            log_root=log_root
        )

        model = load_checkpoint(
            model,
            f"checkpoints/{run_name}_best.pth"
        )

        acc, cm = evaluate(
            model,
            val_loader
        )

        fold_accs.append(acc)

        print(
            f"Fold {fold+1} "
            f"Validation Acc: {acc:.4f}"
        )

    print(
        f"\nMean CV Accuracy:"
        f"{np.mean(fold_accs):.4f}"
    )

    # Final model on full Centre A
    train_loader = DataLoader(
        Subset(dataset, centreA_idx),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    model = get_model()

    train(
        model,
        train_loader,
        train_loader,
        epochs=EPOCHS,
        run_name=label
    )

    model = load_checkpoint(
        model,
        f"checkpoints/{label}_best.pth"
    )

    results = {}

    for centre in CENTRES:

        test_idx = [
            i
            for i,c in enumerate(dataset.centres)
            if c == centre
        ]

        loader = DataLoader(
            Subset(dataset, test_idx),
            batch_size=BATCH_SIZE
        )

        acc, cm = evaluate(
            model,
            loader
        )

        results[centre] = {
            "accuracy": acc,
            "confusion_matrix": cm
        }

        print(
            f"\n{centre}: {acc:.4f}"
        )
        print(cm)

    os.makedirs(
        "results/json",
        exist_ok=True
    )

    with open(
        f"results/json/{label}.json",
        "w"
    ) as f:

        json.dump(
            results,
            f,
            indent=4
        )

    return results

if __name__ == "__main__":

    run_experiment(
        base_transform,
        "baseline"
    )