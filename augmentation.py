import os
from main import run_experiment
import torchvision.transforms as transforms

EXPERIMENTS = {
    "flip": transforms.Compose([
        transforms.Resize((224,224)),
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ToTensor()
    ]),

    "rotation": transforms.Compose([
        transforms.Resize((224,224)),
        transforms.RandomRotation(10),
        transforms.ToTensor()
    ]),

    "brightness": transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2
        ),
        transforms.ToTensor()
    ]),

    "blur": transforms.Compose([
        transforms.Resize((224,224)),
        transforms.GaussianBlur(
            kernel_size=3,
            sigma=(0.1, 2.0)
        ),
        transforms.ToTensor()
    ]),
    
    "shift": transforms.Compose([
        transforms.Resize((224,224)),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.1, 0.1)
        ),
        transforms.ToTensor()
    ]),

    "combined": transforms.Compose([
        transforms.Resize((224,224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2
        ),
        transforms.GaussianBlur(
            kernel_size=3,
            sigma=(0.1, 2.0)
        ),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.1, 0.1)
        ),
        transforms.ToTensor()
    ])
}

for name, transform in EXPERIMENTS.items():

    checkpoint_path = f"checkpoints/{name}_best.pth"

    if os.path.exists(checkpoint_path):
        print(f"Skipping {name} (already completed)")
        continue

    print(f"\n=== Running {name} ===\n")

    run_experiment(transform, name)