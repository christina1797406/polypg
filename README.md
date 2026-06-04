# POLYPG
 
A deep learning project for polyp segmentation/classification, evaluating the impact of various data augmentation strategies using 5-fold cross-validation.

## Project Structure
 
```
POLYPG/
├── main.py              # Training and evaluation pipeline
├── train.py             # Training loop logic
├── model.py             # Model architecture definition
├── dataset.py           # Dataset loading and preprocessing
├── augmentation.py      # Data augmentation strategies
├── requirements.txt     # Python dependencies
└── results/json/        # Evaluation results per augmentation type
    ├── baseline.json
    ├── blur.json
    ├── brightness.json
    ├── combined.json
    ├── flip.json
    ├── rotation.json
    └── shift.json
└── runs_5fold/   
```

## Dataset Setup
This project repository does not include the dataset due to size constraints. Please refer to [Dataset Acknowledgement](#dataset-acknowledgement) for the full dataset (C1-C6).

Download the dataset used specifically in this project from:
```https://drive.google.com/drive/folders/1-6lIPZ7VQ93dzt-9ieszybwhO3DEU5Jh?usp=drive_link```


## Augmentation Strategies
The project evaluates the effect of different augmentation techniques:
 
| Strategy   | Description                            |
|------------|----------------------------------------|
| Baseline   | No augmentation                        |
| Flip       | Horizontal/vertical flipping           |
| Rotation   | Random rotation                        |
| Blur       | Gaussian blur                          |
| Brightness | Random brightness adjustment           |
| Shift      | Random translation/shift               |
| Combined   | All augmentations applied together     |

## Methodology
 
- **Cross-validation:** 5-fold cross-validation is used for all augmentation conditions
- **Evaluation:** Per-fold results are aggregated and saved to `results/json/` for comparison across strategies

## Getting Started

### Prerequisites 
- Python 3.8+
- pip

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/christina1797406/polypg.git
   cd polyp
   ```
 
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
 
### Usage
Run the main training and evaluation pipeline:
```bash
python main.py
```

To train with a specific configuration, edit the parameters in `main.py` before running.
 
To modify or extend the augmentation strategies, edit `augmentation.py`. Each strategy is defined there and referenced by name throughout the pipeline.

## Notes
- Large data files (`data/`, `*.csv`, `*.png`, `*.pth`) and training run outputs (`runs/`, `runs_5/`, `runs_5fold/`) are excluded from version control via `.gitignore`.
- Model checkpoints are stored locally in the `checkpoints/` directory.


## Dataset Acknowledgement
- PolypGen dataset DOI: 10.7303/syn26376615  
- Download link: https://www.synapse.org/#!Synapse:syn45200214  
- Citation (mandatory if used):

1. Ali, S., Jha, D., Ghatwary, N. et al. Sci Data 10, 75 (2023).  
2. Ali, S., Ghatwary, N., Jha, D. et al. Sci Rep 14, 2032 (2024).  
3. Ali S, Dmitrieva M, Ghatwary N, Bano S, Polat G, et al. Med Image Anal, 2021.
