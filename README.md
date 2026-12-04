# CNN Assignment — Popular Animals

## Setup

```powershell
# 1. Ensure the dataset zip is at:
#    C:\Users\parmeshwar\Downloads\Popular Animals.zip

# 2. Install dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install numpy pillow matplotlib seaborn scikit-learn pandas

# 3. Run the complete pipeline
python train.py
```

## Output

| File/Folder | Description |
|-------------|-------------|
| `manifest.csv` | Per-image path, label, split |
| `dataset_summary.txt` | Dataset statistics |
| `results/comparison.csv` | Model metrics table |
| `results/model_comparison.png` | Bar chart comparing all models |
| `results/class_distribution.png` | Class distribution per split |
| `results/confusion_matrix_<model>.png` | Per-model confusion matrix |
| `results/training_curves_<model>.png` | Per-model training curves |
| `results/classification_report_<model>.txt` | Per-model classification report |
| `checkpoints/<model>_best.pt` | Best validation checkpoint |
| `report.md` | Assignment report |

## Environment (tested)

- Python 3.13.3
- PyTorch 2.11.0+cu128
- torchvision 0.26.0+cu128
- GPU: NVIDIA GeForce RTX 3050 6GB Laptop GPU (CUDA 12.8)
