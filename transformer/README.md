# AI Model Building — Transformer-Based Sentiment Classification

## Project
Fine-tuning DistilBERT for binary sentiment classification on the Kaggle **IMDb Dataset of 50K Movie Reviews**.

## Assignment coverage
- Dataset preparation and exploratory analysis
- Transformer environment setup
- Tokenization with DistilBERT tokenizer
- Fine-tuning a pretrained Transformer for text classification
- Training protocol and evaluation
- Optimization ideas: dynamic padding, mixed precision, early stopping, and optional quantization
- Deployment options and a lightweight inference API

## Files
- `ai_model_building_imdb.ipynb` — complete Kaggle/Colab-ready notebook
- `train.py` — command-line training/evaluation script
- `app.py` — FastAPI inference service
- `requirements.txt` — dependencies
- `report.md` — editable report
- `report.pdf` — submission-ready report
- `README.md` — project overview

## Dataset
Kaggle:
https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

Download `IMDB Dataset.csv` and place it in the project directory, or attach it to a Kaggle notebook.

## Quick start
```bash
pip install -r requirements.txt
python train.py --csv "IMDB Dataset.csv" --output_dir "./artifacts/model"
```

For a faster academic demo, the script supports:
```bash
python train.py --csv "IMDB Dataset.csv" --max_train_samples 5000 --max_eval_samples 2000
```

Run the notebook on Kaggle with a GPU for the smoothest experience.

## Important note
The report does not invent a training result. The notebook computes accuracy, precision, recall, F1, confusion matrix, and training history from the actual run. A public DistilBERT/IMDb benchmark is included only as a reference point.
