# AI Model Building: Transformer-Based Sentiment Classification

**Student:** Aman Pathak  
**Course/Module:** AI Model Building  
**Project:** Sentiment Classification of IMDb Movie Reviews  
**Model:** DistilBERT  
**Task:** Binary text classification

## 1. Introduction

The objective of this project is to apply Transformer concepts to a real-world natural-language dataset. The chosen task is sentiment classification: given a movie review, the model predicts whether the review expresses a positive or negative sentiment.

A pretrained DistilBERT Transformer is fine-tuned rather than training a language model from scratch. This follows the transfer-learning approach commonly used for practical NLP systems: the Transformer already contains useful language representations, while the classification head is adapted to the target labels.

## 2. Dataset

The project uses the Kaggle **IMDb Dataset of 50K Movie Reviews**. The dataset contains 50,000 movie reviews for binary sentiment classification, with 25,000 positive and 25,000 negative reviews. Kaggle describes it as a dataset for NLP/text analytics and provides separate training and testing portions.

Dataset source: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

### Data preparation
1. Load the CSV file.
2. Rename `review` to `text` and `sentiment` to `label`.
3. Convert `negative` → 0 and `positive` → 1.
4. Remove missing values and duplicate reviews.
5. Shuffle using a fixed random seed.
6. Create an 80/20 train/evaluation split.
7. Tokenize text using the DistilBERT tokenizer.
8. Truncate sequences to 256 tokens.

## 3. Transformer Model

The model is `distilbert-base-uncased`. DistilBERT is a smaller Transformer derived from BERT using knowledge distillation. It keeps the contextual representation capability of BERT while reducing model size and inference/training cost.

For classification, the Transformer output is connected to a two-class classification head:

**Review → Tokenizer → DistilBERT encoder → Classification head → Positive/Negative**

The tokenizer converts text into token IDs and attention masks. Self-attention allows the model to consider relationships between tokens instead of treating words independently.

## 4. Training Protocol

The implementation uses the Hugging Face `Trainer` API.

| Parameter | Value |
|---|---|
| Base model | distilbert-base-uncased |
| Task | Binary sequence classification |
| Maximum sequence length | 256 |
| Learning rate | 5e-5 |
| Train batch size | 16 |
| Evaluation batch size | 32 |
| Epochs | 1 by default |
| Weight decay | 0.01 |
| Optimizer | AdamW through Trainer |
| Padding | Dynamic padding |
| Precision | FP16 when supported |
| Early stopping | Enabled |
| Random seed | 42 |

The notebook also supports a smaller sample for experimentation. For final submission, running on the full dataset with a GPU is recommended.

## 5. Evaluation

The following metrics are calculated from the actual training run:

- **Accuracy:** proportion of correctly classified reviews.
- **Precision:** proportion of predicted positive reviews that are actually positive.
- **Recall:** proportion of actual positive reviews detected by the model.
- **F1-score:** harmonic mean of precision and recall.
- **Confusion matrix:** shows true/false positive and negative predictions.

### Results

The supplied notebook calculates and displays the exact results after execution. No fabricated training score is used in this report.

As a reference point only, publicly reported DistilBERT models fine-tuned on IMDb have achieved roughly 92.8–93.0% evaluation accuracy under different training configurations. These are external benchmark results, not the result of this assignment's run.

## 6. Optimization

Several optimization techniques are included:

### 6.1 Dynamic padding
Instead of padding every review to the global maximum length, `DataCollatorWithPadding` pads each batch only as much as necessary. This reduces unnecessary computation.

### 6.2 Mixed precision
FP16 training is enabled when supported by the GPU. It reduces memory usage and can accelerate training on compatible NVIDIA hardware.

### 6.3 Sequence-length control
The maximum sequence length is limited to 256 tokens. This is a practical trade-off between retaining review context and reducing attention computation.

### 6.4 Early stopping
Training can stop when the evaluation metric stops improving, reducing unnecessary epochs and helping avoid overfitting.

### 6.5 Distillation
DistilBERT itself is already an optimization of BERT through knowledge distillation, making it more suitable for resource-constrained deployment.

### 6.6 Optional post-training quantization
For CPU-focused deployment, dynamic quantization or an ONNX Runtime workflow can be considered. Quantization should be benchmarked because the speed and accuracy trade-off depends on the hardware and workload.

## 7. Deployment Options

### Option A — Local FastAPI service
The included `app.py` exposes a `/predict` endpoint. After training:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

Example request:

```json
{
  "text": "The movie was surprisingly good and the performances were excellent."
}
```

### Option B — Hugging Face Hub
The fine-tuned model can be uploaded to the Hugging Face Hub and served through compatible inference infrastructure.

### Option C — Cloud container
The FastAPI application can be containerized with Docker and deployed to a cloud service such as AWS, Azure, GCP, or another container platform.

### Option D — Edge/CPU deployment
For lower-resource environments, quantization and ONNX Runtime can reduce memory and inference cost.

## 8. Limitations

The model may struggle with sarcasm, irony, mixed sentiment, unusual slang, very short reviews, or reviews containing conflicting positive and negative statements. Dataset-specific performance also does not guarantee equal performance on other domains such as product reviews, social media, or customer-support text.

## 9. Conclusion

This project demonstrates a complete Transformer-based NLP workflow: dataset preparation, tokenization, fine-tuning, evaluation, optimization, and deployment planning. DistilBERT is a practical choice because it provides strong contextual language representations while being lighter than the original BERT architecture.

The project can be extended by comparing DistilBERT with BERT/RoBERTa, performing hyperparameter search, adding error analysis, and deploying the final model behind an authenticated API.

## References

1. Kaggle — IMDb Dataset of 50K Movie Reviews.
2. Hugging Face Transformers — Text classification with Transformers.
3. Hugging Face — DistilBERT model documentation.
4. Hugging Face — Trainer documentation.
