# Flipkart Order Intelligence & Support Assistant

An end-to-end machine-learning and applied-AI project exploring three e-commerce workflows: order-return risk prediction, product-image classification, and policy-grounded customer support.

**Author:** Mohit Mishra

## Project Modules

### 1. Return-Risk Prediction (Tabular ML)

- Built a Random Forest classification pipeline using a 6,000-record synthetic order dataset.
- Applied missing-value imputation, categorical encoding, feature preprocessing, and feature engineering using order, customer-history, discount, product-category, and payment information.
- Tuned model hyperparameters with GridSearchCV and evaluated the model using 5-fold stratified cross-validation.
- In a documented evaluation run, the model achieved **0.614 test ROC-AUC**. The reported test F1-score was **0.396** (threshold 0.46).

Main script: `part1_return_risk.py`

### 2. Product Image Classification (Computer Vision)

- Implemented transfer learning with a pre-trained ResNet-18 model using PyTorch and Torchvision.
- Trained the classifier for **10 FashionMNIST classes**, using **3,000 training images** and a **500-image validation subset**.
- The saved model achieved **68% validation accuracy** in the recorded run.

Main script: `part2_image_classifier.py`

> Note: The documented implementation uses a one-epoch training run. Do not claim data augmentation unless it is added and verified in the training pipeline.

### 3. Policy-Grounded Support Assistant (Semantic Retrieval)

- Built a policy-question retrieval assistant using Sentence Transformers (`all-MiniLM-L6-v2`) and FAISS vector search.
- Indexed **4 policy documents** and retrieved relevant policy content for customer questions.
- Added a similarity threshold, unsupported-query refusal, and basic prompt-injection detection.
- The current implementation is retrieval-based; it does **not** include a connected generative LLM. Describe it as a policy-grounded retrieval assistant rather than claiming LLM-generated responses.

Main script: `part3_agent.py`

## Repository Contents

- `generate_orders.py` — generates a mock order dataset
- `orders_dataset.csv` — synthesized order data (6,000 records)
- `requirements.txt` — Python dependencies
- `data/` — sample product images/data
- `models/` — saved model artifacts
- `transcripts/` — support-agent conversation logs

## Getting Started

1. Clone the repository:
   ```bash
   git clone https://github.com/mohitmishra5782/Flipkart-Order-Intelligence-Support-Assistant.git
   cd Flipkart-Order-Intelligence-Support-Assistant
   ```
2. Move into the project directory:
   ```bash
   cd "vs demo/Flipkart-Order-Intelligence-Support-Assistant"
   ```
3. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   ```
   Windows:
   ```powershell
   .venv\Scripts\Activate.ps1
   ```
   macOS/Linux:
   ```bash
   source .venv/bin/activate
   ```
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

Run the relevant module after checking its configuration and required input files:
```bash
python generate_orders.py
python part1_return_risk.py
python part2_image_classifier.py
python part3_agent.py
```

Some modules may require datasets or saved model artifacts to be generated or placed first. Review each script before running it.

## Reproducibility & Responsible Use

- Order records are synthetic/demo data, not real Flipkart customer records.
- Metrics describe the recorded experimental run and may vary if data, splits, thresholds, dependencies, or random seeds change.
- Do not use these models as the sole basis for real customer or business decisions.
- Keep credentials, API keys, and private customer information out of the repository.

## Future Improvements

- Add per-class precision, recall, F1-score, and a confusion matrix for the image classifier.
- Compare return-risk model performance across thresholds and report precision/recall alongside ROC-AUC.
- Expand policy-document coverage and evaluate retrieval quality with a labelled question set.
- Add a demo video, environment/version details, and license/data-source notes.

## Author

Mohit Mishra — https://github.com/mohitmishra5782
