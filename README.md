# E-commerce return-risk classification

This project uses customer reviews to identify product defects, shipping issues and mismatches with customer expectations. The fourth category is Low Risk. Reviews that pass none of the labelling rules enter the Residual pool.

The original experiment used 200,000 reviews from Electronics and Clothing, Shoes and Jewelry in [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023). Cleaning retained 199,793 reviews. XGBoost achieved 94.51% accuracy and a macro F1 of 0.7872 against rule-based labels on 34,566 held-out reviews. The dataset contained no verified return outcomes.

## Setup

Run commands in PowerShell from the directory containing this README. Use a separate project directory to keep earlier experiment files intact. The code downloads review samples, product metadata and NLTK resources. The repository excludes raw reviews, benchmark annotations and trained models.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Data and models

Metadata collection uses product IDs retained after cleaning. If the two original sample CSVs are already in data/sample, skip the first command.

```powershell
python notebooks/01_data_collection.py reviews
python notebooks/02_preprocessing.py
python notebooks/01_data_collection.py metadata
python notebooks/03_data_labelling.py
python notebooks/04_model_training.py
python notebooks/05_model_tuning.py
python notebooks/06_model_evaluation.py
```

Script 04 compares three baseline classifiers on the original text representation. Script 05 uses corrected negations and selects the model by validation macro F1. Script 06 exports the holdout results, confusion matrix, bootstrap intervals and tree importances. A fresh run can differ from the original because the source data, annotations and dependency versions may vary.

## Dashboard

After evaluation, run the following commands. The benchmark is optional for the dashboard.

```powershell
python notebooks/09_residual_prediction.py
python notebooks/10_prepare_dashboard_data.py
python -m streamlit run notebooks/13_dashboard.py
```

The dashboard retains rule labels and accepts Residual predictions with confidence of at least 0.7 after rounding to three decimals. The additional screening step multiplies the three risk scores by five and shows possible issues separately. The original study classified 93.62% of reviews. This percentage measures coverage.

## Benchmark and screening

Generate the first 100 reviews.

```powershell
python notebooks/07_benchmark_evaluation.py sample
```

Fill the human_label column in data/processed/benchmark_to_label.csv before continuing. Keep IDs and review text unchanged. Use Low Risk, Product Defect Risk, Shipping Issue Risk, Mismatch Risk or Other. Keep the key closed during labelling. The original study used AI-assisted reference labels and manually reviewed the second benchmark.

```powershell
python notebooks/07_benchmark_evaluation.py compare
python notebooks/08_screening_experiment.py experiment
python notebooks/08_screening_experiment.py validate
```

Complete the same column in outputs/adjustment_validation/fresh_to_label.csv for the 80 additional reviews, then run the comparison.

```powershell
python notebooks/08_screening_experiment.py compare
```

Use matching labels and keys from the same run. Script 07 saves per-class probabilities for the multiplier experiment. Old benchmark keys without these columns cannot be used for that step.

## Report figures

Chapter 3 needs the original samples and the joined reviews. Chapter 4 needs the evaluation, both completed benchmarks, screening results and dashboard data. Images are saved in outputs/figures.

```powershell
python notebooks/11_chapter3_figures.py
python notebooks/12_chapter4_figures.py
```

Figures 12 and 13 show historical runs from the original plotting scripts. Their values are in history/label_rounds.csv and history/xgboost.csv. The dashboard also shows the historical tuned score for comparison. All other generated charts use the current data or saved evaluation results. The report diagrams and interface screenshots are separate.
