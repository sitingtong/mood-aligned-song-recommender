# Mood-Aligned Song Recommender

A content-based music recommendation project that predicts a track's mood from audio features and retrieves five similar songs with that mood. Originally developed as a team project for an Applied Machine Learning course at Vanderbilt University (2025), with a revised modeling and recommendation pipeline in December 2026.

## Overview

A playlist can lose its intended mood when the next song sounds different from the current one. This project explores whether a supervised classifier can identify four broad song moods — Calm, Energetic, Happy, and Sad — and use that prediction to narrow a similarity-based search. The accompanying Streamlit application supports both track-based recommendations and browsing by a user-selected mood.

## Results

The revised pipeline selected Random Forest by mean cross-validation accuracy, rather than by test-set performance. The model was then evaluated on the historical 20% test split (138 tracks).

| Mean CV accuracy | Test accuracy | Macro ROC-AUC (OvR) | Macro F1 |
| ---: | ---: | ---: | ---: |
| 82.11% | 77.54% | 0.9513 | 0.7566 |

![Cross-validation accuracy across six classifiers and a majority-class baseline](figures/model_comparison.png)

| Model | Mean CV accuracy | Fold SD (pp) |
| --- | ---: | ---: |
| Random Forest | 82.11% | 2.73 |
| Bagged Decision Tree | 81.56% | 3.01 |
| K-Nearest Neighbors | 81.02% | 4.04 |
| Gradient Boosting | 80.65% | 3.22 |
| Logistic Regression (OvR) | 79.55% | 3.86 |
| Decision Tree | 78.83% | 4.20 |
| Majority-class baseline | 28.47% | 0.33 |

The best configuration used 50 trees, a maximum depth of 15, a minimum of 10 samples to split a node and a minimum of 2 samples per leaf. The fold standard deviations describe variation across folds, not confidence intervals. These are the best grid-search scores for each model, not independent estimates of model performance.

![Random Forest confusion matrix for the historical test split](figures/confusion_matrix.png)

The classifier identified 36 of 39 Calm tracks correctly, but only 15 of 28 Happy tracks. Ten Happy tracks were predicted as Energetic. These errors suggest that the two labels are harder for this model to distinguish. The figure below shows impurity-based feature importance, which describes the fitted model rather than causal effects or an unbiased ranking of predictors.

![Random Forest feature importance](figures/feature_importance.png)

## Data and methods

The [original Kaggle dataset](https://www.kaggle.com/datasets/musicblogger/spotify-music-data-to-identify-the-moods), uploaded by musicblogger, contains 686 labeled tracks and 19 columns. The supplied file has no missing values or duplicate track IDs. Class counts are Sad (197), Calm (195), Energetic (154), and Happy (140).

The seven audio features retained from the original project are `length`, `danceability`, `acousticness`, `energy`, `instrumentalness`, `valence`, and `loudness`. The original team chose these features after visual inspection of the training data.

1. Split the data into 548 training and 138 test observations using an 80/20 stratified split (`random_state=42`).
2. Fit standardization inside a scikit-learn pipeline, so each validation fold is transformed using only its own training fold's fitted scaler.
3. Tune six classifiers using the original search spaces and a common five-fold shuffled stratified cross-validation protocol. Use mean accuracy for model selection; compare with a majority-class baseline.
4. Refit the selected model on all 548 training observations and compute test accuracy, macro F1, precision, recall, macro one-vs-rest ROC-AUC, and a confusion matrix.
5. Use the fitted Random Forest to predict the query track's mood. Search tracks with that supplied mood label by Euclidean distance in standardized feature space, excluding the query track itself.

The recommendation catalog includes all 686 tracks, including the historical test records. It is used for retrieval only, not for fitting the classifier or scaler. Mood browsing samples tracks from the chosen catalog label; it is not personalized ranking.

```mermaid
flowchart LR
    A[Audio features] --> B[Training-only scaler]
    B --> C[Random Forest]
    C --> D[Predicted mood]
    D --> E[Filter labeled catalog]
    B --> F[Standardized query features]
    E --> G[Euclidean distance]
    F --> G
    G --> H[Five similar tracks]
```

## Run locally

Python 3.13 was used for the revised evaluation. No API key is required.

```bash
python -m venv .venv
source .venv/bin/activate   # macOS / Linux
python -m pip install -r requirements.txt
```

On Windows, activate the environment using `.venv\Scripts\activate` (Command Prompt) or `.venv\Scripts\Activate.ps1` (PowerShell).

Download `data_moods.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/musicblogger/spotify-music-data-to-identify-the-moods) and place it at `data/data_moods.csv`. The CSV is intentionally excluded from the repository; redistribution rights have not been verified.

**Interactive application:**

```bash
streamlit run app.py
```

Search for a track or artist, select a matching track, and view up to five recommendations. If a track is unavailable, browse the catalog by mood. The app fits the previously selected Random Forest configuration locally on the original training split; it does not rerun the full grid search or require a downloaded model binary.

**Reproduce the model comparison and figures:**

```bash
python train.py --jobs 2
python visualize.py
```

The full grid search fits hundreds of candidates across five folds and may take several minutes. Results are written to `results/model_evaluation.json`. The saved figures are aggregate summaries; no individual-level dataset is committed. See the JSON for model parameters and unrounded metrics.

**Run tests:**

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests use synthetic data, so they do not need the Kaggle CSV. They cover literal search, mood filtering, distance ranking, exclusion of the original track, limited candidate sets, and mood browsing.

## Repository structure

```text
app.py                         Streamlit interface
train.py                       Model comparison and evaluation
visualize.py                   Reproduce result figures
src/model.py                   Data validation, splits, model definitions
src/recommend.py               Track search and recommendation
results/model_evaluation.json  Saved cross-validation and test metrics
figures/                       Aggregate model evaluation figures
data/README.md                 Dataset access instructions
tests/                         Automated tests
.github/workflows/tests.yml    GitHub Actions test workflow
```

## Limitations

- The dataset is small, and the provided four mood categories simplify listeners' subjective experiences. Label provenance and agreement between annotators were not independently assessed.
- The historical test split was already inspected in the 2025 project. The revised test results are retrospective, not a new independent validation. The original feature choices were retained, not independently reselected within each fold.
- Grid-search scores can be optimistic after tuning; nested cross-validation or a new external test set would provide stronger evidence of generalization.
- Track classification accuracy is not recommendation quality. No user study, relevance judgments, or independent ranking benchmark was collected.
- The app works with a fixed catalog, uses supplied mood labels for candidate tracks, and does not connect to Spotify or recommend music outside the dataset.

## Project context and credits

Original course project (2025): Isabel Liu, Siting Tong, and Kareem Elgohry. The team developed the mood-classification approach, compared six classifiers, and built a Streamlit prototype.

Portfolio revision (December 2026): the code was reorganized; preprocessing was moved inside cross-validation; model selection was standardized; the recommender was rebuilt around the selected model; and reproducibility documentation and tests were added. The original course report recorded 79.71% test accuracy and 0.9541 macro ROC-AUC for Random Forest. The revised evaluation reports 77.54% and 0.9513, respectively, under the revised protocol. The two sets of results should not be conflated.

The portfolio revision was prepared with AI-assisted code refactoring and documentation. The original team project and the revised analysis are credited separately. The dataset is credited to its Kaggle uploader, musicblogger. No affiliation with Spotify is implied.
