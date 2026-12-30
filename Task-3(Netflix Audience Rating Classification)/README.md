# Netflix Audience Rating Classification

## 1. Project Title

**Netflix Audience Rating Classification — Multiclass Classification with Severe Class Imbalance**  
*Machine Learning Internship Task 3 — Auspify Technologies*

---

## 2. Project Overview

This project builds and evaluates an end-to-end **multiclass classification** pipeline to predict the audience rating (`rating`) of Netflix titles using only catalogue metadata (such as content type, genres, country, release year, duration, date added, title word count, and whether a director is recorded).

Six supervised learning algorithms — **Logistic Regression**, **Decision Tree**, **Random Forest**, **K-Nearest Neighbors (KNN)**, **Support Vector Machine (SVM)**, and **Bernoulli Naive Bayes** — are benchmarked against a **majority-class baseline** across **8,787 cleaned titles** spanning **14 rating categories**. All learned preprocessing steps sit inside scikit-learn `Pipeline` objects to prevent data leakage, and models are selected using **3-fold stratified cross-validation Macro F1** rather than raw accuracy due to extreme class imbalance.

---

## 3. Problem Statement

Given structured metadata describing a Movie or TV Show in the Netflix catalogue, predict which of the **14 official audience rating categories** (`TV-MA`, `TV-14`, `TV-PG`, `R`, `PG-13`, `TV-Y7`, `TV-Y`, `PG`, `TV-G`, `NR`, `G`, `TV-Y7-FV`, `NC-17`, `UR`) applies to the title.

This task is substantially harder than binary content-type prediction for three reasons:
1. **Severe class imbalance:** The largest class (`TV-MA`, 3,205 titles) is **1,068× larger** than the smallest classes (`NC-17` and `UR`, 3 titles each).
2. **Overlapping rating systems:** Film ratings (`R`, `PG-13`, `PG`, `G`, `NC-17`) and TV ratings (`TV-MA`, `TV-14`, `TV-PG`, `TV-Y7`, `TV-Y`, `TV-G`) coexist with non-rating labels (`NR`, `UR`).
3. **Missing content signal:** True audience ratings are assigned from actual content (violence, language, themes, scripts), which is not available in catalogue metadata.

---

## 4. Project Objectives

- Inspect and audit the Netflix Movies and TV Shows dataset for missing values, placeholder strings, duplicates, and anomalies.
- Retain **all 14 rating classes** without dropping or merging categories so the problem remains faithful to the raw data.
- Perform exploratory data analysis across content type, release year, country, genre, and movie duration.
- Engineer leak-free row-wise features and encapsulate all learned transformations inside scikit-learn `Pipeline` objects.
- Analyze severe class imbalance and evaluate models with imbalance-aware metrics (**Macro F1**, **Weighted F1**, **Macro Precision**, **Macro Recall**) alongside accuracy.
- Tune the best cross-validated model using `GridSearchCV` and honestly evaluate whether tuning improves held-out test performance.
- Interpret model errors with confusion matrices, per-class F1 scores, and permutation feature importance.
- Provide a reusable `predict_audience_rating()` inference function for scoring new metadata records.

---

## 5. Dataset Description

- **Dataset:** Netflix Movies and TV Shows (`Dataset.csv`)
- **Problem Type:** Multiclass Classification (14 classes)
- **Target Variable:** `rating`
- **Features (10 raw columns):**
  - `show_id` — Unique catalogue identifier (excluded from modeling)
  - `type` — Content type (`Movie` or `TV Show`)
  - `title` — Title of the movie or show (converted to `title_words`)
  - `director` — Director name(s), or `"Not Given"` (converted to binary `has_director`)
  - `country` — Production country or comma-separated co-production countries
  - `date_added` — Date the title was added to Netflix
  - `release_year` — Original release year
  - `rating` — Target audience rating label (14 unique classes)
  - `duration` — Length in minutes (movies) or number of seasons (TV shows)
  - `listed_in` — Comma-separated genre tags

---

## 6. Dataset Statistics

| Statistic | Value |
|---|---|
| Original records | **8,790** |
| Original columns | **10** (9 `object`, 1 `int64`) |
| Memory usage (raw) | **686.8+ KB** |
| True `NaN` values | **0** across all columns |
| `"Not Given"` placeholders | `director`: **2,588**, `country`: **287** |
| Exact duplicate rows | **0** |
| Duplicate rows ignoring `show_id` | **3** (2 `TV-14`, 1 `R`) |
| Records after cleaning | **8,787** |
| Content types | `Movie`: 6,126 (~69.7%), `TV Show`: 2,664 (~30.3%) *(raw)* |
| Release year range | **1925 – 2021** (mean **2014.18**, std **8.83**, median **2017**) |
| Unique genres / combinations | **513** unique `listed_in` strings |
| Unique countries / combinations | **86** unique `country` strings |
| Unique directors | **4,528** (including `"Not Given"`) |
| Duration values mistakenly in `rating` | **0** |
| Titles added before `release_year` | **14** |
| Target classes retained | **14** |

![Dataset Overview](Screenshots/01-dataset-overview.png)

---

## 7. Target Variable and Rating Distribution

The target variable `rating` follows a strongly long-tailed distribution. Before removing 3 duplicate rows (2 `TV-14`, 1 `R`), the raw counts and percentages across 8,790 records are:

| Rating | Raw Count | Share (%) | Cleaned Count | Support Band | Train (80%) | Test (20%) |
|---|---:|---:|---:|---|---:|---:|
| `TV-MA` | 3,205 | 36.46% | 3,205 | over 1000 | 2,564 | 641 |
| `TV-14` | 2,157 | 24.54% | 2,155 | over 1000 | 1,724 | 431 |
| `TV-PG` | 861 | 9.80% | 861 | 101–1000 | 689 | 172 |
| `R` | 799 | 9.09% | 798 | 101–1000 | 638 | 160 |
| `PG-13` | 490 | 5.57% | 490 | 101–1000 | 392 | 98 |
| `TV-Y7` | 333 | 3.79% | 333 | 101–1000 | 266 | 67 |
| `TV-Y` | 306 | 3.48% | 306 | 101–1000 | 245 | 61 |
| `PG` | 287 | 3.27% | 287 | 101–1000 | 230 | 57 |
| `TV-G` | 220 | 2.50% | 220 | 101–1000 | 176 | 44 |
| `NR` | 79 | 0.90% | 79 | 10–100 | 63 | 16 |
| `G` | 41 | 0.47% | 41 | 10–100 | 33 | 8 |
| `TV-Y7-FV` | 6 | 0.07% | 6 | under 10 | 5 | 1 |
| `NC-17` | 3 | 0.03% | 3 | under 10 | 2 | 1 |
| `UR` | 3 | 0.03% | 3 | under 10 | 2 | 1 |
| **Total** | **8,790** | **100.00%** | **8,787** | **14 classes** | **7,029** | **1,758** |

`TV-MA` and `TV-14` alone represent **61.0%** of the raw catalogue, while the three rarest classes (`TV-Y7-FV`, `NC-17`, `UR`) together total only **12 titles** (**0.14%**).

![Rating Distribution](Screenshots/02-rating-distribution.png)

---

## 8. Technologies Used

- **Language:** Python 3
- **Data Manipulation:** `pandas`, `numpy`
- **Visualization:** `matplotlib`, `seaborn`
- **Machine Learning:** `scikit-learn` (`ColumnTransformer`, `Pipeline`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `CountVectorizer`, `StratifiedKFold`, `cross_validate`, `GridSearchCV`, `permutation_importance`, `ConfusionMatrixDisplay`, `DummyClassifier`, `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `KNeighborsClassifier`, `SVC`, `BernoulliNB`)
- **Notebook Environment:** Jupyter Notebook / Google Colab

---

## 9. Exploratory Data Analysis

The notebook examines how audience ratings relate to key metadata dimensions:

- **Content type (`type`):** Movies represent ~70% of the catalogue. Film ratings (`R`, `PG-13`, `PG`, `G`, `NC-17`) belong almost exclusively to movies, while `TV-MA` and `TV-14` appear heavily in both Movies and TV Shows.
- **Release year (`release_year`):** TV ratings center on more recent years than classic film ratings such as `G` and `UR`. Trends for rare classes cannot be read reliably due to tiny sample counts.
- **Country (`country`):** Rating mixes vary substantially across the top 10 countries (exploded across co-productions, excluding `"Not Given"`), making country a useful predictive signal.
- **Genre (`listed_in`):** Exploding multi-label genre tags across the top 15 genres shows strong associations with ratings, especially children's and family-oriented categories.
- **Movie length (`duration`):** Boxplots of movie runtime in minutes show noticeable variation across several rating classes.

![Exploratory Data Analysis](Screenshots/03-exploratory-data-analysis.png)

---

## 10. Data Cleaning and Preprocessing

1. **Duplicate removal:** Dropped **3 duplicate rows** ignoring `show_id`, leaving **8,787 rows**. No exact duplicates existed.
2. **Whitespace trimming:** Stripped leading and trailing whitespace across all non-numeric text columns.
3. **Class preservation:** Kept all **14 rating categories** without dropping or merging any class.
4. **Placeholder handling:** Inside `engineer_features()`, `"Not Given"` values are converted to `NaN` so they are treated as missing rather than literal categories.
5. **Leak-free preprocessing pipeline (`ColumnTransformer`):**
   - **Numeric features (10 columns):** `SimpleImputer(strategy="median")` followed by `StandardScaler()`.
   - **`type`:** `OneHotEncoder(handle_unknown="ignore")`.
   - **`listed_in` (multi-label genres):** `CountVectorizer` with comma splitting, case preservation, and `binary=True` (one binary column per genre).
   - **`country` (multi-label countries):** `CountVectorizer` with `min_df=20` and `binary=True` (keeps countries appearing at least 20 times in the training split).
   - Output is dense (`sparse_threshold=0`) to support all evaluated classifiers uniformly.

All learned preprocessing steps (imputation medians, scaling parameters, and category vocabularies) are fitted **only on training data** inside each pipeline.

---

## 11. Feature Engineering

A row-wise function `engineer_features(data)` produces **13 model inputs** from raw metadata without reading `rating`:

| Feature | Type | Description |
|---|---|---|
| `release_year` | Numeric | Original release year |
| `year_added` | Numeric | Year extracted from `date_added` |
| `month_added` | Numeric | Month extracted from `date_added` |
| `years_to_add` | Numeric | `year_added - release_year` |
| `movie_minutes` | Numeric | Numeric duration for Movies (`0` for TV Shows) |
| `tv_seasons` | Numeric | Season count for TV Shows (`0` for Movies) |
| `country_count` | Numeric | Number of comma-separated countries listed |
| `genre_count` | Numeric | Number of comma-separated genres listed |
| `title_words` | Numeric | Word count of `title` |
| `has_director` | Binary (`0`/`1`) | `1` if `director` is recorded (not `"Not Given"`/`NaN`), else `0` |
| `type` | Categorical | `Movie` or `TV Show` |
| `country` | Multi-label text | Comma-separated countries (vectorized with `min_df=20`) |
| `listed_in` | Multi-label text | Comma-separated genre tags (one binary column per genre) |

**Leakage review decisions:**
- `rating` is target-only; `show_id` is excluded as an arbitrary identifier.
- High-cardinality raw `director` names (4,528 unique values) are reduced to `has_director` to reduce memorization.
- Full `title` text is excluded and reduced to `title_words` (full NLP features are noted as future work).
- `listed_in` is retained because genres describe content independently of the rating column, though some tags (e.g., *Kids' TV*) naturally correlate with target audience.

---

## 12. Class Imbalance Analysis

- **Imbalance ratio:** Largest-to-smallest class ratio after cleaning is **1,068:1** (`TV-MA`: 3,205 vs. `NC-17`: 3 and `UR`: 3).
- **Support bands:**
  - **Over 1,000 titles (2 classes):** `TV-MA`, `TV-14`
  - **101–1,000 titles (7 classes):** `TV-PG`, `R`, `PG-13`, `TV-Y7`, `TV-Y`, `PG`, `TV-G`
  - **10–100 titles (2 classes):** `NR`, `G`
  - **Under 10 titles (3 classes):** `TV-Y7-FV` (6), `NC-17` (3), `UR` (3)
- **Why SMOTE was not used:** With only **2 or 3 training examples** in the rarest classes (`UR` and `NC-17` have 2 training rows each; `TV-Y7-FV` has 5), synthetic oversampling would produce near-duplicate points without adding genuine information.
- **Validation strategy:**
  - Stratified 80/20 train-test split (`7,029` train / `1,758` test, `random_state=42`).
  - **3-fold `StratifiedKFold`** cross-validation (`shuffle=True`, `random_state=42`). Because the rarest classes have fewer than 3 training rows, some folds contain zero instances of those classes, which makes Macro F1 noisy across folds.
  - Models are selected by **Macro F1** (equal weight per class) while also reporting **Weighted F1** and **Accuracy**.
  - Class weighting (`class_weight="balanced"` / `"balanced_subsample"`) is explored during hyperparameter tuning.

---

## 13. Machine Learning Algorithms

Six classifiers plus a majority-class baseline were evaluated using the same preprocessing pipeline:

1. **Baseline (majority):** `DummyClassifier(strategy="most_frequent")` — always predicts `TV-MA`.
2. **Logistic Regression:** `LogisticRegression(max_iter=3000)`
3. **Decision Tree:** `DecisionTreeClassifier(random_state=42)`
4. **Random Forest:** `RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)`
5. **K-Nearest Neighbors (KNN):** `KNeighborsClassifier(n_neighbors=15)`
6. **Support Vector Machine (SVM):** `SVC(random_state=42)`
7. **Naive Bayes:** `BernoulliNB()` — chosen to suit the binary multi-label genre and country indicator columns (it thresholds scaled numeric features at their mean).

---

## 14. Model Comparison

Results sorted by **3-fold CV Macro F1** (test metrics shown for reporting only; selection is strictly by CV Macro F1):

| Model | CV Accuracy | CV Macro F1 | CV Weighted F1 | Train Accuracy | Test Accuracy | Test Macro F1 | Test Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest** | 0.5547 | **0.3378** | 0.5342 | 0.9982 | 0.5523 | **0.3565** | 0.5349 |
| Logistic Regression | 0.5496 | 0.3199 | 0.5245 | 0.5736 | 0.5518 | 0.2938 | 0.5266 |
| SVM | 0.5597 | 0.3066 | 0.5232 | 0.6189 | 0.5580 | 0.2959 | 0.5254 |
| Decision Tree | 0.4668 | 0.3008 | 0.4668 | 0.9982 | 0.4664 | 0.3013 | 0.4660 |
| KNN | 0.5217 | 0.2865 | 0.4936 | 0.5935 | 0.5080 | 0.2878 | 0.4861 |
| Naive Bayes (`BernoulliNB`) | 0.4811 | 0.2746 | 0.4720 | 0.4959 | 0.4744 | 0.2658 | 0.4667 |
| Majority Baseline | 0.3648 | 0.0401 | 0.1950 | 0.3648 | 0.3646 | 0.0382 | 0.1948 |

**Key comparison observations:**
- **Random Forest** achieved the highest **CV Macro F1 (0.3378)** and highest **Test Macro F1 (0.3565)** and **Test Weighted F1 (0.5349)**.
- **SVM** achieved slightly higher raw accuracy (**55.80%** test vs. **55.23%** for Random Forest), but much lower Macro F1 (**0.2959** vs. **0.3565**).
- Both **Random Forest** and **Decision Tree** severely overfitted on the training set (**99.82%** training accuracy).
- Every trained model substantially outperformed the majority-class baseline (`0.3646` test accuracy, `0.0382` test Macro F1).

![Model Comparison](Screenshots/04-model-comparison.png)

---

## 15. Hyperparameter Tuning

**Random Forest** was selected for tuning using `GridSearchCV` (`scoring="f1_macro"`, 3-fold stratified CV) over:
- `max_depth`: `[12, 20, None]`
- `min_samples_leaf`: `[1, 3, 8]`
- `class_weight`: `[None, "balanced_subsample"]`

**Best hyperparameters found:**
- `class_weight`: `balanced_subsample`
- `max_depth`: `20`
- `min_samples_leaf`: `3`

**Before vs. After Tuning:**

| Stage | CV Macro F1 | Test Accuracy | Test Macro F1 | Test Weighted F1 |
|---|---:|---:|---:|---:|
| Before tuning (default Random Forest) | 0.3378 | **0.5523 (55.23%)** | **0.3565** | **0.5349** |
| **After tuning** (selected by CV rule) | **0.3696** | 0.5057 (50.57%) | 0.3520 | 0.5079 |

> **Honest tuning outcome:** Hyperparameter tuning improved **cross-validation Macro F1 from 0.3378 to 0.3696 (+0.0318)**, but **did not improve any held-out test metric**. Test accuracy fell by **4.66 percentage points** (`55.23%` → `50.57%`), Test Macro F1 dipped slightly (`0.3565` → `0.3520`), and Test Weighted F1 dropped (`0.5349` → `0.5079`). Because the notebook's selection rule picks the model with higher CV Macro F1, the tuned model became `final_model`. Using `class_weight="balanced_subsample"` shifted emphasis toward minority classes at the expense of accuracy on the largest classes — if overall test accuracy or weighted F1 were the primary objective, the **untuned Random Forest** would be preferable.

---

## 16. Final Model Evaluation

Evaluation of the selected tuned **Random Forest** on the held-out test set (**1,758 titles**):

| Metric | Score |
|---|---:|
| **Accuracy** | **0.5057 (50.57%)** |
| **Macro Precision** | **0.3317** |
| **Macro Recall** | **0.3975** |
| **Macro F1** | **0.3520** |
| **Weighted Precision** | **0.5211** |
| **Weighted Recall** | **0.5057** |
| **Weighted F1** | **0.5079** |
| **Macro F1 (10 classes with ≥10 test rows)** | **0.4328** |

**Per-class classification report (test set):**

| Rating | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `TV-MA` | 0.679 | 0.552 | 0.609 | 641 |
| `TV-14` | 0.497 | 0.529 | 0.512 | 431 |
| `TV-PG` | 0.239 | 0.192 | 0.213 | 172 |
| `R` | 0.471 | 0.606 | 0.530 | 160 |
| `PG-13` | 0.442 | 0.510 | 0.474 | 98 |
| `TV-Y7` | 0.492 | 0.433 | 0.460 | 67 |
| `TV-Y` | 0.494 | 0.672 | 0.569 | 61 |
| `PG` | 0.576 | 0.667 | 0.618 | 57 |
| `TV-G` | 0.093 | 0.091 | 0.092 | 44 |
| `NR` | 0.161 | 0.562 | 0.250 | 16 |
| `G` | 0.500 | 0.750 | 0.600 | 8 |
| `TV-Y7-FV` | 0.000 | 0.000 | 0.000 | 1 |
| `NC-17` | 0.000 | 0.000 | 0.000 | 1 |
| `UR` | 0.000 | 0.000 | 0.000 | 1 |
| **Accuracy** | — | — | **0.506** | **1,758** |
| **Macro avg** | **0.332** | **0.397** | **0.352** | **1,758** |
| **Weighted avg** | **0.521** | **0.506** | **0.508** | **1,758** |

![Final Model Evaluation](Screenshots/06-final-model-evaluation.png)

---

## 17. Confusion Matrix Analysis

The side-by-side confusion matrices display raw counts (left) and row-normalized recall per true class (right), followed by the F1-score per rating class ordered by frequency:

- **Comparatively stronger classes:** `PG` (F1 **0.618**), `TV-MA` (**0.609**), `TV-Y` (**0.569**), `R` (**0.530**), `TV-14` (**0.512**), and `PG-13` (**0.474**). `G` reached **0.600** but has only 8 test samples.
- **Most difficult well-populated classes:** `TV-G` (F1 **0.092**, 44 test rows) and `TV-PG` (F1 **0.213**, 172 test rows), which are frequently confused with broader TV rating classes (`TV-MA`, `TV-14`, `TV-PG`).
- **Adjacent-rating confusion:** Most errors fall on neighboring audience levels — e.g., `TV-14` ↔ `TV-MA`, `PG-13` ↔ `R`, and `TV-Y7` ↔ `TV-Y`.
- **Ultra-rare classes:** `TV-Y7-FV`, `NC-17`, and `UR` each have **1 test row** and scored **0.000**; those single-example scores are statistically unreliable yet heavily penalize Macro F1. Excluding the 4 classes with fewer than 10 test rows lifts Macro F1 from **0.3520** to **0.4328**.
- **Real-world suitability:** With roughly **half of predictions incorrect** (50.57% tuned test accuracy), this model is **not suitable for automatic rating assignment**. It could only assist as a rough suggestion tool for human review.

![Confusion Matrix](Screenshots/05-confusion-matrix.png)

---

## 18. Feature Importance

Permutation importance was computed on the held-out test set using `scoring="f1_weighted"` (`n_repeats=8`, `random_state=42`). Weighted F1 is used because Macro F1 swings wildly when a single rare-class prediction changes.

| Feature | Drop in Weighted F1 |
|---|---:|
| **`listed_in`** | **0.1369** |
| **`country`** | **0.0317** |
| **`movie_minutes`** | **0.0185** |
| `years_to_add` | 0.0066 |
| `release_year` | 0.0002 |
| `year_added` | -0.0004 |
| `country_count` | -0.0007 |
| `title_words` | -0.0016 |
| `tv_seasons` | -0.0033 |
| `has_director` | -0.0052 |
| `month_added` | -0.0052 |
| `genre_count` | -0.0055 |
| `type` | -0.0071 |

**Interpretation:**
- `listed_in` (genres) dominates model reliance, causing a **0.1369** drop in Weighted F1 when shuffled — more than **4×** the next strongest feature (`country`, **0.0317**).
- `movie_minutes` (**0.0185**) and `years_to_add` (**0.0066**) provide smaller positive contributions.
- Values near or below zero indicate that shuffling those features did not hurt test Weighted F1, either because they add noise or because their information is redundant with other inputs (for example, `type` is already implied by genre names and `movie_minutes`/`tv_seasons`).
- Permutation importance describes **what this model relies on**, not causal drivers of real-world ratings.

![Feature Importance](Screenshots/07-feature-importance.png)

---

## 19. Prediction on New Data

The notebook provides a reusable `predict_audience_rating(records, model=None)` helper that validates required fields (`type`, `duration`, `listed_in`), runs raw dictionaries through `engineer_features()`, and returns the predicted rating alongside the top-3 class probabilities (model scores, not calibrated confidence):

| Title | Type | Country | Duration | Genres | Predicted Rating | Top 3 Scores |
|---|---|---|---|---|---|---|
| `Tiny Explorers` | TV Show | Canada | 2 Seasons | Kids' TV | **TV-Y** | `TV-Y (0.50), TV-Y7 (0.35), TV-G (0.10)` |
| `Midnight Contract` | Movie | United States | 118 min | Action & Adventure, Thrillers | **R** | `R (0.50), PG-13 (0.27), TV-MA (0.09)` |
| `The Family Trip` | Movie | India | 135 min | Comedies, Dramas, International Movies | **TV-14** | `TV-14 (0.46), TV-PG (0.22), TV-MA (0.13)` |

---

## 20. Key Findings

1. **Severe imbalance drives difficulty:** A **1,068:1** ratio between `TV-MA` (3,205) and `NC-17`/`UR` (3 each) leaves rare classes essentially untestable and pulls overall Macro F1 down.
2. **Metadata-only performance is modest:** The best models reach **~55% accuracy** before tuning (**~50.6%** after tuning) compared to the **36.46%** majority baseline — clearly better than guessing, yet far from reliable automation.
3. **Tuning improved CV Macro F1 but not test metrics:** `balanced_subsample` class weights raised CV Macro F1 (`0.3378` → `0.3696`) while lowering test accuracy (`55.23%` → `50.57%`), test Macro F1 (`0.3565` → `0.3520`), and test Weighted F1 (`0.5349` → `0.5079`).
4. **Overfitting in tree models:** Default Random Forest and Decision Tree hit **99.82%** training accuracy. Regularizing depth and leaf size reduces overfitting but leaves a notable generalization gap.
5. **Genres carry most predictive signal:** `listed_in` accounts for **0.1369** drop in Weighted F1 under permutation, far ahead of `country` (**0.0317**) and `movie_minutes` (**0.0185**).

---

## 21. Limitations

- **No content data:** Plot descriptions, scripts, transcripts, visuals, and content advisories — which actually determine audience ratings — are absent from the dataset.
- **Unreliable ultra-rare classes:** `TV-Y7-FV` (6), `NC-17` (3), and `UR` (3) have only 1 example each in the test set, making their metrics noisy and unrepresentative.
- **Noisy 3-fold CV Macro F1:** Because the rarest classes have fewer than 3 training examples, fold-level Macro F1 fluctuates substantially, so small differences between models are not meaningful.
- **Non-ordinal / non-rating labels:** `NR` ("Not Rated") and `UR` ("Unrated") reflect missing rating status rather than an audience maturity tier.
- **Random split:** Evaluation uses a random stratified split rather than a chronological split, so generalization to future catalogue additions is not directly measured.
- **Genre-tagging dependence:** The model heavily depends on Netflix's own `listed_in` taxonomy, which may differ on external catalogues.

---

## 22. Future Improvements

- Incorporate **plot descriptions / synopses** using TF-IDF or pretrained language-model embeddings.
- Collect additional labeled examples for under-represented rating classes (`G`, `NR`, `TV-Y7-FV`, `NC-17`, `UR`).
- Separate **movie (MPAA-style)** and **TV (TV Parental Guidelines)** rating tasks into dedicated models.
- Formulate maturity ratings as an **ordinal classification** problem to reflect age ordering (separating `NR`/`UR`).
- Evaluate with a **time-based split** using `date_added` or `release_year`.
- Explore probability calibration and decision-threshold optimization rather than relying only on `class_weight`.

---

## 23. Project Structure

```text
Task-3(Netflix Audience Rating Classification)/
│
├── Netflix_Audience_Rating_Classification.ipynb
├── README.md
│
└── Screenshots/
    ├── 01-dataset-overview.png
    ├── 02-rating-distribution.png
    ├── 03-exploratory-data-analysis.png
    ├── 04-model-comparison.png
    ├── 05-confusion-matrix.png
    ├── 06-final-model-evaluation.png
    └── 07-feature-importance.png
```

---

## 24. Installation and Execution Instructions

1. **Prerequisites:** Python 3.8+ with Jupyter Notebook / JupyterLab (or Google Colab).
2. **Install dependencies:**
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
   ```
3. **Dataset placement:** Place `Dataset.csv` (or `Dataset(1).csv`) in the same working directory as the notebook.
4. **Launch and run the notebook:**
   ```bash
   jupyter notebook Netflix_Audience_Rating_Classification.ipynb
   ```
   Execute all cells sequentially from top to bottom. No external APIs or paid services are required.

---

## 25. Conclusion

This project built an honest, leak-free multiclass classification pipeline over **8,787 Netflix titles** and **14 audience rating categories** using catalogue metadata alone. Among six evaluated algorithms, **Random Forest** achieved the strongest cross-validation Macro F1 (**0.3378**) and held-out test Macro F1 (**0.3565**, **55.23%** accuracy) before tuning, well ahead of the majority-class baseline (**0.0382** Macro F1, **36.46%** accuracy). Hyperparameter tuning (`class_weight="balanced_subsample"`, `max_depth=20`, `min_samples_leaf=3`) raised CV Macro F1 to **0.3696**, but lowered held-out test metrics to **50.57%** accuracy, **0.3520** Macro F1, and **0.5079** Weighted F1 — demonstrating the practical trade-off between boosting rare-class recall and preserving overall accuracy under extreme imbalance. Genre tags (`listed_in`), country, and movie length supply most of the predictive signal, while missing plot/content data and tiny minority classes remain the primary bottlenecks. Because roughly half of predictions remain incorrect, the model is **not suitable for automated rating assignment** and serves instead as a transparent baseline and decision-support prototype.
