# 🎬 Movie Rating Prediction System

A supervised machine learning pipeline built to predict user movie ratings (`0.5` to `5.0` stars) using the **MovieLens (`ml-latest-small`)** dataset. This project compares a regularized linear baseline (**Ridge Regression**) against a non-linear ensemble model (**Random Forest Regressor**) across multiple evaluation metrics.

---

## 📋 Project Details
* **Course:** B.Tech Computer Engineering (Batch 2023–2027)
* **Submitted To:** Er. Bhuvnesh Kumar
* **Submitted By:**
  * Arpit Mahajan (`2334146`)
  * Aryan Rampal (`2334150`)
  * Dakshit Arora (`2334155`)
  * Devanshu Thakur (`2334157`)

---

## 🎯 Problem Statement
Given historical user-movie interaction triplets $D = \{(u, i, r_{ui}, x_{ui}) \mid u \in U, i \in M\}$, the goal is to learn a regression function $f: x_{ui} \rightarrow \hat{r}_{ui}$ that minimizes prediction error against actual ratings:

$$\min_{\theta} \frac{1}{N} \sum_{k=1}^{N} \left(r_k - f(x_k; \theta)\right)^2$$

Accurately predicting user ratings enables personalized movie recommendations, reduces catalog search friction, and improves platform engagement.

---

## 📊 Dataset & Preprocessing
The repository includes the [MovieLens Latest Small Dataset](https://files.grouplens.org/datasets/movielens/ml-latest-small.zip) in [`ml-latest-small/`](./ml-latest-small) (`100,836` ratings across `9,742` movies; automatically downloaded if removed).

### Data Cleaning & Feature Engineering Pipeline:
1. **Deduplication & Cleanup:** Removed duplicate `(userId, movieId)` pairs and dropped irrelevant `timestamp` columns.
2. **Release Year Extraction:** Parsed release years directly from movie titles (e.g., `Toy Story (1995)` $\rightarrow$ `1995`) and imputed missing values using the median year.
3. **Leakage-Free Train-Test Split:** Performed an **80/20** train-test split (`80,668` train / `20,168` test samples) *prior* to computing historical aggregations to prevent data leakage.
4. **Target Aggregations & Encoding:**
   * Computed historical user metrics (`user_mean`, `user_count`) and movie metrics (`movie_mean`, `movie_count`), falling back to the global training mean for cold-start items/users.
   * Applied one-hot encoding across pipe-separated `genres`, resulting in **25 total engineered features**.

---

## 📈 Exploratory Data Analysis (EDA)
The project includes four visual analyses using `Matplotlib` and `Seaborn`:
1. **Distribution of User Ratings:** Highlights rating skewness concentrated between `3.0` and `4.0` stars.
2. **Top 10 Most Frequently Rated Movies:** Identifies popularity bias among blockbuster titles.
3. **User Activity Distribution:** Demonstrates the long-tail / power-law distribution of ratings per user.
4. **Genre Frequency & Average Ratings:** Analyzes interaction volume and mean ratings across genres (with **War** and **Documentary** leading among genres with $\ge 1,000$ ratings).

---

## 🏆 Model Evaluation & Comparison
Both models were evaluated on the unseen test set with predictions clipped to the valid `[0.5, 5.0]` rating range:

| Model | MAE | RMSE | $R^2$ Score |
| :--- | :---: | :---: | :---: |
| **Ridge Regression (Baseline)** | 0.6865 | 0.8972 | 0.2683 |
| **Random Forest Regressor** ⭐ | **0.6773** | **0.8910** | **0.2783** |

### Key Takeaways:
* **Superior Accuracy:** The **Random Forest Regressor** outperforms the linear baseline across every metric, capturing non-linear conditional interactions between user leniency (`user_mean`), consensus film quality (`movie_mean`), and genre preferences.
* **Key Drivers:** `user_mean` and `movie_mean` serve as the strongest predictive features, supported by interaction counts and release year.

---

## 🛠️ Tech Stack
* **Language:** Python 3
* **Environment:** Google Colab / Jupyter Notebook / Python CLI
* **Libraries:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`

---

## 📂 Repository Structure
```text
movie-rating-prediction/
├── ml-latest-small/               # MovieLens Latest Small dataset CSVs & README
├── Data_Science_Project.ipynb     # Google Colab / Jupyter notebook
├── movie_rating_prediction.py     # Standalone Python script for CLI execution
├── requirements.txt               # Python dependencies
└── README.md                      # Project documentation
```

---

## 🚀 How to Run

### Option 1: Run the Python Script
1. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the pipeline (uses `ml-latest-small/` and saves EDA plots to `outputs/`):
   ```bash
   python movie_rating_prediction.py
   ```
   Pass `--show-plots` if you want to open interactive Matplotlib windows while running.

### Option 2: Run the Notebook
1. Open `Data_Science_Project.ipynb` in **Google Colab** or a local **Jupyter Notebook** environment.
2. Ensure the required libraries are installed:
   ```bash
   pip install -r requirements.txt
   ```
3. Run all cells sequentially.
