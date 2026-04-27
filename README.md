# Game-Winning-Prediction
Predicts PUBG match win probability using XGBoost with 94% R² accuracy on 4.4M+ player records.
# PUBG Game Winner Prediction
* Overview
A machine learning project that predicts the win placement percentage (winPlacePerc) 
of a PUBG player based on their in-game stats and behavior.

* Dataset
- 4.4 Million+ rows | 29 Features
- Source: PUBG Match Data
- Target Variable: winPlacePerc (0 = last place, 1 = winner)

* Tech Stack
- Python, Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn, XGBoost
- Google Colab T4 GPU

* Project Steps
1. Data Cleaning & Preprocessing
2. Exploratory Data Analysis (EDA)
3. Feature Engineering (headshot_rate, total_distance, etc.)
4. Model Building & Comparison
5. GPU-Accelerated XGBoost Training

* Results
| Model             | MAE   | RMSE  | R² Score |
|-------------------|-------|-------|----------|
| Linear Regression | ~0.15 | ~0.19 | ~0.73    |
| Random Forest     |  —    |  —    | Crashed  |
| XGBoost (GPU)     | ~0.06 | ~0.09 | ~0.94    |

* Best Model: XGBoost
- Trained on Google Colab T4 GPU using device='cuda'
- 94% R² Score — explains 94% of variation in player rankings
- Memory efficient — builds trees sequentially unlike Random Forest

* Key Findings
- walkDistance is the strongest predictor of winning
- Boost item usage strongly correlates with late-game survival
- Random Forest caused RAM overflow (20-30GB needed vs 12GB available)
- Replaced with XGBoost which is faster, lighter, and more accurate

* Challenges Faced
- RAM crash with Random Forest on large dataset → solved with XGBoost
- Division by zero in headshot_rate → handled with np.inf replacement
- Categorical matchType column → solved with One-Hot Encoding
- 4.4M row dataset → solved with 20% stratified sampling
