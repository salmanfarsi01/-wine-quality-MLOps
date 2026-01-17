# src/train.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.metrics import root_mean_squared_error, mean_absolute_error
import joblib
import logging

# Setup Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def run_pipeline():
    # 1. Raw Data
    url = "http://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
    logger.info(f"Downloading data from {url}...")
    data = pd.read_csv(url, sep=";")

    # 2. Data Validation (Basic check)
    if data.isnull().values.any():
        raise ValueError("Data contains null values!")
    
    # 3. Preprocessing & Feature Engineering
    # We define X and y
    X = data.drop(["quality"], axis=1)
    y = data["quality"]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. Model Training Pipeline
    # Standard Scaler = Preprocessing
    # ElasticNet = Model
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', ElasticNet(alpha=0.5, l1_ratio=0.5))
    ])

    logger.info("Training model...")
    pipeline.fit(X_train, y_train)

    # Evaluate
    predictions = pipeline.predict(X_test)
    rmse = root_mean_squared_error(y_test, predictions)
    logger.info(f"Model RMSE: {rmse}")

    # Save Model
    joblib.dump(pipeline, 'model.joblib')
    logger.info("Model saved to model.joblib")

if __name__ == "__main__":
    run_pipeline()