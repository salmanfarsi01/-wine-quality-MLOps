import requests
import random
import time

# The URL of your running Docker app
url = "http://localhost:8000/predict"

print(f"Sending traffic to {url}...")
print("Press CTRL+C to stop.")

while True:
    # Random wine data
    data = {
        "fixed_acidity": 7.4, 
        "volatile_acidity": random.uniform(0.1, 1.5), 
        "citric_acid": 0.0,
        "residual_sugar": 1.9, 
        "chlorides": 0.076, 
        "free_sulfur_dioxide": 11.0,
        "total_sulfur_dioxide": 34.0, 
        "density": 0.9978, 
        "pH": 3.51,
        "sulphates": 0.56, 
        "alcohol": random.uniform(8.0, 15.0)
    }

    try:
        response = requests.post(url, json=data)
        print(f"Status: {response.status_code} | Prediction: {response.json()}")
    except Exception as e:
        print("Error:", e)
    
    # Wait a bit between requests
    time.sleep(0.5)