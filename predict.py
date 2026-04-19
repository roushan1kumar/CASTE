import joblib
import numpy as np

model = joblib.load("model.pkl")

# example input (encoded values)
sample = np.array([[1, 2, 3, 12345, 500000]])  

result = model.predict(sample)

print("Prediction:", result[0])