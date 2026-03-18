import pickle
import numpy as np

# Load model
model = pickle.load(open("models/model.pkl", "rb"))
scaler = pickle.load(open("models/scaler.pkl", "rb"))

print("Enter 22 feature values separated by comma:")

data = input(">> ")
data = list(map(float, data.split(",")))

data = np.array(data).reshape(1, -1)
data = scaler.transform(data)

prediction = model.predict(data)

if prediction[0] == 1:
    print("⚠ Parkinson's Detected")
else:
    print("✅ Healthy Person")