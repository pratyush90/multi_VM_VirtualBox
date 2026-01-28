import pickle
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

# 1. Load the standard Iris dataset
# Features: [sepal_length, sepal_width, petal_length, petal_width]
data = load_iris()
X, y = data.data, data.target

# 2. Train a Random Forest Classifier
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X, y)

# 3. Save the model AND the class names (for human-readable output)
# We save a dictionary containing both the model and the target names
artifact = {
    "model": clf,
    "class_names": data.target_names
}

with open("model.pkl", "wb") as f:
    pickle.dump(artifact, f)

print("Success! 'model.pkl' created.")
print(f"Model expects 4 inputs. Classes: {data.target_names}")