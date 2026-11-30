import os
import pickle
try:
    from src.preprocess import df, le_crime
except ImportError:
    from preprocess import df, le_crime
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report

# Clustering into 6 geographic zones
coords = df[["lat", "lon"]]
kmeans = KMeans(n_clusters=6, random_state=42, n_init=10)
df["zone"] = kmeans.fit_predict(coords)

# features & target
X = df[["Latitude", "Longitude", "hour", "day", "month", "zone"]]
y = df["crime_label"]

# split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Balanced Random Forest: handles class imbalance so all crime types are predicted
model = RandomForestClassifier(
    n_estimators=80,
    max_depth=10,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

os.makedirs("model", exist_ok=True)
pickle.dump(model, open("model/model.pkl", "wb"))
pickle.dump(le_crime, open("model/encoder.pkl", "wb"))
pickle.dump(kmeans, open("model/kmeans.pkl", "wb"))

# prediction & evaluation
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred, target_names=le_crime.classes_, zero_division=0))

