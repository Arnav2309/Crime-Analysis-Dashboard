import pandas as pd

df = pd.read_csv("data/crime_data.csv")

# Filter valid coordinates and drop missing critical values
df = df.dropna(subset=["Latitude", "Longitude", "Time_Occurred", "Date_Reported", "Crime_Category"]).copy()
df = df[(df["Latitude"] > 33.0) & (df["Latitude"] < 35.0) & 
        (df["Longitude"] > -119.5) & (df["Longitude"] < -117.0)].copy()

# Extract REAL hour from Time_Occurred (e.g., 1830.0 -> 18, 205.0 -> 2)
df["hour"] = (df["Time_Occurred"] // 100).astype(int)

df["Date"] = pd.to_datetime(df["Date_Reported"])
df["day"] = df["Date"].dt.dayofweek
df["month"] = df["Date"].dt.month
df["year"] = df["Date"].dt.year
df["is_weekend"] = df["day"].apply(lambda x: 1 if x >= 5 else 0)

from sklearn.preprocessing import LabelEncoder
le_crime = LabelEncoder()
df["crime_label"] = le_crime.fit_transform(df["Crime_Category"])

df["lat"] = df["Latitude"]
df["lon"] = df["Longitude"]




