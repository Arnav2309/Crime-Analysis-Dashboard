# 🚔 Crime Analysis Dashboard — Los Angeles

An end-to-end Machine Learning web application and data visualization dashboard for analyzing Los Angeles crime patterns and predicting crime categories based on spatio-temporal features.

Built with **Streamlit**, **Scikit-Learn**, **Folium**, and **Plotly**.

---

## 🌟 Key Features

- **📊 High-Level Overview & Analytics:**
  - Metric cards for total incidents, unique categories, top crime, and active zones.
  - Interactive monthly crime trend line charts and category breakdown donut charts.
  - Stacked bar charts showing crime distributions across geographic zones.
  - Interactive tabular data browser with zone-level filtering.

- **🗺️ Interactive Geospatial Maps:**
  - **📍 Crime Dot Map:** Visualizes ~20,000 crime records color-coded by category with custom legends and category filtering.
  - **🔥 Crime Density Heat Map:** Folium-based dynamic heat map showing real-time crime concentration hotspots from low density (blue) to high density (red).

- **🤖 Machine Learning Crime Predictor:**
  - Pre-trained **Random Forest Classifier** predicting the most probable crime category for any given coordinate, hour, day of the week, and month.
  - Provides safety guidance and historical context based on the predicted category.
  - State persistence prevents prediction results from disappearing on re-renders.

---

## 📁 Project Structure

```
Crime-Analysis-Dashboard/
│
├── data/
│   └── crime_data.csv        # 20,000 Los Angeles crime records
│
├── model/
│   ├── model.pkl             # Pre-trained Random Forest classifier
│   └── encoder.pkl           # LabelEncoder for crime category mappings
│
├── src/
│   ├── preprocess.py         # Data cleaning and feature engineering pipeline
│   └── train.py              # K-Means clustering and Random Forest training script
│
├── app.py                    # Multi-page Streamlit dashboard application
├── .gitignore                # Git ignore rules for clean repository state
└── README.md                 # Project documentation
```

---

## 🧠 Machine Learning Architecture

| Component | Detail |
|---|---|
| **Classifier** | Random Forest Classifier (`n_estimators=200`, `max_depth=20`) |
| **Clustering** | K-Means Clustering (`n_clusters=6`) for geographic zone discretization |
| **Input Features** | `Latitude`, `Longitude`, `hour` (0–23), `day` (0–6), `month` (1–12), `zone` (0–5) |
| **Target Output** | `Crime_Category` (Property Crimes, Violent Crimes, Crimes against Public Order, Fraud) |
| **Dataset Size** | 20,000 incident reports from LAPD open data |

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/mohit-s30/Crime-Analysis-Dashboard.git
cd Crime-Analysis-Dashboard
```

### 2. Install Dependencies
```bash
pip install streamlit pandas scikit-learn plotly folium streamlit-folium
```

*(Optional: If Git LFS is required for the pre-trained model file)*
```bash
git lfs install
git lfs pull
```

### 3. Run the Dashboard
```bash
python -m streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🛠️ Tech Stack

- **Frontend & App Framework:** [Streamlit](https://streamlit.io/)
- **Data Manipulation:** [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/)
- **Machine Learning:** [Scikit-Learn](https://scikit-learn.org/)
- **Visualizations:** [Plotly Express](https://plotly.com/python/), [Folium](https://python-visualization.github.io/folium/), [Streamlit-Folium](https://github.com/randyzwitch/streamlit-folium)

---

## 👤 Author

- GitHub: [@mohit-s30](https://github.com/mohit-s30)
