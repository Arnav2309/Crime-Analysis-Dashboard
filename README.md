# Crime Analysis Dashboard — Los Angeles

## Overview

The Crime Analysis Dashboard is a machine learning-based web application developed to analyze crime patterns across Los Angeles. It combines data analytics, geospatial visualization, and predictive modeling to provide insights into crime distribution, temporal trends, and geographical hotspots.

The application allows users to explore historical crime records through interactive visualizations and predict potential crime categories based on geographical and temporal information.

**Technologies:** Python, Streamlit, Scikit-Learn, Pandas, Plotly, Folium

## Features

### 1. Crime Analytics and Data Visualization

- Displays key statistics, including total incidents, unique crime categories, frequently reported crimes, and active geographical zones.
- Visualizes monthly crime trends using interactive line charts.
- Provides crime category distributions through interactive donut charts.
- Compares crime distributions across geographical zones using stacked bar charts.
- Includes an interactive data browser with zone-level filtering.

### 2. Geospatial Crime Analysis

- **Crime Distribution Map:** Displays approximately 20,000 crime records across Los Angeles, categorized using different colors for easier identification.
- **Crime Density Heatmap:** Visualizes crime concentration across geographical locations to identify potential hotspots.
- Supports interactive map exploration and category-based filtering.

### 3. Machine Learning-Based Crime Prediction

- Uses a pre-trained Random Forest Classifier to predict the most probable crime category.
- Accepts geographical and temporal inputs, including latitude, longitude, hour, day, and month.
- Incorporates K-Means clustering to divide geographical locations into six zones.
- Provides historical context and safety-related information based on prediction results.

## Machine Learning Architecture

| Component | Description |
|---|---|
| Classification Algorithm | Random Forest Classifier |
| Number of Estimators | 200 |
| Maximum Tree Depth | 20 |
| Clustering Algorithm | K-Means |
| Number of Clusters | 6 |
| Input Features | Latitude, Longitude, Hour, Day, Month, Zone |
| Prediction Target | Crime Category |
| Dataset Size | Approximately 20,000 incident records |

### Crime Categories

The prediction model works with the following crime classifications:

- Property Crimes
- Violent Crimes
- Crimes Against Public Order
- Fraud

## Project Structure

```text
Crime-Analysis-Dashboard/
│
├── data/
│   └── crime_data.csv
│
├── model/
│   ├── model.pkl
│   └── encoder.pkl
│
├── src/
│   ├── preprocess.py
│   └── train.py
│
├── app.py
├── .gitignore
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.9 or later
- Git
- pip package manager

### 1. Clone the Repository

```bash
git clone https://github.com/Arnav2309/Crime-Analysis-Dashboard.git
```

### 2. Navigate to the Project Directory

```bash
cd Crime-Analysis-Dashboard
```

### 3. Install Dependencies

```bash
pip install streamlit pandas numpy scikit-learn plotly folium streamlit-folium
```

### 4. Run the Application

```bash
python -m streamlit run app.py
```

### 5. Access the Dashboard

Open the following URL in your browser:

```text
http://localhost:8501
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application development |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Scikit-Learn | Machine learning and clustering |
| Random Forest | Crime category prediction |
| K-Means | Geographical zone clustering |
| Plotly | Interactive data visualization |
| Folium | Geospatial mapping |
| Streamlit-Folium | Integration of interactive maps with Streamlit |

## Applications

- Analysis of historical crime patterns.
- Identification of geographical crime hotspots.
- Exploration of crime trends across different time periods.
- Machine learning-based crime category prediction.
- Data-driven exploration of geographical crime distribution.

## Author

**Arnav**

GitHub: [Arnav2309](https://github.com/Arnav2309)

---

*This project is intended for educational and analytical purposes. Predictions represent patterns learned from historical data and should not be treated as definitive assessments of future criminal activity or individual safety.*