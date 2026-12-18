# Hotel Booking Cancellation Predictor & Guest Segmentation

**Course:** Data Mining and Storage — Final Project  
**Team:** [Your Name] & [Teammate's Name]

An end-to-end data system that collects real hotel booking and weather data, cleans and stores it in a normalized SQLite database, applies two data-mining tasks (Classification and Clustering), and presents the results in an interactive Streamlit dashboard.

---

## 1. Data Sources (2 Formats)
1. **Hotel Booking Demand (`CSV`):** Real booking records (2015–2017) from a City Hotel (Lisbon) and a Resort Hotel (Algarve/Faro) in Portugal.
   - Place the downloaded file at `data/hotel_bookings.csv`.
2. **Open-Meteo Historical Weather API (`JSON`):** Daily weather data (`temp_max`, `temp_min`, `precipitation`, `wind_max`) for Lisbon and Faro, fetched automatically by `1_build_db.py` and saved to `data/portugal_weather_2015_2017.json`.

---

## 2. Database Design (SQLite)
All cleaned data is stored in `hotel_data.db` across 3 normalized tables:
- `hotels` (`hotel_id` PK, `hotel_name`, `city`, `latitude`, `longitude`)
- `weather` (`hotel_id` PK/FK, `date` PK, `temp_max`, `temp_min`, `precipitation`, `wind_max`)
- `bookings` (`booking_id` PK, `hotel_id` FK, `arrival_date`, `is_canceled`, `lead_time`, `total_nights`, `total_guests`, `adr`, `market_segment`, `deposit_type`, `customer_type`, etc.)

---

## 3. Data Mining Tasks & Results

### Data Leakage Check
- Dropped `reservation_status` and `reservation_status_date` before training (they directly reveal whether a booking was canceled).
- Split data into train/test (80/20 stratified) **before** scaling or one-hot encoding using scikit-learn `Pipeline`.

### Task 1: Binary Classification (`is_canceled`)
| Model | Accuracy | F1-Score (Canceled) |
| :--- | :---: | :---: |
| Baseline (Majority Class) | 0.7248 | 0.0000 |
| Logistic Regression | 0.7758 | 0.4475 |
| **Random Forest (Selected)** | **0.7990** | **0.5543** |

### Task 2: Guest Clustering (K-Means, `k = 3`)
- **Baseline (Random Clusters) Silhouette Score:** `-0.0047`
- **K-Means Silhouette Score:** `0.2373`
- **Guest Profiles:**
  - **Cluster 0 — Last-Minute Budget / Solo Travelers:** ~35 days lead time, 2.6 nights, €83.58 ADR, **22% cancellation rate**
  - **Cluster 1 — Early-Bird Long-Stay Planners:** ~195 days lead time, 6.1 nights, €96.26 ADR, **37% cancellation rate**
  - **Cluster 2 — High-Spending Families / Groups:** ~65 days lead time, 3.5 nights, €157.07 ADR, **29% cancellation rate**

---

## 4. How to Run the Project

### Step 1: Install dependencies
```bash
pip install -r requirements.txt