import sqlite3
import json
import requests
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)
DB_PATH = OUTPUT_DIR / "hotel_data.db"
HOTEL_CSV = DATA_DIR / "hotel_bookings.csv"
WEATHER_JSON = DATA_DIR / "portugal_weather_2015_2017.json"

# Coordinates for the two hotels in Portugal
LOCATIONS = {
    "City Hotel": {"city": "Lisbon", "lat": 38.7223, "lon": -9.1393},
    "Resort Hotel": {"city": "Faro (Algarve)", "lat": 37.0194, "lon": -7.9322},
}


def fetch_weather_json():
    """Fetch historical daily weather from Open-Meteo API and save as JSON."""
    if WEATHER_JSON.exists():
        print(f"Weather file already exists: {WEATHER_JSON}")
        with open(WEATHER_JSON, "r", encoding="utf-8") as f:
            return json.load(f)

    all_weather = {}
    url = "https://archive-api.open-meteo.com/v1/archive"

    for hotel_name, info in LOCATIONS.items():
        params = {
            "latitude": info["lat"],
            "longitude": info["lon"],
            "start_date": "2015-07-01",
            "end_date": "2017-08-31",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,windspeed_10m_max",
            "timezone": "Europe/Lisbon",
        }
        print(f"Fetching weather for {hotel_name} ({info['city']})...")
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        all_weather[hotel_name] = resp.json()

    with open(WEATHER_JSON, "w", encoding="utf-8") as f:
        json.dump(all_weather, f, indent=2)
    print(f"Saved weather JSON to {WEATHER_JSON}")
    return all_weather


def build_weather_df(raw_weather):
    """Flatten Open-Meteo JSON into a clean DataFrame."""
    frames = []
    for hotel_id, (hotel_name, payload) in enumerate(raw_weather.items(), start=1):
        daily = payload["daily"]
        df_w = pd.DataFrame({
            "hotel_id": hotel_id,
            "date": daily["time"],
            "temp_max": daily["temperature_2m_max"],
            "temp_min": daily["temperature_2m_min"],
            "precipitation": daily["precipitation_sum"],
            "wind_max": daily["windspeed_10m_max"],
        })
        frames.append(df_w)
    weather_df = pd.concat(frames, ignore_index=True)
    weather_df = weather_df.fillna(0)
    return weather_df


def clean_bookings_df(csv_path):
    """Load and clean hotel_bookings.csv using pandas."""
    df = pd.read_csv(csv_path)

    # 1. Remove exact duplicate rows
    df = df.drop_duplicates().copy()

    # 2. Fill missing values
    df["children"] = df["children"].fillna(0).astype(int)
    df["country"] = df["country"].fillna("UNK")
    df["agent"] = df["agent"].fillna(0).astype(int)
    df["company"] = df["company"].fillna(0).astype(int)

    # 3. Create clean arrival_date (YYYY-MM-DD) for joining with weather
    month_map = {
        "January": 1, "February": 2, "March": 3, "April": 4,
        "May": 5, "June": 6, "July": 7, "August": 8,
        "September": 9, "October": 10, "November": 11, "December": 12,
    }
    df["arrival_month_num"] = df["arrival_date_month"].map(month_map)
    df["arrival_date"] = pd.to_datetime(
        dict(
            year=df["arrival_date_year"],
            month=df["arrival_month_num"],
            day=df["arrival_date_day_of_month"],
        )
    ).dt.strftime("%Y-%m-%d")

    # 4. Feature engineering
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]

    # 5. Remove invalid bookings (0 guests or negative ADR)
    df = df[(df["total_guests"] > 0) & (df["adr"] >= 0)].copy()

    # 6. Map hotel name to foreign key hotel_id
    hotel_id_map = {"City Hotel": 1, "Resort Hotel": 2}
    df["hotel_id"] = df["hotel"].map(hotel_id_map)

    return df


def create_sqlite_db(weather_df, bookings_df):
    """Create normalized SQLite database with hotels, weather, and bookings."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("DROP TABLE IF EXISTS bookings;")
    cur.execute("DROP TABLE IF EXISTS weather;")
    cur.execute("DROP TABLE IF EXISTS hotels;")

    cur.execute("""
        CREATE TABLE hotels (
            hotel_id INTEGER PRIMARY KEY,
            hotel_name TEXT NOT NULL,
            city TEXT NOT NULL,
            latitude REAL,
            longitude REAL
        );
    """)

    cur.execute("""
        CREATE TABLE weather (
            hotel_id INTEGER,
            date TEXT,
            temp_max REAL,
            temp_min REAL,
            precipitation REAL,
            wind_max REAL,
            PRIMARY KEY (hotel_id, date),
            FOREIGN KEY (hotel_id) REFERENCES hotels(hotel_id)
        );
    """)

    cur.execute("""
        CREATE TABLE bookings (
            booking_id INTEGER PRIMARY KEY AUTOINCREMENT,
            hotel_id INTEGER,
            arrival_date TEXT,
            is_canceled INTEGER,
            lead_time INTEGER,
            total_nights INTEGER,
            total_guests INTEGER,
            adults INTEGER,
            children INTEGER,
            babies INTEGER,
            country TEXT,
            market_segment TEXT,
            deposit_type TEXT,
            customer_type TEXT,
            adr REAL,
            total_of_special_requests INTEGER,
            previous_cancellations INTEGER,
            FOREIGN KEY (hotel_id) REFERENCES hotels(hotel_id)
        );
    """)

    # Insert hotels
    hotels_rows = [
        (1, "City Hotel", "Lisbon", 38.7223, -9.1393),
        (2, "Resort Hotel", "Faro (Algarve)", 37.0194, -7.9322),
    ]
    cur.executemany(
        "INSERT INTO hotels VALUES (?, ?, ?, ?, ?);", hotels_rows
    )

    # Insert weather
    weather_df.to_sql("weather", conn, if_exists="append", index=False)

    # Insert bookings (NOTE: reservation_status & reservation_status_date dropped for leakage!)
    booking_cols = [
        "hotel_id", "arrival_date", "is_canceled", "lead_time",
        "total_nights", "total_guests", "adults", "children", "babies",
        "country", "market_segment", "deposit_type", "customer_type",
        "adr", "total_of_special_requests", "previous_cancellations",
    ]
    bookings_df[booking_cols].to_sql("bookings", conn, if_exists="append", index=False)

    conn.commit()
    print(f"Database created successfully: {DB_PATH}")

    # Run 3 sample SQL queries to verify
    print("\n--- SQL Check 1: Cancellation Rate by Hotel ---")
    print(pd.read_sql_query("""
        SELECT h.hotel_name,
               COUNT(*) AS total_bookings,
               ROUND(AVG(b.is_canceled) * 100, 2) AS cancel_rate_pct
        FROM bookings b
        JOIN hotels h ON b.hotel_id = h.hotel_id
        GROUP BY h.hotel_name;
    """, conn))

    print("\n--- SQL Check 2: Rainy vs Dry Days Cancellation Rate ---")
    print(pd.read_sql_query("""
        SELECT CASE WHEN w.precipitation > 1.0 THEN 'Rainy (>1mm)' ELSE 'Dry' END AS weather_type,
               COUNT(*) AS total_bookings,
               ROUND(AVG(b.is_canceled) * 100, 2) AS cancel_rate_pct
        FROM bookings b
        JOIN weather w ON b.hotel_id = w.hotel_id AND b.arrival_date = w.date
        GROUP BY weather_type;
    """, conn))

    print("\n--- SQL Check 3: Top 5 Countries by Bookings ---")
    print(pd.read_sql_query("""
        SELECT country, COUNT(*) AS bookings, ROUND(AVG(is_canceled) * 100, 2) AS cancel_rate_pct
        FROM bookings
        GROUP BY country
        ORDER BY bookings DESC
        LIMIT 5;
    """, conn))

    conn.close()


if __name__ == "__main__":
    raw_weather = fetch_weather_json()
    weather_df = build_weather_df(raw_weather)
    bookings_df = clean_bookings_df(HOTEL_CSV)
    create_sqlite_db(weather_df, bookings_df)