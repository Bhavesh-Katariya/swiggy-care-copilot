import pandas as pd


def build_features(df):
    df = df.copy()
    order_dt = pd.to_datetime(df["order_date"])
    df["order_month"] = order_dt.dt.month
    df["order_dayofweek"] = order_dt.dt.day_of_week
    df["is_weekend"] = order_dt.dt.day_of_week >= 5
    df["delay_min"] = df["actual_delivery_min"] - df["promised_eta_min"]
    df["delay_ratio"] = df["delay_min"] / df["promised_eta_min"]
    df["value_per_item"] = df["order_value_inr"] / df["items_count"]
    df["distance_band"] = pd.cut(
        df["delivery_distance_km"],
        bins=[0, 3, 6, 10, float("inf")],
        labels=["short", "medium", "long", "very_long"],
        include_lowest=True,
    )
    df["membership_level_code"] = df["membership_level"].map(
        {"Basic": 0, "Silver": 1, "Gold": 2}
    )
    df = pd.get_dummies(
        df,
        columns=["city_tier", "cuisine_category", "payment_mode", "weather"],
        dtype=int,
    )
    return df
