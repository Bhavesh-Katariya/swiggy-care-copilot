import pandas as pd

def read_orders(path="data/raw/orders.csv"):
    return pd.read_csv(path)


def read_tickets(path="data/raw/tickets.csv"):
    return pd.read_csv(path)
  

def audit_orders(df): 
    return {                               
        "shape": df.shape,                    
        "data_types": df.dtypes,  
        "missing": df.isna().sum(),
        "duplicates": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def clean_orders(df):
    df = df.copy()
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    df["order_date"] = pd.to_datetime(df["order_date"], format="%d-%m-%Y")
    df["restaurant_rating"] = df["restaurant_rating"].fillna(df["restaurant_rating"].median())
    df["customer_age"] = df["customer_age"].fillna(df["customer_age"].median())
    q1 = df["order_value_inr"].quantile(0.25)
    q3 = df["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    df["is_high_value_order"] = (df["order_value_inr"] < lower) | (df["order_value_inr"] > upper)
    return df

