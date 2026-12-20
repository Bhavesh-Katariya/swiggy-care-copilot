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

