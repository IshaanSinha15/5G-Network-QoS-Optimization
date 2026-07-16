import pandas as pd
from sqlalchemy import create_engine
import urllib

# ==========================================
# SQL Server Details
# ==========================================

SERVER = "ISHAANSINHA"
DATABASE = "Network_slice"

params = urllib.parse.quote_plus(
    f"DRIVER={{ODBC Driver 17 for SQL Server}};"
    f"SERVER={SERVER};"
    f"DATABASE={DATABASE};"
    f"Trusted_Connection=yes;"
)

engine = create_engine(
    f"mssql+pyodbc:///?odbc_connect={params}"
)

tables = [
    "network_dataset",
    "optimization_network_dataset",
    "final_ai_results"
]

for table in tables:
    print(f"Exporting {table}...")

    df = pd.read_sql(f"SELECT * FROM dbo.{table}", engine)

    df.to_csv(f"{table}.csv", index=False)

    print(f"✓ Saved {table}.csv ({len(df)} rows)")

print("\nAll datasets exported successfully!")