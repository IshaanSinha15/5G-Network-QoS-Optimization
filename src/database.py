import pandas as pd

from sqlalchemy import create_engine
from urllib.parse import quote_plus

from src.config import (
    NETWORK_DATASET_TABLE,
    OPTIMIZATION_NETWORK_DATASET_TABLE,
    SQL_ENCRYPT,
    SQL_DATABASE,
    SQL_DRIVER,
    SQL_SERVER,
    SQL_TRUST_SERVER_CERTIFICATE,
    TRUSTED_CONNECTION,
)


class DatabaseManager:
    def __init__(self):
        odbc_connection_string = ";".join(
            [
                f"DRIVER={{{SQL_DRIVER}}}",
                f"SERVER={SQL_SERVER}",
                f"DATABASE={SQL_DATABASE}",
                f"Trusted_Connection={TRUSTED_CONNECTION}",
                f"Encrypt={SQL_ENCRYPT}",
                f"TrustServerCertificate={SQL_TRUST_SERVER_CERTIFICATE}",
            ]
        )

        connection_url = (
            "mssql+pyodbc:///?odbc_connect=" + quote_plus(odbc_connection_string)
        )

        self.engine = create_engine(
            connection_url,
            fast_executemany=True,
        )

    def load_network_dataset(self):
        print()
        print("Reading Network Dataset...")

        query = f"""
        SELECT *
        FROM {NETWORK_DATASET_TABLE}
        """

        df = pd.read_sql(query, self.engine)

        print(f"Rows : {len(df)}")
        print(f"Columns : {len(df.columns)}")

        return df

    @staticmethod
    def _split_table_identifier(table_identifier: str):
        cleaned = table_identifier.strip().strip("[]")

        if "." not in cleaned:
            return None, cleaned

        schema, table = cleaned.split(".", 1)
        return schema.strip("[]"), table.strip("[]")

    def load_training_dataset(self):
        return self.load_network_dataset()

    def save_optimized_network_dataset(self, df):
        print()
        print("Writing Optimized Network Dataset...")

        schema, table_name = self._split_table_identifier(
            OPTIMIZATION_NETWORK_DATASET_TABLE
        )

        df.to_sql(
            table_name,
            self.engine,
            schema=schema,
            if_exists="replace",
            index=False,
        )

        print("Done.")

    def save_optimization_dataset(self, df):
        self.save_optimized_network_dataset(df)

    def close(self):
        self.engine.dispose()