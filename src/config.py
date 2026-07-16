"""Project configuration for the 5G network QoS optimizer."""

from pathlib import Path
import os


def _load_dotenv_file() -> None:
	env_path = Path(__file__).resolve().parents[1] / ".env"

	if not env_path.exists():
		return

	for raw_line in env_path.read_text(encoding="utf-8").splitlines():
		line = raw_line.strip()

		if not line or line.startswith("#") or "=" not in line:
			continue

		key, value = line.split("=", 1)
		key = key.strip()
		value = value.strip().strip('"').strip("'")

		if key and key not in os.environ:
			os.environ[key] = value


_load_dotenv_file()


# SQL Server
SQL_DRIVER = os.getenv("SQL_DRIVER", "ODBC Driver 17 for SQL Server")
SQL_SERVER = os.getenv("SQL_SERVER", "ISHAANSINHA")
SQL_DATABASE = os.getenv("SQL_DATABASE", "Network_slice")
TRUSTED_CONNECTION = os.getenv("TRUSTED_CONNECTION", "yes")
SQL_ENCRYPT = os.getenv("SQL_ENCRYPT", "yes")
SQL_TRUST_SERVER_CERTIFICATE = os.getenv("SQL_TRUST_SERVER_CERTIFICATE", "yes")

# Table names
TRAINING_TABLE = os.getenv("TRAINING_TABLE", "dbo.network_dataset")
OPTIMIZATION_TABLE = os.getenv(
	"OPTIMIZATION_TABLE",
	"dbo.optimization_network_dataset",
)

# Preferred aliases used by the optimizer modules
NETWORK_DATASET_TABLE = TRAINING_TABLE
OPTIMIZATION_NETWORK_DATASET_TABLE = OPTIMIZATION_TABLE

# Optimization
TOTAL_CAPACITY = float(os.getenv("TOTAL_CAPACITY", "100.0"))
EPSILON = float(os.getenv("EPSILON", "1e-6"))
SOLVER = os.getenv("SOLVER", "SLSQP")
RESOURCE_SENSITIVITY = 2.0

# Miscellaneous
RANDOM_STATE = 42
ROUND_DECIMALS = 4