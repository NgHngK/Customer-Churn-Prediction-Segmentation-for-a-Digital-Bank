from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" 

def load_data(file_name: str) -> pd.DataFrame:
    '''Enter the name of the file to load the dataset (e.g. "customer_complaints_clean.csv")'''
    FILE_PATH = DATA_PATH / file_name
    if not FILE_PATH.is_file():
        raise FileNotFoundError("Not Found Dataset")
    return pd.read_csv(FILE_PATH)

