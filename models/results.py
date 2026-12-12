from pathlib import Path
import json

import pandas as pd


PATH = Path(__file__).resolve().parent / 'results.json'


def save_results(section, result):
    results = {}

    if PATH.exists():
        results = json.loads(PATH.read_text(encoding='utf-8'))

    results[section] = result

    PATH.write_text(pd.Series(results).to_json(indent=2, force_ascii=False), encoding='utf-8')
