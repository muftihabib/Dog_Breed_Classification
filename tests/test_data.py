import json
import os

import pandas as pd
import pytest


@pytest.mark.skipif(not os.path.exists("data/labels.csv"), reason="dataset missing")
def test_labels_csv_is_clean():
    df = pd.read_csv("data/labels.csv")
    assert list(df.columns) == ["id", "breed"]
    assert df.isna().sum().sum() == 0 and not df["id"].duplicated().any()
    assert df["breed"].nunique() == 120


def test_breeds_file_matches_model_classes():
    breeds = json.load(open("models/breeds.json"))
    assert len(breeds) == 120 and breeds == sorted(breeds)
