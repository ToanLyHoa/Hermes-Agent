import pytest
import pandas as pd
from pathlib import Path
from pandas import DataFrame

from hermes.data import DFManager

# --- Test Cases ---


def test_load_valid_csv(tmp_path: Path, sample_csv_content: str) -> None:
    # sample_csv_content: str

    d: Path = tmp_path / "data"
    d.mkdir()
    p: Path = d / "test_data.csv"
    p.write_text(sample_csv_content, encoding="utf-8")

    manager: DFManager = DFManager(str(p))
    df: DataFrame = manager.get_dataframe()

    assert not df.empty
    assert len(df) == 3
    assert "route" in df.columns
    assert pd.api.types.is_datetime64_any_dtype(df["date"])


def test_data_info_format(tmp_path: Path, sample_csv_content: str) -> None:
    p: Path = tmp_path / "test_info.csv"
    p.write_text(sample_csv_content, encoding="utf-8")

    manager: DFManager = DFManager(str(p))
    info_text: str = manager.data_info()

    assert "### Dataset Schema:" in info_text
    assert "### Sample Data (First 3 rows):" in info_text
    assert "- delivery_time: float64" in info_text


def test_file_not_found() -> None:
    with pytest.raises(FileNotFoundError):
        DFManager("path/to/non_existent_file.csv")


def test_empty_file(tmp_path: Path) -> None:
    p: Path = tmp_path / "empty.csv"
    p.write_text("", encoding="utf-8")

    with pytest.raises(ValueError) as excinfo:
        DFManager(str(p))
    assert "Error reading CSV file" in str(excinfo.value)
