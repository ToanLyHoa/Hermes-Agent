import os
import pandas as pd


class DFManager:
    def __init__(self, file_path: str) -> None:
        """
        Args:
            file_path (str): File path csv
        """

        self.file_path = file_path
        self.df = self._load_data()

    def _load_data(self) -> pd.DataFrame:
        """
        Load data and clean data

        Raises:
            FileNotFoundError: _description_
            ValueError: _description_

        Returns:
            pd.DataFrame: dataframe after cleaning
        """
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"File not found at: {self.file_path}")

        try:
            preview_df = pd.read_csv(self.file_path, nrows=0)
            columns = [c.strip() for c in preview_df.columns]
            parse_dates = ["date"] if "date" in columns else False

            df = pd.read_csv(self.file_path, parse_dates=parse_dates)
            df.columns = df.columns.str.strip()
            return df
        except Exception as e:
            raise ValueError(f"Error reading CSV file: {str(e)}")

    def data_info(self) -> str:
        """
        Return schema and sample data info for LLM context
        """
        if self.df is None or self.df.empty:
            return "Dataset is empty."

        # 1. Schema info
        schema_lines = [f"- {col}: {dtype}" for col, dtype in self.df.dtypes.items()]
        schema_str = "\n".join(schema_lines)

        # 2. Sample data
        sample_data_str = self.df.head(3).to_string(index=False)

        return (
            f"### Dataset Schema:\n{schema_str}\n\n"
            f"### Sample Data (First 3 rows):\n{sample_data_str}"
        )

    def get_dataframe(self) -> pd.DataFrame:
        """
        Return dataframe for agent use
        Returns:
            pd.DataFrame: _description_
        """
        return self.df
