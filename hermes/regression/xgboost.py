import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from datetime import timedelta
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from itertools import combinations
import random


class AutoFeatureXGB:
    """
    AutoFeatureXGB(csv_path).predict_next_7_days()

    - Automatic Feature Engineering + Selection + XGBoost Regression for Shipment Delay Prediction
    """

    def __init__(
        self,
        raw_df: pd.DataFrame,
        test_size: float = 0.2,
        max_combinations: int = 10,
        random_state: int = 42,
    ):
        self.test_size = test_size
        self.raw_df = raw_df
        self.df = None
        self.selected_features = []
        self.model = None
        self.feature_report = {}
        self.max_combinations = max_combinations
        self.random_state = random_state

        self._prepare_data()
        self._select_best_feature_combination()
        self._train()

    # -------------------- 1) CLEANING + FEATURE ENGINEERING --------------------
    def _prepare_data(self):
        df = self.raw_df.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date")

        df["delay_minutes"] = df["delay_minutes"].fillna(0)
        df["day_of_week"] = df["date"].dt.weekday
        df["delay_7d_avg"] = (
            df["delay_minutes"].rolling(7).mean().fillna(method="bfill")
        )

        for col in ["route", "warehouse", "delay_reason"]:
            if col in df:
                df[col] = df[col].astype("category").cat.codes

        self.df = df

    # -------------------- 2) TRY MULTIPLE FEATURE COMBINATIONS --------------------
    def _select_best_feature_combination(self):
        df = self.df
        numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
        numeric_features.remove("delay_minutes")

        X = df[numeric_features]
        y = df["delay_minutes"]

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=self.test_size, shuffle=False
        )

        all_combinations = []
        n_features = len(numeric_features)

        # tạo danh sách tổ hợp từ 1 feature đến tất cả feature
        for r in range(1, n_features + 1):
            combos = list(combinations(numeric_features, r))
            all_combinations.extend(combos)

        # nếu quá nhiều tổ hợp, chọn ngẫu nhiên max_combinations
        if len(all_combinations) > self.max_combinations:
            random.seed(self.random_state)
            all_combinations = random.sample(all_combinations, self.max_combinations)

        best_rmse = float("inf")
        best_features = []
        report = {}

        for combo in all_combinations:
            model = XGBRegressor(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="reg:squarederror",
            )
            model.fit(X_train[list(combo)], y_train)
            y_pred = model.predict(X_val[list(combo)])
            rmse = np.sqrt(mean_squared_error(y_val, y_pred))
            mae = mean_absolute_error(y_val, y_pred)
            report[combo] = {"RMSE": rmse, "MAE": mae}

            if rmse < best_rmse:
                best_rmse = rmse
                best_features = list(combo)

        self.selected_features = best_features
        self.feature_report = report

    # -------------------- 3) TRAIN FINAL MODEL --------------------
    def _train(self):
        df = self.df
        X = df[self.selected_features]
        y = df["delay_minutes"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, shuffle=False
        )

        self.model = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
        )
        self.model.fit(X_train, y_train)

        self.X_test = X_test
        self.y_test = y_test

    # -------------------- 4) EVALUATE ACCURACY --------------------
    def evaluate(self):
        if self.model is None:
            raise ValueError("Model not trained yet.")

        y_pred = self.model.predict(self.X_test)
        rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
        mae = mean_absolute_error(self.y_test, y_pred)

        return {"RMSE": rmse, "MAE": mae}

    # -------------------- 5) PREDICT NEXT 7 DAYS --------------------
    def predict_next_7_days(self):
        if self.model is None:
            raise ValueError("Model not trained yet.")

        df = self.df.copy()
        last_date = df["date"].max()
        last_7_delays = df["delay_minutes"].tail(7).tolist()

        preds = []

        for i in range(1, 8):
            next_date = last_date + timedelta(days=i)
            base_row = df.iloc[-1:].copy()

            if "day_of_week" in self.selected_features:
                base_row["day_of_week"] = next_date.weekday()
            if "delay_7d_avg" in self.selected_features:
                base_row["delay_7d_avg"] = np.mean(last_7_delays)

            X_next = base_row[self.selected_features]
            pred = float(self.model.predict(X_next)[0])
            preds.append(pred)

            last_7_delays.append(pred)
            last_7_delays.pop(0)

        return {
            "selected_features": self.selected_features,
            "daily_predictions": preds,
            "average_next_7_days": float(np.mean(preds)),
        }
