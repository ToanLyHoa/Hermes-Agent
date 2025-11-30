from hermes.regression import xgboost


def test_xgboost() -> None:

    model = xgboost.AutoFeatureXGB(csv_path="data/shipment_1000.csv")
    model.evaluate()
    preds = model.predict_next_7_days()
    assert len(preds) == 7
