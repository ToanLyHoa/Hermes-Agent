import os
import json
import time
import pandas as pd
import google.generativeai as genai
from typing import Any
from dotenv import load_dotenv

from hermes.agent import HermesAgent, ResultType

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))


# -------------------------
# Agent runner
# -------------------------
hermes_agent = HermesAgent(csv_path="data/eval/shipment_1000.csv")


def infer_hermes_agent(prompt: str) -> Any:
    global hermes_agent
    gen = hermes_agent.generate_response(prompt)

    final_result = None
    for step in gen:
        if step.step_num == "eval" and step.step_result is not None:
            final_result = step.step_result

    return final_result


def normalize_datetime_index(idx: pd.Index) -> pd.Index:
    """
    Convert index to DatetimeIndex if possible.
    If conversion fails, return original index.
    """
    try:
        converted = pd.to_datetime(idx)
        return converted
    except Exception:
        return idx


# -------------------------
# Safe evaluation of code string
# -------------------------
def exec_pandas_code(df: pd.DataFrame, code: str):
    """
    Runs a pandas code string like:
    "df.groupby('route')['delay_minutes'].mean()"

    Returns the evaluated output safely.
    """
    return eval(code, {"df": df, "pd": pd})


# -------------------------
# Comparison helper
# -------------------------
def compare_results(agent_result: Any, truth: Any, tol=1e-6) -> bool:
    """
    Robust comparison for DataFrame, Series, and scalar results.
    """

    # ===============================
    # 1. Convert agent_result DataFrame → Series (if two columns)
    # ===============================
    if isinstance(agent_result, pd.DataFrame) and agent_result.shape[1] == 2:
        # Convert: first column = index, second = values
        key_col = agent_result.columns[0]
        val_col = agent_result.columns[1]
        agent_result = agent_result.set_index(key_col)[val_col]

    # ===============================
    # 2. If both Series
    # ===============================
    if isinstance(agent_result, pd.Series) and isinstance(truth, pd.Series):

        # Normalize datetime index
        agent_result.index = normalize_datetime_index(agent_result.index)
        truth.index = normalize_datetime_index(truth.index)

        # sort indexes to stabilize comparison
        agent_result = agent_result.sort_index()
        truth = truth.sort_index()

        # float comparison
        return (abs(agent_result - truth) < tol).all()

    # ===============================
    # 3. DataFrame vs DataFrame
    # ===============================
    if isinstance(agent_result, pd.DataFrame) and isinstance(truth, pd.DataFrame):
        try:
            pd.testing.assert_frame_equal(agent_result, truth, atol=tol, rtol=tol)
            return True
        except AssertionError:
            return False

    # ===============================
    # 4. Series vs DataFrame (rare case)
    # ===============================
    if isinstance(agent_result, pd.Series) and isinstance(truth, pd.DataFrame):
        if truth.shape[1] == 1:
            truth_series = truth.iloc[:, 0]
            return compare_results(agent_result, truth_series)

    if isinstance(agent_result, pd.DataFrame) and isinstance(truth, pd.Series):
        if agent_result.shape[1] == 1:
            agent_series = agent_result.iloc[:, 0]
            return compare_results(agent_series, truth)

    # ===============================
    # 5. Scalars
    # ===============================
    try:
        return abs(float(agent_result) - float(truth)) < tol
    except:
        return str(agent_result).strip() == str(truth).strip()


# -------------------------
# Main evaluation entry (with timing)
# -------------------------
def run_evaluation(
    json_path="data/eval/eval.json", csv_path="data/eval/shipment_1000.csv"
):
    # Load test cases
    with open(json_path, "r") as f:
        tests = json.load(f)

    # Load dataframe once
    df = pd.read_csv(csv_path)

    total = len(tests)
    correct = 0
    times = []

    print("=== Running Evaluation ===")
    print(f"Total test cases: {total}")
    print("--------------------------------------")

    for i, tc in enumerate(tests, start=1):
        prompt = tc["prompt"]
        code = tc["code"]

        print(f"Test {i}: {prompt}")

        # ----------------------
        # Start timer
        # ----------------------
        start = time.perf_counter()

        # 1. Get agent result
        agent_output = infer_hermes_agent(prompt)
        elapsed = time.perf_counter() - start

        # 2. Compute ground truth
        truth = exec_pandas_code(df, code)

        # 3. Compare
        is_correct = compare_results(agent_output, truth)

        # ----------------------
        # End timer
        # ----------------------
        times.append(elapsed)

        if is_correct:
            correct += 1
            status = "✓ CORRECT"
        else:
            status = "✗ WRONG"

        print(f"  → Result: {status}")
        print(f"  → Time: {elapsed:.4f} sec")
        print("--------------------------------------")

    avg_time = sum(times) / len(times)

    print("=== SUMMARY ===")
    print(f"Final Accuracy: {correct}/{total} = {correct/total:.2%}")
    print(f"Average processing time: {avg_time:.4f} sec")
    print(f"Fastest: {min(times):.4f} sec")
    print(f"Slowest: {max(times):.4f} sec")


if __name__ == "__main__":
    run_evaluation()
