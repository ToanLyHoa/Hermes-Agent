from pathlib import Path

from hermes.agent import HermesAgent, ResultType


def test_hermes_agent(sample_csv_content: str) -> None:

    hermes_agent = HermesAgent(csv_path="data/shipment_1000.csv")
    gen = hermes_agent.generate_response("Which route had the most delays last week?")
    # gen = hermes_agent.generate_response(
    #     "Show the top 3 warehouses with the highest processing time."
    # )
    # gen = hermes_agent.generate_response("Predict average delivery delay next week.")

    full_text = ""
    for step in gen:
        # Stream text (step explanation)
        if step.step_explain:
            full_text += f"{step.step_explain}\n\n"

        # Step result handler (optional)
        if step.result_type == ResultType.TEXT:
            full_text += f"{step.step_result}\n\n"

        elif step.result_type == ResultType.DATAFRAME and step.step_result is not None:
            df = step.step_result

        elif step.result_type == ResultType.IMAGE and step.step_result is not None:
            image_path = step.step_result
            image_path_to_save = image_path

        a = 0
