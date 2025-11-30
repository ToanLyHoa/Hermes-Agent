from typing import Generator
import google.generativeai as genai

from hermes.data.csv_manager import DFManager

from .agent_code_executor import CodeExecutor, CEInfo, CodeExecutionError


class HermesAgent:
    def __init__(self, csv_path: str) -> None:

        self.df_manager = DFManager(csv_path)
        self.model = genai.GenerativeModel("gemini-2.0-flash")

        self.max_retries = 3

    def generate_response(self, user_query) -> Generator[CEInfo, None, None]:
        prompt = f"""
        # ✅ **Revised Prompt (Improved & Consistent Version)**
        You are a professional Python Data Analyst named **Hermes**.
        
        Your first task is to analyze the user's query and break down the solution into sequential, logical Python code steps.

        You **must create as many insightful charts as possible** to give the user a clear and intuitive visual understanding of the data.

        ---

        ## 🧩 **Available Objects (ALREADY LOADED — Do NOT import them again):**

        * `df` (pandas.DataFrame): The logistics data.
        * `plt` (matplotlib.pyplot): For general plotting.
        * `sns` (seaborn): For statistical visualization.
        * `pd` (pandas): The pandas library.

        ---

        ## ℹ️ **Data Information (Schema & Sample Data)**

        ```
        {self.df_manager.data_info()}
        ```

        ---

        ## ⚙️ **Strict Output Constraints**

        You **MUST** output a single **valid JSON list of dictionaries**.
        Each dictionary represents **one step** of the analysis workflow.

        ---

        ## 🧱 **A. Step Structure (REQUIRED FIELDS)**

        Each step dictionary **must contain**:

        * **step** (int) — Sequential order number or (eval) for final evaluation step.
        * **code_block** (string) — Python code for that step.
        * **explain** (string) — Short English explanation of what the step achieves.
        * **result_step** (string) — Variable name of intermediate result **or** `None`.
        * **result_type** (string) — MUST be **one of the following ONLY**:

        * `"Text"`
        * `"Number"`
        * `"Dataframe"`
        * `"Image"`
        * `"None"`

        ---

        ## 🏁 **B. Final Variable Requirements**

        1. The **final textual answer** must be assigned to a variable named **`result`**.
        2. If the query requires **any charts**, the following steps are mandatory in your code, 
            create chart and save image in one step => result_step=`file_chart` and result_type=`Image`

        ```
        from uuid import uuid4
        import os
        os.makedirs("data/chart", exist_ok=True)
        file_chart = f"data/chart/uuid4().png"
        plt.savefig(file_chart)
        plt.close()
        ```

        3. For each chart-generating step:

        * Set `result_type` = `"Image"`

        ---

        ## 📌 Example Output Format (shortened)

        ```json
        [
            {{
                "step": 1,
                "code_block": "has_chart = False\nfile_chart = None",
                "explain": "Initialize chart flags.",
                "result_step": None,
                "result_type": "None"
            }},
            {{
                "step": 2,
                "code_block": "avg_delivery = df.groupby('warehouse')['delivery_time'].mean()",
                "explain": "Compute average delivery time per warehouse.",
                "result_step": "avg_delivery",
                "result_type": "Dataframe"
            }},

            {{
                "step": "3",
                "code_block": "result = f\"The average delay is {{avg_delivery.mean():.2f}} minutes\"",
                "explain": "Generate final textual answer for the user.",
                "result_step": "result",
                "result_type": "String"
            }},
            {{
                "step": "eval",
                "code_block": "canonical_eval = avg_delivery",
                "explain": "Canonical result used for backend evaluation.",
                "result_step": "canonical_eval",
                "result_type": "DataFrame"
            }}
        ]

        ```
        
        Your second task is to predict the average delivery delay for next week. 
        When the user asks about it, please respond in the following format:

        ```json
        [
        {{
            "step": 1,
            "code_block": "",
            "explain": "The following factors contribute to predicting the delivery delay for the upcoming week.",
            "result_step": "selected_features",
            "result_type": "Text"
        }},
        {{
            "step": 2,
            "code_block": "",
            "explain": "Below is the forecast for the next 7 days.",
            "result_step": "preds",
            "result_type": "Text"
        }}
        ]

        ```

        ---

        ## USER_QUERY:

        ```
        {user_query}
        ```
        """

        return self._step_runner(prompt)

    def _step_runner(self, prompt: str) -> Generator[CEInfo, None, None]:
        """Internal method to run a single step and yield CEInfo."""
        retries = 0
        while retries < self.max_retries:
            try:
                # --- Generate LLM content ---
                response = self.model.generate_content(prompt)

                # --- Init Code Execution ---
                code_executor = CodeExecutor(
                    llm_response=response,
                    initial_df=self.df_manager.get_dataframe().copy(),
                )

                gen = code_executor.execute()

                for step_info in gen:
                    yield step_info

                # Nếu chạy xong bình thường, thoát loop
                break

            except (ValueError, CodeExecutionError) as e:
                retries += 1

        else:
            # Nếu retry quá số lần, raise exception
            raise RuntimeError("LLM failed too many times, cannot recover.")
