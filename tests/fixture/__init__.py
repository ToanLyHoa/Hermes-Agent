import os
import pytest
import google.generativeai as genai
from dotenv import load_dotenv


@pytest.fixture(autouse=True)
def setup_environment_variables() -> None:
    load_dotenv()
    # Cấu hình API Key
    genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))


@pytest.fixture
def sample_csv_content() -> str:
    return """id,route,warehouse,delivery_time,delay_minutes,delay_reason,date
1,Route A,WH1,5.2,30,Weather,2024-10-10
2,Route B,WH2,4.8,0,None,2024-10-11
3,Route C,WH1,6.1,15,Traffic,2024-10-12
"""
