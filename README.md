# Hermes Agent

Hermes Agent is a tool designed to analyze and make simple predictions for shipment datasets. This README provides instructions on setting up the project and using the agent.

## Requirements

- Python 3.11
- Docker
- Docker Compose

## Setup

1. **Create a `.env` file** in the root directory of the project with the following content:

    ```plaintext
    GOOGLE_API_KEY=your_google_api_key_here
    DATA_PATH=data/shipment_1000.csv
    ```

   Replace `your_google_api_key_here` with your actual Google API key.

2. **Run the application** using Docker Compose:

    ```bash
    docker-compose up
    ```

3. **Access the Streamlit UI** by navigating to `http://localhost:8501` in your web browser to chat with the agent.

## Evaluation

To evaluate the performance of the agent, run the following command:

```bash
python eval.py
```

This will execute the evaluation script and provide insights into the agent's performance.
