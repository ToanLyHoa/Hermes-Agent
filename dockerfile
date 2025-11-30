# Use the Python version specified in pyproject.toml
FROM python:3.11-slim

# Set the working directory
WORKDIR /app

# Install system dependencies and pip
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Copy pyproject.toml to the container
COPY pyproject.toml .

# Install dependencies using pip
RUN pip install --upgrade pip \
    && pip install uv \
    && uv sync

# Copy the application code
COPY . .

# Expose the default Streamlit port
EXPOSE 8501

# Set the command to run the Streamlit app
CMD ["streamlit", "run", "main.py"]