# Use the Python version specified in pyproject.toml
FROM python:3.11-slim

# Set the working directory
WORKDIR /app

# Copy pyproject.toml to the container
COPY . .

# Install dependencies using pip
RUN pip install uv \
    && uv sync

# Expose the default Streamlit port
EXPOSE 8501

# RUN source .venv/bin/activate

# Set the command to run the Streamlit app
CMD ["uv", "run", "streamlit", "run", "main.py"]