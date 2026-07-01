# Use a lightweight Python base image
FROM python:3.10-slim

# Set the working directory inside the container
WORKDIR /app

# Copy your requirements and install them
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy your AI models and backend script into the container
COPY models/ ./models/
COPY cloud_backend.py .

# Expose the FastAPI port
EXPOSE 8000

# The command to start your cloud brain
CMD ["uvicorn", "cloud_backend:app", "--host", "0.0.0.0", "--port", "8000"]