FROM python:3.12-slim

WORKDIR /app

# Install CPU-only PyTorch
RUN pip install --no-cache-dir torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu

# Install other required libraries
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# Copy application files
COPY app/ app/
COPY frontend/ frontend/
COPY src/ src/
COPY models/coconut_resnet18.pth models/coconut_resnet18.pth
COPY cd-verification.txt cd-verification.txt

EXPOSE 8000

# Start the application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]