# 1. Use an official, stable lightweight Python base image
FROM python:3.10-slim

# 2. Set the working directory inside the container space
WORKDIR /workspace

# 3. Install system dependencies required for building specific packages
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 4. Copy requirements early to leverage Docker layer caching speeds
COPY requirements.txt .

# 5. Upgrade pip and install libraries cleanly without storing cache
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# 6. Copy the rest of the application files into the workspace
COPY . .

# ... (previous lines stay exactly the same)

# 6. Copy the rest of the application files into the workspace
COPY . .

# ---> ADD THIS LINE HERE <---
# Train the model during the build phase so the artifact is baked in
RUN python src/train.py

# 7. Expose the default networking port Streamlit communicates through
EXPOSE 8501

# ... (rest of the file stays the same)

# 7. Expose the default networking port Streamlit communicates through
EXPOSE 8501

# 8. Configure networking flags so the application is reachable externally
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health

# 9. Execute the app wrapper upon container initialization
ENTRYPOINT ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]