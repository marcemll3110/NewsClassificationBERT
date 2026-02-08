# Use official Python runtime as base image
FROM python:3.13

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

# Set working directory in container
WORKDIR /app

# Copy uv project files
COPY pyproject.toml uv.lock* ./

# Install dependencies
RUN uv sync --frozen --no-cache

# Create news directory
RUN mkdir -p /app/news


# Copy the rest of your app
COPY . .

# Expose the port your app runs on (adjust if different)
EXPOSE 8000

# Command to run your application using uv
CMD ["uv", "run", "python", "main.py"]

