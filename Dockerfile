FROM python:3.12-slim

# Copy the entire project
COPY . fault_detection/

# Install the package with dependencies
RUN pip install ./fault_detection

# Set the working directory
WORKDIR /fault_detection