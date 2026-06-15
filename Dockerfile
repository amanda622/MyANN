# CPU-only image for training/predicting with the myann CLI.
FROM python:3.12-slim

WORKDIR /app

# Install the CPU-only PyTorch wheel first (smaller, no CUDA) so it is cached
# and so `pip install .` below sees the torch dependency already satisfied.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install the package (remaining deps come from PyPI).
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

# Bundle the example data + dataset generator for ready-to-run demos.
COPY data ./data
COPY scripts ./scripts

# Show the CLI help by default; override with e.g.
#   docker run --rm myann:latest train --data data/iris.csv --target species --out /tmp/m.pt
ENTRYPOINT ["myann"]
CMD ["--help"]
