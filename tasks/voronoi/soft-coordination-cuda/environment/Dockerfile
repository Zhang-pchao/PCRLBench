FROM nvidia/cuda:12.4.1-devel-ubuntu22.04
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir numpy==2.2.6 cupy-cuda12x==13.6.0
ENV PATH="/opt/venv/bin:${PATH}"
WORKDIR /workspace
COPY starter.py practice.py /opt/pcrl/
COPY starter.py /workspace/submission.py
