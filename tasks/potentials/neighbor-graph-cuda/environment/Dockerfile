FROM nvidia/cuda:12.6.3-devel-ubuntu24.04@sha256:392c0df7b577ecae17a17f6ba7f2009c217bb4422f8431c053ae9af61a8c148a
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir numpy==2.3.5 cupy-cuda12x==13.6.0
ENV PATH="/opt/venv/bin:${PATH}"
WORKDIR /workspace
COPY starter.cu graph.py practice.py /opt/pcrl/
COPY starter.cu /workspace/submission.cu
