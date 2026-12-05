FROM docker.io/library/python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN python -m pip install --no-cache-dir numpy==2.4.0
WORKDIR /workspace
COPY starter.py worker.py practice.py /opt/pcrl/
RUN chmod a+r /opt/pcrl/*.py
