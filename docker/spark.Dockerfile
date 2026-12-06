FROM apache/spark:4.3.0-python3
USER root
RUN python3 -m pip install --no-cache-dir numpy==1.24.4
WORKDIR /opt/project
