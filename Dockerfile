FROM python:3.12-slim
WORKDIR /app
COPY requirements.lock .
RUN pip install --no-cache-dir --require-hashes -r requirements.lock \
    && useradd --create-home replay
COPY --chown=replay:replay energy_lab ./energy_lab
COPY --chown=replay:replay .streamlit ./.streamlit
COPY --chown=replay:replay app.py .
RUN install -d -o replay -g replay /app/artifacts
USER replay
RUN python -m energy_lab demo --out artifacts/demo \
    && python -m energy_lab verify --bundle artifacts/demo
EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address", "0.0.0.0"]
