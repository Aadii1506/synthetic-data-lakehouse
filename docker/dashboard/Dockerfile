FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt /requirements.txt
RUN pip install --no-cache-dir streamlit pandas pyarrow requests python-dotenv plotly httpx psycopg2-binary
COPY . /app

EXPOSE 8501
