FROM python:3.13-slim

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

WORKDIR /app


COPY . .
WORKDIR /app/src

ENTRYPOINT [ "uvicorn", "--host" , "0.0.0.0" , "--port" , "8080" , "main:app" ]


