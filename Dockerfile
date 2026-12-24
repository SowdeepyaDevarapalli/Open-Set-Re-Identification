FROM python:3.12-slim
WORKDIR /service
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 torchvision==0.25.0
RUN pip install --no-cache-dir fastapi==0.165.0 uvicorn==0.54.0 python-multipart==0.0.34 pillow==12.1.0 numpy==2.4.2
COPY app.py model.py validation.json ./
COPY weights/ weights/
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","8000"]
