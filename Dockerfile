FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# Télécharger le modèle pendant le build
RUN python -c "import requests; open('model_sarima.pkl', 'wb').write(requests.get('https://huggingface.co/livdema/prevision-ventes/resolve/main/model_sarima.pkl').content)"

COPY main.py .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]