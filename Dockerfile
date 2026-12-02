FROM python:3.11-slim

WORKDIR /app

# Najpierw sam requirements.txt: przy zmianie kodu Docker użyje cache tej warstwy
# i nie będzie ponownie instalował bibliotek (lab 5, punkt 2.1).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Moduły pipeline'u z lab. 3 zostają w src/, bo train.py liczy katalog projektu
# jako rodzica katalogu ze skryptem (ROOT = parents[1]).
COPY src/data_prep.py src/train.py src/evaluate.py src/status_server.py src/run_train.sh ./src/
COPY .env.example .
RUN sed -i 's/\r$//' src/run_train.sh

# Zadanie 1: domyślnie sam trening. Compose nadpisuje to skryptem run_train.sh,
# który dokłada ewaluację i serwer statusu potrzebny do zadania 6.
CMD ["python", "src/train.py"]
