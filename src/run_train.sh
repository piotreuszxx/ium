#!/bin/sh
# Pelny przebieg z zadania 3 i 6. Obraz domyslnie odpala samo train.py (zadanie 1).
set -eu

echo "Etap: trening (src/train.py)"
python src/train.py

echo "Etap: ewaluacja (src/evaluate.py)"
python src/evaluate.py

echo "Etap: zostawiam usluge train w sieci compose (port 5000, sciezka /status)"
exec python src/status_server.py
