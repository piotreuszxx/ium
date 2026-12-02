#!/bin/sh
# Zadanie 6: nie wystarczy depends_on (to tylko kolejność startu kontenerów).
# Tu usługa sama sprawdza, czy host "train" odpowiada w sieci compose.
set -eu

echo "Sprawdzam usluge train po nazwie: http://train:5000/status"
i=0
until curl -sf "http://train:5000/status"; do
  i=$((i + 1))
  if [ "$i" -gt 60 ]; then
    echo "Brak odpowiedzi od train po nazwie hosta."
    exit 1
  fi
  echo "train jeszcze nie odpowiada (proba ${i}), czekam..."
  sleep 2
done

echo "Potwierdzono: usluga train jest widoczna w sieci docker compose."
echo "Wspolny wolumen z wynikami:"
ls -la /results
echo "--- wyniki.txt ---"
cat /results/wyniki.txt

echo "Serwer HTTP z wynikami: port 8080"
exec python -m http.server 8080 --bind 0.0.0.0 --directory /results
