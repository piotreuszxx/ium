FROM python:3.11-slim

# curl służy do sprawdzenia usługi train po nazwie z sieci compose (zadanie 6).
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY entrypoint.sh /entrypoint.sh
# Skrypt zapisany na Windowsie może mieć CRLF, a /bin/sh wtedy się wywali.
RUN sed -i 's/\r$//' /entrypoint.sh && chmod +x /entrypoint.sh

EXPOSE 8080

ENTRYPOINT ["/entrypoint.sh"]
