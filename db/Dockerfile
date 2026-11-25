FROM postgis/postgis:16-3.4

# Bullseye left apt.postgresql.org in September 2026. The same
# postgresql-16-pgvector package is on the PGDG archive.
RUN sed -i 's|http://apt.postgresql.org/pub/repos/apt|https://apt-archive.postgresql.org/pub/repos/apt|g' \
        /etc/apt/sources.list.d/pgdg.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends postgresql-16-pgvector \
    && rm -rf /var/lib/apt/lists/*
