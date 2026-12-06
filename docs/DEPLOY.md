# Deploying to one VM

Target: a fresh Ubuntu 22.04 or 24.04 VM with 4 GB RAM, ports 80 and 443 open, and a domain you
control. Compose runs three containers: `api` (2 GB limit), `qdrant` (512 MB) and `caddy` (128 MB,
terminates TLS). Only Caddy publishes ports; the api and Qdrant are reachable only on the Compose
network.

## 1. Install Docker

```sh
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"   # log out and back in afterwards
```

## 2. Get the code

```sh
git clone https://github.com/hassanhere99/cited.git
cd cited
```

## 3. Configure

Create an A record for your domain pointing at the VM's public IP and wait for it to resolve;
Caddy needs it to obtain a certificate.

Generate the secrets:

```sh
openssl rand -hex 32   # QDRANT_API_KEY
openssl rand -hex 32   # a client API key for API_KEYS
```

Create `.env` in the repository root (and `chmod 600 .env`):

```sh
DOMAIN=cited.example.com
ANTHROPIC_API_KEY=sk-ant-...
QDRANT_API_KEY=<first generated value>
API_KEYS='{"<second generated value>": ["all"]}'
```

`API_KEYS` maps each key to the groups it may read (see Security in the README). Add keys by
extending the JSON object. `compose.prod.yaml` refuses to start unless `DOMAIN`, `API_KEYS`,
`ANTHROPIC_API_KEY` and `QDRANT_API_KEY` are set, and it forces `ALLOW_ANONYMOUS=false`.

To avoid repeating the file flags, run `export COMPOSE_FILE=compose.yaml:compose.prod.yaml`. The
commands below spell them out.

## 4. Start

```sh
docker compose -f compose.yaml -f compose.prod.yaml up -d --build
```

The first build downloads the models into the image and takes a few minutes.

## 5. Ingest the corpus

Once, after the first start:

```sh
docker compose -f compose.yaml -f compose.prod.yaml run --rm api cited ingest /corpus/posthog-handbook
```

## 6. Verify

```sh
curl https://$DOMAIN/readyz
curl -X POST https://$DOMAIN/search -H 'Content-Type: application/json' \
  -H 'X-API-Key: <your client key>' -d '{"query": "how does the merch store work"}'
```

`/readyz` returns `{"status":"ok"}` once the collection exists. `https://$DOMAIN/` serves the demo
page; paste the client key into its API key field.

## Updating

```sh
git pull
docker compose -f compose.yaml -f compose.prod.yaml up -d --build
docker compose -f compose.yaml -f compose.prod.yaml run --rm api cited ingest /corpus/posthog-handbook
```

Ingest is idempotent: documents whose content hash is unchanged are skipped and changed ones are
replaced. Add `--prune` to drop documents whose files are gone. Rotating a key means editing `.env`
and running `up -d` again.

## Backups

The Qdrant volume is derived data. Rebuild it from `corpus/` by running the ingest command again;
the index needs no backup. Keep a copy of `.env`, the only state that cannot be regenerated.
Caddy's certificates live in the `caddy_data` volume and are re-issued automatically if it is lost.

## Logs

```sh
docker compose -f compose.yaml -f compose.prod.yaml logs -f api caddy
```

Both write JSON lines to stdout. Every response carries an `X-Request-ID` that also appears in the
api log.
