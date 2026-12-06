# Docker Networking Troubleshooting Guide

## Default Bridge vs. User-Defined Bridge Networks
Containers attached to Docker's default `bridge` network can only talk to each other by IP address—built-in container DNS resolution is disabled. Always create a user-defined bridge network so containers can reach each other by service or container name:

```bash
docker network create app-net
docker run -d --name qdrant --network app-net qdrant/qdrant
docker run -d --name api --network app-net -e QDRANT_URL=http://qdrant:6333 netdocs-rag
```

## Reaching a Service on the Host Machine (`host.docker.internal`)
Inside a container, `localhost` (`127.0.0.1`) refers to the **container itself**, not your laptop or host VM. If an app inside Docker needs to reach Ollama running on the host (`port 11434`), point it to `http://host.docker.internal:11434`. On Linux hosts, add `--add-host=host.docker.internal:host-gateway` when starting the container.

## Host Network Mode (`--network host`)
Running `docker run --network host` removes network isolation so the container shares the host's network interfaces directly (`localhost` inside the container equals the host's `localhost`). Note that `--network host` works natively on Linux, while Docker Desktop on Windows/Mac runs containers inside a Linux VM.

## Port Publishing (`-p`) Exposure Trap
- `-p 8000:8000` binds to `0.0.0.0:8000` on the host (accessible over LAN/internet unless blocked by a firewall).
- `-p 127.0.0.1:8000:8000` binds strictly to loopback so only local host processes can connect.
