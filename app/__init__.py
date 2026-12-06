"""netdocs-rag FastAPI microservice package."""

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Ensure local Docker Qdrant & Ollama bypass any system HTTP_PROXY
existing_no_proxy = os.environ.get("NO_PROXY", "")
local_hosts = [h for h in ("localhost", "127.0.0.1") if h not in existing_no_proxy]
if local_hosts:
    combined = ",".join([p for p in [existing_no_proxy, *local_hosts] if p])
    os.environ["NO_PROXY"] = combined
    os.environ["no_proxy"] = combined
