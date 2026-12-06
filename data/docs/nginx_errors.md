# Nginx Reverse Proxy Troubleshooting Guide

## 502 Bad Gateway
A `502 Bad Gateway` error means Nginx reached the upstream application server (for example, Gunicorn, Node.js, or FastAPI on port `8000`), but received an invalid or broken response.

### Common Causes and Fixes
1. **Upstream service is down or crashed:** Verify the backend process is listening on the configured port using `ss -tulpn | grep 8000`.
2. **Socket permission mismatch:** When proxying via a Unix socket (`unix:/run/app.sock`), ensure the `nginx` worker user has read/write permissions on the socket file.
3. **Upstream prematurely closed connection:** Usually caused by the backend worker running out of memory (OOM kill) or hitting its own worker timeout before Nginx finishes reading.

## 504 Gateway Timeout
A `504 Gateway Timeout` means Nginx connected to the upstream server, sent the request, and waited too long for a response.

### Fix: Increase Proxy Timeouts
By default, Nginx waits 60 seconds for the upstream to send headers or body bytes. For slow endpoints (such as report generation or LLM inference), increase these directives inside your `location` block:

```nginx
location /api/ {
    proxy_pass http://127.0.0.1:8000;
    proxy_connect_timeout 10s;
    proxy_send_timeout 120s;
    proxy_read_timeout 120s;
}
```

## 413 Request Entity Too Large
Nginx defaults `client_max_body_size` to `1m` (1 megabyte). File uploads larger than 1 MB fail with `413 Request Entity Too Large`. Set `client_max_body_size 50m;` inside the `http` or `server` block and reload with `nginx -t && systemctl reload nginx`.

## SSL_ERROR_RX_RECORD_TOO_LONG
This browser error occurs when Nginx is serving plain HTTP on port `443` instead of TLS/HTTPS. Verify the `listen` directive includes `ssl`:

```nginx
server {
    listen 443 ssl;
    ssl_certificate /etc/letsencrypt/live/example.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/example.com/privkey.pem;
}
```
