# DNS Resolution and Troubleshooting Runbook

## How DNS Lookup Works
When an application resolves `api.internal.example.com`, the OS stub resolver checks `/etc/hosts` first, then queries the nameservers listed in `/etc/resolv.conf`. Recursive resolvers walk from Root (`.`) -> TLD (`.com`) -> Authoritative nameserver unless the record is cached within its TTL (Time To Live).

## Understanding DNS Status Codes
- **NOERROR:** Query succeeded. Check the `ANSWER SECTION` to confirm an `A` (IPv4) or `AAAA` (IPv6) record was actually returned.
- **NXDOMAIN:** Non-Existent Domain. The authoritative server confirmed the domain name does not exist. Check for typos or missing DNS zone records.
- **SERVFAIL:** Server Failure. The upstream resolver could not complete the query—commonly caused by broken DNSSEC signatures, unreachable authoritative nameservers, or firewall blocks on UDP/TCP port `53`.

## Essential `dig` Commands
Use `dig` to bypass application caches and inspect raw DNS answers:

```bash
# Standard lookup
dig api.example.com A

# Query a specific resolver (e.g., Cloudflare 1.1.1.1) to isolate local DNS issues
dig @1.1.1.1 api.example.com

# Trace full delegation path from root servers
dig +trace api.example.com
```

## Stale DNS Records After IP Migration
If a server IP changed but clients still connect to the old IP, the previous record's `TTL` (for example, `3600` seconds = 1 hour) has not expired in intermediate caches. Lower TTL to `60` seconds at least 24 hours before migrating production IPs.

## Split-Horizon DNS Issues
Split-horizon DNS returns a private `RFC 1918` IP (`10.x.x.x`) to internal VPN clients and a public IP to external users. If VPN users get the public IP instead of the private IP, verify the VPN pushes the internal DNS server IP before public resolvers in `/etc/resolv.conf` or `systemd-resolved`.
