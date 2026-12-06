# Linux Networking & Socket Debugging

## Connection Refused vs. Connection Timed Out
- **ERR_CONNECTION_REFUSED (ECONNREFUSED):** The packet reached the target host, the OS checked the port, and no process was listening (or a firewall explicitly sent a TCP `RST` / ICMP unreachable via `REJECT`).
- **Connection Timed Out (ETIMEDOUT):** Packets were silently dropped along the path (common with `iptables` / `ufw` `DROP` rules, wrong security group, or missing return route).

## The `127.0.0.1` vs `0.0.0.0` Binding Trap
A classic deployment bug happens when a service works via `curl localhost:8000` on the server itself, but external machines get `Connection Refused`.
- Binding to `127.0.0.1` (loopback) restricts the socket strictly to local processes on the same host.
- Binding to `0.0.0.0` listens on **all** network interfaces (eth0, loopback, VPN).

Check active listeners with:
```bash
ss -tulpn
# -t: TCP, -u: UDP, -l: listening only, -p: show process PID, -n: numeric ports
```

## Packet Capture with `tcpdump`
When logs are unclear, capture live packets on an interface:
```bash
# Watch TCP traffic on port 8000 on eth0
sudo tcpdump -i eth0 -nn port 8000

# Inspect ICMP ping packets
sudo tcpdump -i any icmp
```

## RFC 1918 Private IPv4 Ranges
These address blocks are reserved for internal networks and are never routable on the public internet without NAT:
- `10.0.0.0/8` (`10.0.0.0` – `10.255.255.255`)
- `172.16.0.0/12` (`172.16.0.0` – `172.31.255.255`)
- `192.168.0.0/16` (`192.168.0.0` – `192.168.255.255`)
