# WireGuard VPN Operations & Debugging

## Architecture Basics
WireGuard operates over UDP (default port `51820`) using public/private Curve25519 key pairs. Unlike OpenVPN, WireGuard is stateless and silent: if a peer's public key is not recognized or a packet fails authentication, WireGuard drops it without sending any error reply.

## Handshake Never Completes (`latest handshake: (none)`)
Run `wg show` on both client and server. If `latest handshake` is missing and `transfer: 0 B received`:
1. **Firewall blocking UDP 51820:** Ensure `ufw allow 51820/udp` or cloud security groups allow inbound UDP on `51820`.
2. **Key mismatch:** Confirm the client's `[Peer]` `PublicKey` matches the server's `wg0` public key, and vice versa.
3. **NAT timeout:** Clients behind home or mobile NAT lose their UDP mapping after ~30 seconds of silence. Add `PersistentKeepalive = 25` under the client's `[Peer]` section.

## AllowedIPs Routing Pitfalls
`AllowedIPs` controls *both* which destination IPs are routed into the `wg0` tunnel and which source IPs are accepted from that peer.
- **Full tunnel (all internet traffic via VPN):** `AllowedIPs = 0.0.0.0/0, ::/0`
- **Split tunnel (only corporate subnet):** `AllowedIPs = 10.10.0.0/16`
- **Common bug:** Giving two peers overlapping `AllowedIPs` on the server causes WireGuard to silently route traffic only to the last peer listed. Each client peer on the server must have a unique `/32` IPv4 (e.g., `10.10.0.2/32`).

## MTU Fragmentation (Pages Hang After Handshake)
If `ping` works over WireGuard but HTTPS pages or SSH sessions hang during large transfers, the tunnel MTU is too high for the underlying network (especially PPPoE or mobile LTE). Lower the interface MTU in `[Interface]`:

```ini
[Interface]
PrivateKey = <client-private-key>
Address = 10.10.0.2/24
MTU = 1280
```
