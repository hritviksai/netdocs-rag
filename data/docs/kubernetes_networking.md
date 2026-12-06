# Kubernetes Networking & Service Debugging

## Kubernetes Service Types
- **ClusterIP (default):** Assigns an internal virtual IP reachable only inside the cluster. Use this for internal microservices like Qdrant or Redis.
- **NodePort:** Opens a static port (`30000`–`32767`) on every cluster node's IP and forwards traffic to the Service.
- **LoadBalancer:** Provisions an external cloud load balancer (AWS ALB/NLB, GCP LB) with a public IP.

## CoreDNS Service Discovery
Pods resolve Services automatically through CoreDNS using:
- Same namespace: `http://qdrant-service:6333`
- Cross-namespace FQDN: `http://qdrant-service.vectordb.svc.cluster.local:6333`

If DNS resolution fails inside a Pod, test from a debug pod with `nslookup kubernetes.default` and check CoreDNS logs via `kubectl logs -n kube-system -l k8s-app=kube-dns`.

## Service Returns Connection Refused (`Endpoints: <none>`)
If requests to a Service fail immediately, inspect endpoints with:

```bash
kubectl get endpoints my-api-service
kubectl describe svc my-api-service
```

When `Endpoints` shows `<none>`, the Service's `spec.selector` labels do not match any running Pod's `metadata.labels` (or the Pods are failing their `readinessProbe`).

## Local Debugging with `kubectl port-forward`
To inspect an internal `ClusterIP` service from your laptop without exposing it publicly, tunnel a local port directly to the Service:

```bash
kubectl port-forward svc/qdrant-service 6333:6333
```
