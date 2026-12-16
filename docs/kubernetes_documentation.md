# Kubernetes Deployment & Scalability Documentation

## Manifests
- **`k8s/deployment.yml`:** Deploys `voyage-analytics-api:latest` on container port `5001` with `replicas: 2`, `RollingUpdate` strategy (`maxSurge: 1`, `maxUnavailable: 0`), `readinessProbe` and `livenessProbe` targeting `GET /health`, and CPU/memory requests (`250m` / `512Mi`) and limits (`1000m` / `1Gi`).
- **`k8s/service.yml`:** Exposes the deployment via `voyage-analytics-api-service` on port `80` → `targetPort: 5001`.

## Service Types Explained
- **`ClusterIP` (configured default):** Exposes the API only inside the cluster (ideal for internal microservices or behind an Ingress).
- **`NodePort`:** Exposes the service on a static port on every cluster node for local testing.
- **`LoadBalancer`:** Provisions an external cloud load balancer when running on a supported cloud provider.

## Scalability & Verification Commands
```bash
kubectl apply --dry-run=client -f k8s/deployment.yml
kubectl apply --dry-run=client -f k8s/service.yml
kubectl scale deployment voyage-analytics-api --replicas=3
kubectl get deployments,pods,services
```
*(In production clusters where the model artifact is not baked into the image, mount `api/artifacts/` from a `PersistentVolumeClaim`.)*


---

## Visual Evidence & Screenshots

### Local Kubernetes Deployment (Docker Desktop)
![Kubernetes Deployment](screenshots/kubernetes-deployment.png)
*Figure 1: Local Docker Desktop Kubernetes cluster showing `voyage-analytics-api` Deployment (`2/2` pods `Running`). This verifies local cluster orchestration rather than a managed cloud deployment.*
