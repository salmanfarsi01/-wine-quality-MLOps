# Wine Quality MLOps Pipeline

An end-to-end MLOps implementation automating the training, containerization, and Kubernetes deployment of a wine quality prediction model. It features real-time monitoring via Prometheus & Grafana and continuous integration using GitHub Actions.
<img width="1512" height="686" alt="image" src="https://github.com/user-attachments/assets/f07bdeae-fd6f-4ab1-a6fe-9a9c719338de" />

## 🛠️ Tech Stack
*   **Model:** Python, Scikit-Learn, Pandas
*   **API:** FastAPI
*   **Containerization:** Docker
*   **Orchestration:** Kubernetes (Minikube / Docker Desktop)
*   **Monitoring:** Prometheus
*   **Visualization:** Grafana
*   **CI/CD:** GitHub Actions

## 📂 Project Structure
```text
mlops-basic/
├── .github/workflows/   # CI/CD Automation
├── k8s/                 # Kubernetes Manifests (App, Prometheus, Grafana)
├── src/                 # Source Code
│   ├── train.py         # ML Pipeline (Data -> Validation -> Train)
│   └── app.py           # FastAPI Application & Metrics
├── Dockerfile           # Docker configuration
└── requirements.txt     # Dependencies
