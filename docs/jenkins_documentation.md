# Jenkins CI/CD Pipeline Documentation

## Pipeline Overview (`jenkins/Jenkinsfile`)
Uses declarative pipeline syntax to automate code quality checks, testing, Docker image builds, and optional Kubernetes deployment.

## Stages
1. **Checkout:** Pulls source code via `checkout scm` using the Jenkins-configured repository.
2. **Environment Setup:** Creates a Python virtual environment and installs `requirements.txt` and `api/requirements.txt`.
3. **Code Quality:** Runs `python -m compileall -q src api streamlit_app mlflow_tracking`.
4. **Automated Tests:** Executes `pytest tests/ -v` and `pytest api/tests/ -v`, outputting JUnit XML reports archived in `post { always { junit ... } }`.
5. **Docker Build:** Builds `voyage-analytics-api:${BUILD_NUMBER}` and `:latest` from `docker/Dockerfile`.
6. **Deployment (Conditional):** Runs only when `ENABLE_K8S_DEPLOY == 'true'`, authenticating via the Jenkins file credential `KUBECONFIG_CRED_ID` (`voyage-k8s-kubeconfig`)—no secrets are stored in source control.


---

## Visual Evidence & Screenshots

### Jenkins Build Success
![Jenkins Build Success](screenshots/jenkins-build-success.png)
*Figure 1: Jenkins Build #2 console/status confirming successful compilation, pytest execution, and Docker build.*

### Jenkins Pipeline Stage View
![Jenkins Pipeline Success](screenshots/jenkins-pipeline-success.png)
*Figure 2: Jenkins declarative pipeline stage view showing progression through all configured CI stages.*
