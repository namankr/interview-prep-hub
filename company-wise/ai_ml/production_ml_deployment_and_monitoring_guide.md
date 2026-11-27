# Production ML Deployment, Containerization & MLOps Interview Guide

A comprehensive technical guide covering ML model deployment on AWS (EC2 vs. SageMaker), Docker & Kubernetes production debugging scenarios, and end-to-end data drift & model monitoring strategies.

---

## Table of Contents
1. [Deploying ML Models on AWS EC2 (Without SageMaker)](#1-deploying-ml-models-on-aws-ec2-without-sagemaker)
2. [Deploying ML Models on Amazon SageMaker](#2-deploying-ml-models-on-amazon-sagemaker)
3. [EC2 vs. SageMaker Architectural Comparison](#3-ec2-vs-sagemaker-architectural-comparison)
4. [Docker & Kubernetes Core Concepts & Interview Questions](#4-docker--kubernetes-core-concepts--interview-questions)
5. [Real-Life Docker & Kubernetes Production Debugging Scenarios](#5-real-life-docker--kubernetes-production-debugging-scenarios)
6. [Data Drift & Model Monitoring in Production](#6-data-drift--model-monitoring-in-production)
7. [Scenario-Based Q&A: Data Drift & Model Monitoring](#7-scenario-based-qa-data-drift--model-monitoring)

---

## 1. Deploying ML Models on AWS EC2 (Without SageMaker)

When SageMaker is unavailable due to cost constraints, strict networking/compliance requirements, or existing infrastructure standardization, you deploy the model as a containerized microservice on **AWS EC2**.

### Architecture Overview

```text
Client Request ──► AWS Application Load Balancer (ALB) / Security Group
                         │
                         ▼
               EC2 Instance (Ubuntu / Amazon Linux)
                         │
                         ▼
                 Nginx (Reverse Proxy :80/:443)
                         │
                         ▼
         Docker Container (Gunicorn / Uvicorn + FastAPI)
                         │
                         ▼
           Trained Model Artifacts (loaded from S3)
```

### Step-by-Step Deployment Workflow

#### Step 1: Artifact Management & Inference API
* **Decouple model weights from code:** Upload trained model artifacts (`.pkl`, `.joblib`, `.pt`, `.onnx`) and preprocessing transformers to **Amazon S3** rather than storing large binaries in Git.
* **Build a FastAPI service:** Load the model once during application startup (`lifespan` event in FastAPI) so individual inference calls avoid disk I/O and deserialization latency.

```python
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import boto3
import os

ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Download model from S3 on container startup
    s3 = boto3.client("s3")
    os.makedirs("/tmp/model", exist_ok=True)
    s3.download_file("my-ml-artifacts-bucket", "prod/model.joblib", "/tmp/model/model.joblib")
    ml_models["classifier"] = joblib.load("/tmp/model/model.joblib")
    yield
    ml_models.clear()

app = FastAPI(lifespan=lifespan)

class PredictionRequest(BaseModel):
    features: list[float]

@app.get("/health")
def health_check():
    if "classifier" not in ml_models:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "healthy"}

@app.post("/predict")
def predict(payload: PredictionRequest):
    prediction = ml_models["classifier"].predict([payload.features])
    return {"prediction": int(prediction[0])}
```

#### Step 2: Containerization & Registry Push
* **Create a production `Dockerfile`:** Use a slim base image, run as a non-root user, and configure Uvicorn workers.

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install dependencies first for optimal layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY main.py .

# Security: Run as non-root user
RUN useradd -m appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
```

* **Build and push to Amazon ECR:**
```bash
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com
docker build -t ml-inference-api:v1 .
docker tag ml-inference-api:v1 <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/ml-inference-api:v1
docker push <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/ml-inference-api:v1
```

#### Step 3: EC2 Provisioning & Security
* **Instance Selection:** Choose compute-optimized instances (`c6i.large` / `c7i.xlarge`) for CPU-bound tabular/NLP inference, or GPU instances (`g5.xlarge` with NVIDIA Deep Learning AMI) for deep learning.
* **IAM Instance Profile:** Attach an IAM role with least-privilege permissions (`s3:GetObject` on the model bucket and `ecr:GetAuthorizationToken`, `ecr:BatchGetImage`)—never hardcode AWS access keys.
* **Security Groups:** Allow inbound **Port 443/80** (from ALB or trusted CIDRs) and **Port 22** (SSH via Bastion/Session Manager). Block direct external access to Port `8000`.

#### Step 4: Reverse Proxy, Process Management & Auto Scaling
* **Nginx Reverse Proxy:** Place Nginx in front of Uvicorn to handle TLS termination, request buffering (protecting Python workers from slow clients), and rate limiting.
* **Auto Scaling & High Availability:** Create a custom AMI with Docker and Nginx pre-installed, attach it to an **Auto Scaling Group (ASG)** across multiple Availability Zones, and route traffic via an **Application Load Balancer (ALB)** configured to poll `/health`.
* **Zero-Downtime Model Updates:** Store the active S3 model URI in **AWS Systems Manager (SSM) Parameter Store**. Trigger an ASG Instance Refresh or rolling container restart when updating the model version.

---

## 2. Deploying ML Models on Amazon SageMaker

Amazon SageMaker abstracts server management, load balancing, auto-scaling, and health checks behind managed inference endpoints.

### Architecture Overview

```text
Client Request ──► HTTPS / AWS SDK (invoke_endpoint)
                         │
                         ▼
               SageMaker Managed Endpoint
             (Auto-Scaling & Load Balancing)
                         │
                         ▼
         SageMaker Inference Container (ECR)
      ┌──────────────────────────────────────┐
      │  model_fn()   -> Loads model once    │
      │  input_fn()   -> Parses JSON/CSV     │
      │  predict_fn() -> Runs inference      │
      │  output_fn()  -> Formats response    │
      └──────────────────┬───────────────────┘
                         │ downloads at startup
                         ▼
             model.tar.gz in Amazon S3
```

### Step-by-Step Deployment Workflow

#### Step 1: Package Artifacts (`model.tar.gz`)
SageMaker extracts `model.tar.gz` into `/opt/ml/model/` inside the container at startup.

```text
model.tar.gz
├── model.joblib          # Serialized model weights
├── preprocessor.joblib   # Feature scaler/encoder
└── code/
    ├── inference.py      # Custom inference handlers
    └── requirements.txt  # Additional Python packages
```

```bash
tar -czvf model.tar.gz model.joblib preprocessor.joblib code/
aws s3 cp model.tar.gz s3://my-sagemaker-bucket/models/v1/model.tar.gz
```

#### Step 2: Implement SageMaker Inference Handlers (`inference.py`)
When using AWS Deep Learning Containers (DLCs) or pre-built framework containers, implement the four standard lifecycle hooks:

```python
import os
import json
import joblib
import numpy as np

def model_fn(model_dir):
    """Loads the model and preprocessor once when the container boots."""
    model = joblib.load(os.path.join(model_dir, "model.joblib"))
    preprocessor = joblib.load(os.path.join(model_dir, "preprocessor.joblib"))
    return {"model": model, "preprocessor": preprocessor}

def input_fn(request_body, request_content_type):
    """Deserializes incoming request payload."""
    if request_content_type == "application/json":
        data = json.loads(request_body)
        return np.array(data["features"])
    raise ValueError(f"Unsupported content type: {request_content_type}")

def predict_fn(input_data, model_artifacts):
    """Runs preprocessing and model inference."""
    scaled_data = model_artifacts["preprocessor"].transform(input_data)
    predictions = model_artifacts["model"].predict_proba(scaled_data)
    return predictions

def output_fn(prediction, response_content_type):
    """Serializes prediction output."""
    if response_content_type == "application/json":
        return json.dumps({"probabilities": prediction.tolist()})
    raise ValueError(f"Unsupported accept type: {response_content_type}")
```

*(Note: For **Bring Your Own Container (BYOC)**, you build a custom Docker image exposing Port `8080` with `GET /ping` for health checks and `POST /invocations` for inference.)*

#### Step 3: Deploy via SageMaker Python SDK

```python
import sagemaker
from sagemaker.sklearn.model import SKLearnModel
from sagemaker.model_monitor import DataCaptureConfig

role = "arn:aws:iam::123456789012:role/SageMakerExecutionRole"

# Enable Data Capture for Production Model Monitoring
data_capture_config = DataCaptureConfig(
    enable_capture=True,
    sampling_percentage=20,
    destination_s3_uri="s3://my-sagemaker-bucket/monitoring/data-capture"
)

sklearn_model = SKLearnModel(
    model_data="s3://my-sagemaker-bucket/models/v1/model.tar.gz",
    role=role,
    entry_point="inference.py",
    framework_version="1.2-1",
    py_version="py3"
)

predictor = sklearn_model.deploy(
    initial_instance_count=2,
    instance_type="ml.c6i.large",
    endpoint_name="churn-prediction-prod",
    data_capture_config=data_capture_config
)
```

### Selecting the Right SageMaker Hosting Option

| Hosting Option | Best Use Case | Payload & Timeout Limits | Scaling Behavior |
| :--- | :--- | :--- | :--- |
| **Real-Time Inference** | Low-latency synchronous APIs (ms response) | Up to 25 MB; 60s timeout | Auto-scales instances (min 1+) based on metrics |
| **Serverless Inference** | Intermittent or spiky traffic with idle periods | Up to 4 MB; 60s timeout | Scales down to 0 (incurs cold starts) |
| **Asynchronous Inference** | Large payloads or heavy compute (video/LLM/PDF) | Up to 1 GB; 1-hour timeout | Internal queue; scales to 0 when queue is empty |
| **Batch Transform** | Offline scoring on large S3 datasets | Multi-GB datasets | Spins up cluster, processes files, terminates |

---

## 3. EC2 vs. SageMaker Architectural Comparison

| Dimension | AWS EC2 (Custom Stack) | Amazon SageMaker |
| :--- | :--- | :--- |
| **Operational Overhead** | High (OS patching, Nginx, Docker, ASG, ALB setup) | Low (Fully managed endpoints, health checks, auto-scaling) |
| **Compute Cost** | Lower (Raw EC2 pricing + Reserved/Spot discounts) | ~20%–40% higher markup for managed ML infrastructure |
| **Deployment Patterns** | Requires manual ALB target group weight scripting | Built-in Blue/Green deployments & A/B testing (Production Variants) |
| **MLOps & Monitoring** | Must integrate Prometheus/Grafana/Evidently manually | Native Data Capture, Model Monitor, Clarify, and Model Registry |
| **Flexibility** | Total control over OS, kernel, networking, and runtimes | Constrained to SageMaker container contracts (`/ping`, `/invocations`) |

---

## 4. Docker & Kubernetes Core Concepts & Interview Questions

### Core Concepts
* **Docker Image vs. Container:** An **Image** is an immutable, layered read-only template containing code, runtime, and dependencies. A **Container** is a runnable, isolated process instance created from an image using Linux namespaces (isolation) and cgroups (resource limits).
* **Kubernetes Architecture:**
  * **Pod:** Smallest deployable unit wrapping one or more containers sharing network (`localhost`) and volumes.
  * **Deployment:** Manages stateless Pod replicas, rolling updates, and rollbacks via ReplicaSets.
  * **Service:** Stable virtual IP/DNS load balancing traffic across dynamic Pods (`ClusterIP`, `NodePort`, `LoadBalancer`).
  * **Ingress:** Layer 7 HTTP/HTTPS router managing external access, host/path routing, and TLS termination.
  * **HPA (Horizontal Pod Autoscaler):** Scales Pod replicas automatically based on CPU, memory, or custom Prometheus metrics.

### Common Interview Questions

* **Q: What is the difference between `CMD` and `ENTRYPOINT` in a Dockerfile?**
  * **`ENTRYPOINT`** defines the main executable that always runs when the container starts (e.g., `["uvicorn", "main:app"]`).
  * **`CMD`** provides default arguments to `ENTRYPOINT` (e.g., `["--port", "8000"]`) that can be easily overridden at runtime via `docker run`.
* **Q: Explain `livenessProbe` vs. `readinessProbe` vs. `startupProbe` in Kubernetes.**
  * **`startupProbe`:** Checks whether the application has finished initializing (critical for slow-loading ML models); disables liveness/readiness checks until it succeeds.
  * **`readinessProbe`:** Determines if a Pod is ready to accept traffic; if it fails, Kubernetes removes the Pod IP from the Service endpoints without restarting it.
  * **`livenessProbe`:** Detects deadlocks or hung processes; if it fails, Kubernetes kills and restarts the container.
* **Q: How do you persist data across container restarts in Kubernetes?**
  * Use **PersistentVolumes (PV)** and **PersistentVolumeClaims (PVC)** backed by external storage (like AWS EBS or EFS) so data survives Pod rescheduling.

---

## 5. Real-Life Docker & Kubernetes Production Debugging Scenarios

### Scenario 1: `CrashLoopBackOff` Immediately After Deployment
* **Symptom:** A newly deployed ML inference Pod starts, crashes within seconds, and Kubernetes repeatedly restarts it with exponential backoff.
* **Root Causes:**
  1. Application error on startup (missing environment variable, syntax error, or inability to download model from S3 due to missing IAM/IRSA permissions).
  2. Failing `livenessProbe` killing the container before a large ML model finishes loading into memory.
* **Debugging Steps:**
  ```bash
  # 1. Check pod status and recent events
  kubectl describe pod <pod-name> -n prod

  # 2. View logs from the crashed container instance
  kubectl logs <pod-name> -n prod --previous
  ```
* **Resolution:**
  * Fix missing ConfigMap/Secret mounts or IAM roles for Service Accounts (IRSA).
  * Configure a **`startupProbe`** with a higher `failureThreshold` so `livenessProbe` does not prematurely kill the container during heavy model initialization.

---

### Scenario 2: `OOMKilled` (Exit Code 137) Under Traffic Spikes
* **Symptom:** Pods randomly restart during peak traffic, and `kubectl describe pod` shows `Last State: Terminated, Reason: OOMKilled, Exit Code: 137`.
* **Root Causes:**
  1. Container memory usage exceeded the Pod's `resources.limits.memory` ceiling, triggering the Linux kernel Out-Of-Memory (OOM) killer.
  2. Running too many Gunicorn/Uvicorn workers (`--workers 8`), where each worker duplicates the ML model in RAM instead of sharing memory.
  3. Unbounded batch sizes or memory leaks when caching request payloads.
* **Debugging Steps:**
  ```bash
  # Check real-time memory consumption vs limits
  kubectl top pods -n prod

  # Inspect termination reason and resource limits
  kubectl get pod <pod-name> -o jsonpath='{.status.containerStatuses[0].lastState}'
  ```
* **Resolution:**
  * Set `requests.memory` equal to `limits.memory` (`Guaranteed` QoS class) for memory-heavy ML workloads so nodes do not overcommit RAM.
  * Reduce worker count or use `--preload` in Gunicorn (or ONNX Runtime / Triton Inference Server) to share model weights across processes.
  * Enforce max batch size limits at the API validation layer.

---

### Scenario 3: `ImagePullBackOff` / `ErrImagePull`
* **Symptom:** Pods remain stuck in `Pending` / `ImagePullBackOff` during a scale-up event or new release.
* **Root Causes:**
  1. Typo in the image tag or pushing to a different registry region.
  2. Expired or missing `imagePullSecrets` for a private registry.
  3. Node IAM role lacks `ecr:BatchGetImage` permissions.
* **Debugging Steps:**
  ```bash
  kubectl describe pod <pod-name> -n prod | grep -A 10 "Events:"
  ```
* **Resolution:** Verify the exact image URI/tag in the Deployment manifest, attach the proper `imagePullSecrets` to the ServiceAccount, or grant ECR read policies to the EKS Node Group IAM role.

---

### Scenario 4: Pod is `Running` and `Ready`, But External Traffic Fails (502 / 504 Errors)
* **Symptom:** `kubectl get pods` shows `1/1 Running`, yet clients calling the API receive `502 Bad Gateway` or `504 Gateway Timeout`.
* **Root Causes:**
  1. **Label/Selector Mismatch:** The Kubernetes `Service` `spec.selector` does not match the `Pod` template labels, resulting in zero endpoints.
  2. **Port Mismatch:** The `Service` `targetPort` points to `80`, while the container listens on `8000` (or binds to `127.0.0.1` instead of `0.0.0.0`).
  3. **Timeout Mismatch:** Inference takes 35 seconds, while the Ingress/ALB idle timeout defaults to 30 seconds (`504 Gateway Timeout`).
* **Debugging Steps:**
  ```bash
  # Check if the Service has registered Pod IPs as endpoints
  kubectl get endpoints <service-name> -n prod

  # Test connectivity directly from inside the cluster
  kubectl port-forward pod/<pod-name> 8000:8000 -n prod
  curl -i http://localhost:8000/health
  ```
* **Resolution:** Align Service selectors and `targetPort`, bind the app server to `0.0.0.0`, and increase Ingress/ALB timeout annotations (`alb.ingress.kubernetes.io/load-balancer-attributes: idle_timeout.timeout_seconds=120`).

---

### Scenario 5: Docker Build Slowness & Bloated Production Images (4GB+)
* **Symptom:** CI/CD pipelines take 15 minutes to build and push images, and Kubernetes node scale-ups are delayed due to slow image downloads.
* **Root Causes:**
  1. Copying the entire source directory (`COPY . .`) *before* running `pip install`, invalidating Docker layer caching on every minor code edit.
  2. Installing full CUDA toolkits, compilers (`gcc`), and PyTorch dev dependencies into the final runtime image.
* **Resolution:**
  * Copy `requirements.txt` first and install dependencies before copying application code to maximize layer cache hits.
  * Use **multi-stage Docker builds** to compile wheels in a builder stage and copy only `/opt/venv` into a `python:3.11-slim` runtime image.
  * Add a `.dockerignore` file to exclude `.git`, local datasets, notebooks, and `__pycache__`.

---

## 6. Data Drift & Model Monitoring in Production

Deploying a model is only the beginning; production ML models degrade silently due to changing real-world distributions.

### Types of Production Drift

1. **Data Drift (Covariate Shift):** The distribution of input features $P(X)$ changes compared to training data, while the underlying relationship $P(Y|X)$ remains unchanged (e.g., inflation shifts user income and transaction amounts upward).
2. **Concept Drift:** The relationship between inputs and the target variable $P(Y|X)$ changes over time (e.g., fraudsters invent a new attack pattern, or consumer buying behavior shifts permanently after a major event).
3. **Prediction Drift:** The distribution of model outputs $P(\hat{Y})$ shifts significantly (e.g., a binary classifier suddenly predicts 45% positive class instead of its historical 8% baseline).
4. **Upstream Data Quality / Schema Drift:** Broken data pipelines causing missing values (`NaN`), renamed columns, unit mismatches (cents vs. dollars), or stale feature store values.

### Statistical Methods to Detect Drift

| Metric / Test | Best For | How It Works & Threshold Rules |
| :--- | :--- | :--- |
| **Population Stability Index (PSI)** | Numeric & Binned Features | Compares baseline vs. production distributions across bins.<br>• `PSI < 0.1`: No significant drift<br>• `0.1 <= PSI < 0.25`: Moderate drift (investigate)<br>• `PSI >= 0.25`: Severe drift (retrain/alert) |
| **Kolmogorov-Smirnov (KS) Test** | Continuous Numeric Features | Non-parametric test measuring maximum distance between two cumulative distribution functions (CDFs). Low p-value (`< 0.05`) signals drift. |
| **Wasserstein Distance (Earth Mover's)** | Continuous Numeric Features | Measures the minimum "cost" to transform one distribution into another; more stable on large datasets than KS test (which becomes overly sensitive). |
| **Chi-Square Test / Jensen-Shannon Divergence** | Categorical Features | Compares expected vs. observed category frequencies or symmetric KL divergence between probability distributions. |

### End-to-End Monitoring Architecture

```text
[Live Inference Traffic]
         │
         ├──► 1. Operational Metrics (Prometheus / CloudWatch)
         │       └─ Latency (p50/p95/p99), Throughput (RPS), HTTP 5xx, GPU/RAM
         │
         └──► 2. Async Data Capture (Kafka / Kinesis / S3)
                     │
                     ▼
         [Scheduled Drift & Quality Job] (Evidently AI / SageMaker Model Monitor / WhyLabs)
           ├─ Schema & Null Checks (Great Expectations)
           ├─ Feature & Prediction Drift (PSI, Wasserstein, JS Divergence)
           └─ Delayed Ground-Truth Join (Precision, Recall, F1, RMSE, Business KPIs)
                     │
                     ▼
         [Alerting & Automated Remediation]
           ├─ Slack / PagerDuty Alerts
           ├─ Shadow / Challenger Model Evaluation
           └─ Automated Retraining Pipeline (Airflow / Step Functions / Kubeflow)
```

---

## 7. Scenario-Based Q&A: Data Drift & Model Monitoring

### Q1: Ground truth labels take 30 to 60 days to arrive (e.g., loan default or churn prediction). How do you monitor model health in the meantime?
**Answer:**
When ground-truth labels are delayed, you rely on **proxy metrics** in near real time:
1. **Data Quality & Schema Assertions:** Verify null rates, out-of-range values, and categorical cardinality immediately on incoming payloads so broken upstream ETL jobs are caught within minutes.
2. **Feature Drift on Top-K Important Features:** Weight drift alerts by SHAP/feature importance. A `PSI > 0.25` on the #1 predictive feature is critical, whereas drift on a low-importance feature may be noise.
3. **Prediction Drift & Confidence Monitoring:** Track shifts in predicted probability distributions and monitor whether predictions cluster near the decision boundary (e.g., `0.45–0.55`), indicating rising model uncertainty.
4. **Short-Horizon Proxy Labels:** Track leading indicators correlated with the final outcome (e.g., 7-day missed payment or app inactivity as an early proxy for 60-day churn).

---

### Q2: Your monitoring system triggers a severe Data Drift alert (`PSI = 0.32`) on a core feature, yet ground-truth accuracy has not dropped. What do you do?
**Answer:**
**Do not automatically retrain immediately.** Data drift without performance degradation often happens when the model generalizes well into a new region of the feature space (e.g., expanding to a new demographic where the underlying decision boundary still holds).
1. **Rule out pipeline bugs:** Check if a unit change (e.g., logging milliseconds instead of seconds) or upstream preprocessing bug caused artificial drift.
2. **Segment performance:** Slice accuracy/F1 across the drifted sub-population to verify there isn't a hidden pocket of high error masked by aggregate metrics.
3. **Update baseline or hold:** If model accuracy remains stable across segments and the data is valid, update the reference baseline distribution to stop alert fatigue while keeping a close watch on delayed ground truth.

---

### Q3: Model accuracy dropped by 12% in production, but input feature distributions show zero Data Drift (`PSI < 0.05`). What happened and how do you fix it?
**Answer:**
This is a classic signature of **Concept Drift**—the statistical distribution of inputs $P(X)$ stayed the same, but the real-world relationship $P(Y|X)$ changed (for example, customer price sensitivity changed due to a competitor's launch, or fraud tactics evolved).
* **Immediate Mitigation:** Adjust classification decision thresholds if precision/recall trade-offs can stabilize business KPIs, or fall back to a rule-based/previous champion model if losses are severe.
* **Long-Term Fix:**
  1. Retrain the model using a **sliding window** of recent labeled data rather than weighting stale historical data equally.
  2. Apply **sample decay weights** so recent observations carry higher loss weight during training.
  3. Engineer new temporal or behavioral velocity features (e.g., rolling 7-day ratios) that capture shifting dynamics faster.

---

### Q4: How do you safely roll out a retrained model to production without risking a bad release?
**Answer:**
Use a progressive validation and deployment pipeline:
1. **Offline Gatekeeping:** Evaluate the candidate model against a holdout golden dataset and slice-based tests (ensuring no regression on critical user segments).
2. **Shadow Deployment:** Deploy the new model alongside the production model. Mirror live traffic asynchronously to the shadow model, log its predictions for comparison, and verify latency/memory footprint—without exposing its outputs to users.
3. **Canary Rollout:** Route a small percentage of live traffic (e.g., 5% -> 25% -> 100%) via Kubernetes Ingress weights or SageMaker Production Variants. Monitor error rates, latency, and business KPIs at each stage, with automated rollback triggers if thresholds breach.
