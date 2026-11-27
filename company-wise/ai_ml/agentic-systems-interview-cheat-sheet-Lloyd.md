# AI Engineering & Agentic Systems Interview Cheat Sheet

A comprehensive, production-ready reference covering **GCP Data & Graph Architectures**, **Agent Loops & Streaming**, **Agentic Observability (APM)**, **Debugging Latency & Downstream Failures**, and the **Agent2Agent (A2A) Protocol**.

---

## Table of Contents
1. [Generating Embeddings in Google Cloud BigQuery](#1-generating-embeddings-in-google-cloud-bigquery)
2. [BigQuery vs. Cloud Spanner Graph (Including Geohashing)](#2-bigquery-vs-cloud-spanner-graph-including-geohashing)
3. [Agent Loop & Streaming State (ReAct Pattern)](#3-agent-loop--streaming-state-react-pattern)
4. [Debugging High Latency (12s+) in Agentic Applications](#4-debugging-high-latency-12s-in-agentic-applications)
5. [Detecting Slow or Failing Databases in Agentic Apps](#5-detecting-slow-or-failing-databases-in-agentic-apps)
6. [Agentic Observability & APM Instrumentation](#6-agentic-observability--apm-instrumentation)
7. [Debugging Failing Downstream Services & External APIs](#7-debugging-failing-downstream-services--external-apis)
8. [Agent2Agent (A2A) Protocol vs. MCP](#8-agent2agent-a2a-protocol-vs-mcp)

---

## 1. Generating Embeddings in Google Cloud BigQuery

**Question:** *Can we generate embeddings directly inside Google Cloud BigQuery?*

### Core Answer
**Yes.** BigQuery ML enables vector embedding generation for text, images, video, and structured tabular data using standard SQL—without exporting data or maintaining external pipelines.

### Key Capabilities
* **`AI.GENERATE_EMBEDDING`:** Batch-generates embeddings for text tables or Cloud Storage object tables (images/videos) via remote Vertex AI / Gemini models (e.g., `gemini-embedding-2`, `multimodalembedding@001`).
* **`ML.GENERATE_EMBEDDING`:** Supports both remote foundation models and native BigQuery ML models (PCA, Autoencoders, Matrix Factorization) for structured numeric/categorical data.
* **Autonomous Embedding Generation:** Automatically generates and updates an embedding column in the background whenever rows are inserted or modified.

### SQL Workflow
```sql
SELECT *
FROM AI.GENERATE_EMBEDDING(
  MODEL `your_project.your_dataset.your_embedding_model`,
  (SELECT your_text_column AS content FROM `your_project.your_dataset.your_table`)
);
```
*(Follow up with `CREATE VECTOR INDEX` and `VECTOR_SEARCH` / `AI.SEARCH` for semantic retrieval.)*

---

## 2. BigQuery vs. Cloud Spanner Graph (Including Geohashing)

**Question:** *If we can generate embeddings and run vector search in BigQuery, why do we need Cloud Spanner Graph—especially for geohashing applications?*

### Core Answer
**BigQuery is an offline analytical data warehouse (OLAP), whereas Cloud Spanner Graph is a real-time, strongly consistent operational database (OLTP) built for millisecond multi-hop traversal.**

### Comparison Matrix

| Dimension | BigQuery (Vector & Graph) | Cloud Spanner Graph |
| :--- | :--- | :--- |
| **Primary Workload** | Offline batch analytics, enrichment, reporting | Live user-facing apps, real-time AI agents |
| **Query Latency** | Seconds to minutes | Single-digit milliseconds |
| **Write Concurrency** | Batch loads & streaming appends | High-frequency, strongly consistent read/writes |
| **Spatial / Geohashing** | Native `GEOGRAPHY` type & `ST_*` functions | No native spatial type; uses **Geohash strings** or **Google S2 cell IDs** (64-bit integers) indexed as keys/nodes |
| **Best AI / Graph Use Case** | Bulk historical clustering, offline RAG prep | Live **GraphRAG**, fraud rings, real-time dispatch & proximity discovery |

### Why Spanner Graph Excels for Geohashing
* **Spatial Grids as Graph Nodes:** Model Geohash prefixes or S2 cell IDs as nodes/indexed properties connected via edges (`LOCATED_IN`, `ADJACENT_TO`).
* **Single-Hop Hybrid Queries:** Combine geohash prefix scans + multi-hop relationship traversal + vector similarity in one ISO GQL query (e.g., *"Find drivers in my geohash or neighboring cells with high ratings who match my route embedding"*).
* **Geo-Partitioning:** Store regional graph partitions physically close to users for ultra-low latency.

---

## 3. Agent Loop & Streaming State (ReAct Pattern)

**Question:** *What is an agent loop, and how does state streaming work in the ReAct pattern?*

### Core Answer
At its core, an **agent loop** is a **bounded `for` or `while` loop** iterating over the agent's state (`Thought` -> `Action` -> `Observation`) until the LLM emits a final answer (no tool calls) or hits `max_iterations`.

### Reference Execution Pattern
```python
for step in range(max_iterations):
    # 1. Stream LLM Reasoning (Thought) or Tool Call (Action)
    response = llm.stream(messages, tools=tools)
    yield_to_client(response)  # Emit live chunks via SSE / WebSockets

    # 2. Exit Condition: No tool requested -> Final Answer reached
    if not response.tool_calls:
        break

    # 3. Execute Action & Append Observation to State
    for call in response.tool_calls:
        observation = execute_tool(call)
        messages.append(observation)
        yield_to_client({"type": "observation", "data": observation})
```

### Interview Talking Points
* **Perceived Latency:** Even if 3 loop iterations take 10–12 seconds total, streaming intermediate `Thought` and `Action` events via **SSE or WebSockets** gives the user immediate feedback in `<500ms`.
* **Safety Guardrail:** Always enforce `max_iterations` to prevent infinite loops and runaway token spend.

---

## 4. Debugging High Latency (12s+) in Agentic Applications

**Question:** *Your agentic application is taking 12 seconds to respond, which is unacceptable. How do you debug it?*

### Common Interview Trap to Avoid
* **Do NOT start by blaming offline ingestion.** Ingestion happens asynchronously offline; unless files are embedded synchronously during the live user turn, it does not cause live query latency.
* **Do NOT guess retrieval first without checking traces.** Vector search typically takes `20–100ms`. The #1 culprit in agentic systems is **sequential LLM round-trips** (e.g., 4 LLM calls at 3 seconds each = 12 seconds).

### Senior-Level Step-by-Step Debugging Approach
1. **Open the Distributed Trace Waterfall First:** Inspect the `trace_id` flamegraph in your APM to separate **LLM inference time** (`TTFT` + generation) from **tool/DB I/O** and orchestration overhead.
2. **Count Sequential LLM Loop Iterations:** Check if the agent is over-thinking (Router -> Planner -> Tool -> Reflect -> Answer). Collapse unnecessary steps, parallelize independent tool calls (`asyncio.gather`), and route simple classification/routing steps to fast lightweight models (e.g., Gemini Flash / GPT-4o-mini).
3. **Audit Context & Output Bloat:** Check if oversized RAG chunks or raw tool JSON payloads inflated `input_tokens` (spiking **Time to First Token / TTFT**) or if verbose reasoning inflated `output_tokens`.
4. **Inspect Retrieval & External Tools:** Verify whether a recent index change caused a full table/vector scan, or if a downstream API/database is hanging without a timeout.
5. **Stream Tokens & Progress Events:** Stream intermediate loop states and response tokens to drop perceived latency below 1 second.

---

## 5. Detecting Slow or Failing Databases in Agentic Apps

**Question:** *How do you detect and handle a database that is failing or responding too slowly inside an agentic application?*

### 4-Layer Defense & Detection Strategy
1. **Strict Tool Timeouts & Telemetry:** Wrap every DB tool with client-side timeouts (`asyncio.wait_for`) and DB-level `statement_timeout` / RPC deadlines. Record `duration_ms`, `row_count`, and `error_code` on the tool span.
2. **Structured Error Observations (Prevent Retry Loops):** Never swallow exceptions or return vague strings. Return machine-readable JSON to the agent state:
   ```json
   {"status": "error", "reason": "DB_TIMEOUT", "retryable": false}
   ```
   This stops the LLM from blindly retrying the exact same failing query 5 times.
3. **Circuit Breakers:** Track consecutive failures across requests. When tripped (`OPEN`), fail fast in `<1ms` so the agent falls back gracefully instead of waiting on timeouts every turn.
4. **Correlate Trace IDs with DB Insights:** Compare `tool.db_query` span latency against **Connection Pool metrics** (pool exhaustion) and **DB Query Insights** (Spanner Query Insights / `pg_stat_statements` / BigQuery `INFORMATION_SCHEMA`) to catch unindexed LLM-generated SQL/GQL queries.

---

## 6. Agentic Observability & APM Instrumentation

**Question:** *How do you design observability for an agentic application using an existing APM, and what data do you capture?*

### Trace Hierarchy (OpenTelemetry GenAI Conventions)
* **Root Trace (`trace_id` / `request_id`):** End-to-end user request.
* **Agent / Subagent Spans (`span_id`, `parent_span_id`):** Tracks each loop iteration (`agent.iteration_step`) and subagent delegation.
* **LLM Generation Spans:** Tracks model name, TTFT, total latency, and finish reason (`stop` vs. `tool_calls`).
* **Tool / Retrieval Spans:** Tracks DB queries, vector searches, and external API calls.

### Essential Telemetry to Capture
* **Routing & Versioning:** `user_id`, `session_id`, `agent_name`, `subagent_route`, `model_version`, `prompt_version`.
* **Token Economics:** `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `cached_tokens`, and estimated cost per span.
* **Tool & Payload Metrics:** `tool.name`, `tool.status`, `tool.output_bytes` (detects oversized payloads), and `retry_count`.
* **Payloads & Reasoning (in Correlated Logs, NOT Metric Tags):** Log the user query, `Thought` trace, tool arguments, and outputs tied to `trace_id` (with PII redaction) to avoid high-cardinality tag explosion in APM billing.
* **Quality Evaluations:** Attach user feedback (thumbs up/down) and asynchronous **LLM-as-a-Judge** scores (faithfulness, tool accuracy) to the `trace_id`.

---

## 7. Debugging Failing Downstream Services & External APIs

**Question:** *If a downstream service or external API is failing in an agentic application, how do you debug it?*

### Sharp Terminology & Distinctions
* Use **`4xx` (client errors)** and **`5xx` (server errors)**—always 3 digits.
* **Internal Microservices vs. External Third-Party APIs:** For internal services, filter downstream **Kubernetes pod logs** using the propagated W3C `traceparent` / `trace_id`. For external third-party APIs (where you cannot access their pods), inspect **your own outbound HTTP client spans/logs** (request payload, headers, status code, response body).

### Debugging Checklist
1. **Trace the `trace_id` Across Boundaries:** Locate the exact failing downstream span in your APM and check if the agent got stuck in an automated retry loop.
2. **Separate `4xx` (LLM Hallucination) from `5xx` (Service Outage):**
   * **`400 / 422` (`4xx`):** In agentic apps, this frequently means **the LLM hallucinated invalid tool arguments** (wrong date format, `null` ID, missing parameter). Inspect the exact tool arguments in the trace and tighten your tool schema/prompt.
   * **`500 / 502 / 503 / 504` (`5xx`):** The downstream service itself is failing or overloaded.
3. **Check Auth (`401/403`) & Burst Rate Limits (`429`):** Expired OAuth tokens or parallel agent tool calls spiking QPS often trigger `401/403/429` errors.
4. **Verify Graceful Degradation:** Ensure your tool wrapper returns a structured non-retryable error on `5xx` outages so the agent stops hammering the failing downstream pods.

---

## 8. Agent2Agent (A2A) Protocol vs. MCP

**Question:** *What is the A2A protocol? Explain with an example and contrast it with MCP.*

### Core Definition
The **Agent2Agent (A2A) protocol** (open standard under the Linux Foundation, originally launched by Google) enables independent AI agents built across different frameworks (e.g., LangGraph, Google ADK, CrewAI) or organizations to discover, authenticate, and collaborate over **HTTP(S) + JSON-RPC 2.0 + SSE** without exposing internal prompts, memory, or proprietary tools.

### Core Building Blocks
* **Agent Card (`/.well-known/agent.json`):** Public metadata advertising an agent's capabilities, endpoint URL, and authentication requirements.
* **Client Agent vs. Remote Agent:** The Client delegates subtasks; the Remote Agent acts as an opaque specialist.
* **Stateful Task Lifecycle:** `submitted` -> `working` -> `input-required` -> `completed` / `failed`.
* **Messages & Artifacts:** Multi-turn context exchanged via `Messages`; final deliverables returned as `Artifacts`.

### Real-World Example: Corporate Travel Booking
1. **Discovery:** A **Personal Assistant Agent (Client)** reads the Agent Cards of an internal **HR Policy Agent** and an external **Travel Booking Agent**.
2. **Policy Subtask:** Client sends an A2A `Task` to the HR Policy Agent -> receives an `Artifact` with budget rules (`max_hotel_per_night: 12000`, `class: Economy`).
3. **Booking Subtask:** Client delegates booking to the Travel Agent with those constraints, receiving live SSE progress events (`working: searching flights...`) and final ticket/hotel `Artifacts`.

### A2A vs. MCP

| Protocol | Scope | Analogy |
| :--- | :--- | :--- |
| **MCP (Model Context Protocol)** | Connects **one agent to its tools and data** (DBs, APIs, files). | Giving a mechanic a wrench and scanner. |
| **A2A (Agent2Agent Protocol)** | Connects **one autonomous agent to another autonomous agent**. | Two mechanics coordinating a repair across teams. |
