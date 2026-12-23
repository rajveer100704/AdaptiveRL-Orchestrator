# Observability flow (live path)

```mermaid
flowchart LR
    gw[gateway<br/>prometheus_client counters/histograms<br/>FastAPIInstrumentor spans] -- /metrics scrape 5 s --> prom[(Prometheus :9090)]
    prom --> graf[Grafana :3000<br/>docker/dashboards/]
    gw -- OTLP gRPC :4317 --> jae[(Jaeger :16686)]
    gw -- B3 headers injected into<br/>Redis payload --> redis[(Redis Streams)]
    redis --> wm[worker-manager<br/>no metrics endpoint;<br/>extracts B3 from payload]
    wm -- OTLP: worker.process_task span --> jae
    as[autoscaler<br/>span per decision cycle] -- OTLP --> jae
```

Status: **verified by reading the code and by unit tests only. The live stack has not been run in
Phase 1 or Phase 2, so no trace has been observed in Jaeger.**

* Exported by the gateway: `gateway_requests_total`, `gateway_routing_decisions_total{target_queue,policy_version}`,
  `gateway_request_latency_seconds{outcome}`, `gateway_active_requests`, `gateway_request_failures_total{reason}`.
* Worker metrics are defined in `shared/metrics.py` but the worker manager exposes no `/metrics`
  endpoint, so Prometheus does not scrape them (the former `worker-small`/`worker-large` targets did
  not exist and were removed).
* Trace context (B3) is injected into the Redis payload at enqueue. In code, it is extracted by
  `workers/worker_pool_manager.py::_process_message`, which opens a `worker.process_task` span with the
  extracted context as parent, through its own OTLP tracer (`service.name=worker-manager`). Whether
  that span actually appears under the gateway trace in Jaeger is **not verified** (no live run).
* Phase 2 fixed a defect on that path: `consume()` JSON-decodes every field, so `x-b3-sampled: "1"`
  arrived as the integer `1`; the worker now passes only the propagation headers, as strings
  (`tests/test_gateway_components.py::test_worker_trace_carrier_survives_json_decoding`, a unit test
  of extraction, not of export).
* Correction history: the Phase 1 version of this page said no consumer extracts the context. That was
  wrong (the search missed the pool manager).
* To verify live: `docker compose up -d`, then `python benchmarks/live_validation.py`; it records
  whether gateway traces contain a `worker.process_task` span.
