from pathlib import Path

import json
# Example measurements for demonstrating selection. Replace with real Week 11 results.
# Select the highest accuracy, breaking ties by lower latency.
measurements = [
    {"temperature": 0.2, "top_k": 20, "top_p": 0.9, "accuracy": 0.85, "latency_ms": 900},
    {"temperature": 0.7, "top_k": 40, "top_p": 0.95, "accuracy": 0.80, "latency_ms": 1100}
]
best = min(measurements, key=lambda x: (-x["accuracy"], x["latency_ms"]))
decision = {"decision": best, "reason": "Highest accuracy, then lowest latency", "data": "Illustrative measurements"}
Path(__file__).with_name("ADR-001.json").write_text(json.dumps(decision, indent=2))
print(json.dumps(decision, indent=2))

