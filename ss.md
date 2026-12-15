
- Test: Signal65’s FullBox HEAVY runs multiple agents on a long, multi-turn task and increases concurrency until the server misses its speed targets.
- Pass criteria: Every agent gets at least 10 output tokens/sec, and 95% get their first token within 60 seconds.
- Benchmark harness: PICARD is the underlying harness Signal65 names.
- Inference engine: vLLM serves the model. Signal65 used vLLM 0.23.1 and 0.30.1 for its published MiniMax-M3 runs on 8× MI355X.
