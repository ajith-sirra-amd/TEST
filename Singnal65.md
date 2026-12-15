
- Test: Signal65’s FullBox HEAVY runs multiple agents on a long, multi-turn task and increases concurrency until the server misses its speed targets.
- Pass criteria: Every agent gets at least 10 output tokens/sec, and 95% get their first token within 60 seconds.
- Benchmark harness: PICARD is the underlying harness Signal65 names.
- Inference engine: vLLM serves the model. Signal65 used vLLM 0.23.1 and 0.30.1 for its published MiniMax-M3 runs on 8× MI355X.


  - FullBox HEAVY is the performance test. Signal65 increases the number of simultaneous agents to see how many the GPU server can handle.
  - PICARD is the agent-task framework. It sets up the work environment, provides tools to the agents, and checks their results.
  - vLLM is the inference server. It runs the model and answers the agents’ requests.

  So if someone asks “What perf test did they run on MI355X?”, the answer is FullBox HEAVY with vLLM serving the model. The exact command Signal65 used to launch the load test is still unverified.

  Signal65 methodology, §§3 and 13 (https://pinnacle.signal65.com/wp-content/uploads/2026/10/Signal65-Pinnacle_Measuring-Correct-Work_v1.1.pdf)

The best public reference is Signal65’s MiniMax-M3 tuning run on 8× MI355X (https://pinnacle.signal65.com/articles/minimax-m3-mi355x-software-tuning-update/). It shows the concurrency sweep and the
  serving changes. The tuned vLLM 0.23.1 build sustained 56 agents at 563 output tok/s. Their newer vLLM 0.30.1 run sustained 56 agents at 668 output tok/s.

  - Perf test: Signal65 calls it FullBox HEAVY. It runs concurrent agents on one long-context, multi-turn task and sweeps concurrency. They report aggregate and per-agent decode rates and time to first
    token (TTFT) at each load. A load passes when every agent gets at least 10 output tok/s and p95 TTFT is within 60 seconds. Context is workload- and tokenizer-dependent. The whitepaper gives roughly 90K
    tokens for Qwen and 58K for MiniMax MXFP8. Methodology, §13 (https://pinnacle.signal65.com/wp-content/uploads/2026/10/Signal65-Pinnacle_Measuring-Correct-Work_v1.1.pdf#page=28) · Full sweep, including
    failing loads (https://pinnacle.signal65.com/#pnc65-gpuvgpu)

  - Client and server: Signal65 identifies PICARD as the underlying execution harness. Its public repo includes a sample src/test_runner.py. vLLM is the serving engine for the cited MI355X runs. I found the
    public sweep and serving configuration details, but couldn’t verify the exact FullBox HEAVY load-driver command or workload config. Those are the two artifacts I’d ask the lab for to reproduce the run.
    PICARD repository (https://github.com/jvroig/picard) · Signal65 benchmark governance (https://pinnacle.signal65.com/benchmark-governance/)


I’d take this on as Signal65’s technical point of contact for MI355X and ROCm. Amazon Ergo MXFP4 is the best first project. Signal65 already has a published PINNACLE baseline on an 8× B300 node with
  104 concurrent agents at its service level and 277 of 280 enterprise tasks completed. We have relevant TokenSpeed work on MI355X and a concrete baseline to design the lab run around. Signal65’s Ergo
  results (https://pinnacle.signal65.com/articles/amazon-ergo-on-signal65-pinnacle-a-surprise-open-weights-option/) · TokenSpeed Ergo work (https://github.com/lightseekorg/tokenspeed/pull/4589)

  I’d propose three steps for the lab.

  1. Give them a reproducible MI355X serving recipe. Pin the container, ROCm and driver versions, serving-engine commit, checkpoint and draft-model revisions, TP/EP layout, context limit, and KV-cache
     settings. Start from a validated build and test the open TokenSpeed optimizations as individual changes.

  2. Run PINNACLE’s workload and diagnose the first failing load. Use the lab’s agent harness, real speculative acceptance, and its published service level of at least 10 output tokens/s for every agent and
     a first token within 60 seconds for 95% of agents. Capture per-agent decode, p95 time to first token, KV-cache pressure, and prefill and decode timings around the first failing concurrency. Pair any
     precision or decoding change with the lab’s correctness run. PINNACLE methodology (https://pinnacle.signal65.com/#methodology) · MI355X results
     (https://pinnacle.signal65.com/articles/mi355x-new-models-pinnacle-gpu-results/)

  3. Give Signal65 the configuration and help interpret the traces. Signal65 runs and grades the publishable benchmark. Our role is to recommend production settings, troubleshoot regressions, and verify the
     configuration details they disclose. Benchmark governance (https://pinnacle.signal65.com/benchmark-governance/)

  Reply to your manager

  > Yes, I can support the Signal65 lab. I’d start with Amazon Ergo MXFP4 on MI355X, give them a reproducible serving configuration, and help them identify what limits agent capacity in their PINNACLE runs.
  > Please introduce me to the lab engineer who owns the MI355X setup so we can agree on the first run and the logs to collect.
