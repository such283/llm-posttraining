# Independent Study — Advisor Discussion Notes

**CIS 6900 · Fall 2026 · Qwen2.5-7B post-training and INT4 inference**

These are preparation notes, not a speech to memorize. Answer only from evidence you can locate in your repository or experiment logs.

## A 60-second summary

> I built an end-to-end post-training and inference pipeline for Qwen2.5-7B: QLoRA SFT on no_robots, DPO on UltraFeedback, merging adapters into BF16, then GPTQ and AWQ 4-bit quantization with both generic and chat calibration datasets. I evaluated Base, SFT, and DPO on 541 IFEval prompts in raw and chat-templated settings, and ran IFEval on the four INT4 variants. DPO improved over SFT on both prompt formats, although the original Base model was strongest under chat templating. GPTQ reduced the saved model size by 63.4%; in a preliminary synthetic vLLM workload both GPTQ and AWQ reached about 1.66× BF16 total throughput. The study was limited by compute: I did not complete the full concurrency, latency, knowledge-regression, or custom-kernel experiments.

## Technical questions to be ready for

**1. Why did you choose Qwen2.5-7B Base rather than an Instruct checkpoint?**

Starting from a base model makes the Base → SFT → DPO progression interpretable. Pre-existing instruction tuning in an Instruct checkpoint would complicate attribution of changes to our fine-tuning stages. This choice also makes the low Base/SFT IFEval numbers less surprising.

**2. What does QLoRA actually train? Is it the same as GPTQ INT4?**

No. QLoRA keeps the frozen backbone in 4-bit NF4 during fine-tuning and learns low-rank adapters; it is a memory-saving training method. We merged the learned adapters into a BF16 model, then separately created deployment-oriented weight-only INT4 GPTQ/AWQ checkpoints. This second quantization introduces an additional potential source of error.

**3. Why must DPO start from SFT?**

DPO optimizes preference likelihood relative to a reference policy. The intended comparison is with the SFT policy, not a raw pretrained base. In our pipeline the DPO adapter was trained on the SFT policy and merged into the SFT-merged backbone.

**4. How does DPO work?**

The objective increases the relative log-probability of a chosen response compared with a rejected response, using a reference-policy likelihood ratio and a beta-controlled preference scale. Unlike classic RLHF, it does not separately train a reward model and run PPO. The chosen and rejected responses must share the same prompt.

**5. Why did DPO improve on SFT but not always the original Base?**

The measured claim is restricted: DPO had higher IFEval strict accuracy than SFT under both formats, but Base CHAT was 37.52% while DPO CHAT was 33.27%. Possible explanations include dataset alignment, limited training, evaluation format, and tuning trade-offs; the experiments do **not** isolate a single cause. Avoid claiming DPO is universally better or worse.

**6. Why evaluate both RAW and CHAT?**

Chat templates add structural tokens and boundaries; they change what the model receives. Comparing different models under different formats could misattribute a prompt-format effect to training. All main checkpoints were evaluated separately in both modes.

**7. How do GPTQ and AWQ differ?**

GPTQ approximately minimizes weight-quantization error using second-order information from calibration activations. AWQ uses activation awareness to identify and rescale sensitive channels before quantization. They are different algorithms, but our practical recipes also differ in symmetric (GPTQ) versus asymmetric (AWQ) quantization, so the results are not a clean algorithm-only comparison.

**8. Why two calibration datasets?**

To test whether quantization sensitivity changes with the activation distribution: generic WikiText-2 text versus chat-formatted data drawn from the SFT source. Each used 128 examples, seed 42, and a 512-token cap. Because chat calibration comes from the same source distribution as SFT, it is not an independent distributional generalization test.

**9. Why doesn't 4-bit storage mean exactly 75% size reduction?**

Not every tensor is quantized to 4 bits (e.g., embeddings, output head or normalization layers); scales, zero points, metadata, and packing introduce overhead. We measured a checkpoint reduction from 14.19 GB to 5.19 GB, **63.40%**, not a theoretical 75%. It is *not* a GPU peak-memory claim.

**10. What does your throughput number actually mean?**

We ran 64 synthetic requests, 256 input and 128 output tokens each, after four warm-ups. BF16 had 3,844.62 total tokens/s; GPTQ generic had 6,383.47; AWQ generic had 6,376.23. The ~1.66× ratio is from **one timed run** for each configuration on an A100 80 GB. It does not establish latency gains, general workload performance, or an efficiency crossover.

**11. Does the tiny GPTQ–AWQ throughput difference matter?**

No evidence of a reliable ranking: the total-throughput values differ by around 0.1%, with no repeated trials or confidence interval. It would be misleading to claim GPTQ definitively beats AWQ.

**12. What about TTFT, TPOT, MMLU, ARC, WikiText perplexity, and the Triton kernel?**

These were in the revised plan but were **not completed**. Accordingly, the report does not claim measured knowledge retention, an alignment tax, batch-size crossover, latency distribution, or a new kernel speedup. The reduced scope should be discussed openly with the advisor.

**13. What was the most difficult engineering bug?**

The calibration script initially appeared to produce two-token conversations for all 9,500 no_robots rows. In the installed Transformers version, `apply_chat_template()` returned a mapping whose length was two **keys**, not two tokens. Setting `return_dict=False`, plus explicit sample-length assertions, fixed the issue and verified 128 chat samples (72–512 tokens). This illustrates why inspecting data structure, not just outputs, matters.

**14. What did you learn about serving?**

Prefill and decode have different compute/memory behavior; KV-cache size grows with sequence length and batching. vLLM's scheduling and paged KV management affect efficiency. I learned to distinguish prompt/output/total tokens per second from latency to first token and per-token generation latency. This project produced preliminary throughput numbers but not a full systems profile.

**15. What would you do first with another free GPU allocation?**

First, run MMLU/ARC/WikiText perplexity for Base, SFT and DPO, then a matched concurrency sweep (1/4/16/64) with three measured repetitions and TTFT/TPOT logs. Only then attempt the optional Triton or Nsight systems extension. These are next experiments, not completed results.

## Materials to have open during the meeting

- `report/CIS6900_Independent_Study_Research_Paper.tex`
- `results/eval_sft_vllm/summary.json`
- DPO and quantized lm-evaluation-harness result JSONs (if present)
- `results/throughput/*.json`
- `configs/sft_full.yaml`, `configs/dpo_full.yaml`
- `scripts/prepare_calibration.py`, `scripts/quantize_gptq.py`, `scripts/quantize_awq.py`

If a metric is missing from the checked-in files, say you have the completion log but cannot currently retrieve the numeric artifact. Do not improvise a value.

## Questions about scope and research contribution

**16. Is this novel research or mostly using existing tools?**

This is an empirical implementation and learning study, not a new algorithm. The contribution is a controlled end-to-end comparison of model adaptation, calibration distribution, instruction-following behavior, and preliminary serving throughput on one model/hardware configuration. The evidence is valuable as an independent-study outcome, but it is not enough to claim a new general-purpose inference technique.

**17. How would you characterize the project completion honestly?**

The training and four-variant quantization pipeline was completed. The raw/chat IFEval matrix for Base/SFT/DPO was completed; all four INT4 IFEval jobs were reported completed, but two result values remain unavailable for independent verification. A single-run throughput comparison was completed. The knowledge-regression, crossover/latency sweep, repeated benchmark trials and planned systems extension were not performed.

**18. If the professor asks whether the 1.66x speedup is an apples-to-apples comparison?**

For that synthetic benchmark, the checkpoint family, A100 GPU, input/output lengths, prompt count, warm-up request count and vLLM settings were matched. However, it was a single run per model, not a repeated statistical evaluation, and model-specific kernels and quantization formats may differ. So it is an observed workload-specific throughput ratio, not a general speedup theorem.

**19. What should you say about missing quantized IFEval scores?**

I can show job completion in the execution history, but I will not give exact scores until I retrieve the `lm-evaluation-harness` JSON artifacts. I prepared a CPU-only parser that records each score with the source file path and SHA-256 checksum. Recovering them changes the reporting completeness, not the underlying model training.
