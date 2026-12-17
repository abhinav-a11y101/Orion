# Orion 1.3 model development

The application upgrade does not imply a newly fine-tuned language model. A deterministic synthetic starter dataset is generated without using private conversations, names, real locations or the original Orion training data. It is deliberately small and is **not a production-quality training corpus**.

1. Run `python training/make_dataset.py`.
2. On a suitable CUDA machine, install compatible PyTorch, Transformers and PEFT versions and obtain a licensed, local Qwen3.5-4B instruct model.
3. Run `python training/train_lora.py --base PATH_TO_LOCAL_MODEL`.

Training is intentionally local-only and aborts if CUDA is unavailable. The adapter pipeline is experimental and has not been run on a GPU. No automatic uploads, billing, or model publication take place. The original model's safety behaviour should be retained; evaluate both benign helpfulness and appropriate boundaries.

Evaluate the base model, original private Orion 1.2 model, and experimental 1.3 adapter against the same independent benchmark before publishing. Review the data for PII, copied material, memorisation risk, and harmful outputs. Do not release private adapters or merged weights. A substantially expanded and independently reviewed dataset is required before claiming quality improvements.

After a successful reviewed fine-tune, `merge_and_convert.py` can merge the local adapter and convert the model to GGUF using the local llama.cpp converter and quantizer. It requires an explicit review flag, a licensed base model and a new output directory. The conversion has not been tested with new 1.3 weights; plan disk space and RAM accordingly. No upload is performed.
