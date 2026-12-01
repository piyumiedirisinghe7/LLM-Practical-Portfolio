# Lab 4 - Fine-Tuning an LLM using LoRA/QLoRA

## Laboratory Session
Lab 4 - Fine-Tuning an LLM using LoRA. Completed on 30 November 2026 (CPU fallback, due to GPU quota limits).

## Objective
The objective of this lab was to fine-tune a pre-trained Large Language Model (Qwen2.5-0.5B-Instruct) on a custom domain-specific dataset using Parameter-Efficient Fine-Tuning (PEFT), specifically LoRA. This adapts a large model to a new task while training only a small fraction of its parameters.

## Tasks and Implementation
Notebook: [`notebooks/lab04_fine_tune.ipynb`](notebooks/lab04_fine_tune.ipynb)

1. **Install libraries:** Installed `transformers`, `datasets`, `peft`, `trl` and `accelerate`.
2. **Hardware and model setup:** Because the Colab GPU quota was exhausted, the model was loaded on CPU using `torch.float32` (2 CPU cores). Model: `Qwen/Qwen2.5-0.5B-Instruct` (about 494M parameters). An earlier run on 29 November used a Tesla T4 GPU (15 GB).
3. **Dataset creation:** Created a custom dataset of 30 question-and-answer pairs for a fictional "Computer Shop" (the addresses, prices and phone numbers are invented).
4. **LoRA configuration:** Configured LoRA with `r=8`, `lora_alpha=16` and `target_modules=["q_proj", "v_proj"]`. Only 0.1% (540,672) of the parameters were trainable. **QLoRA was not used** because the run was on CPU (no `bitsandbytes`) and the model is small (0.5B).
5. **Training:** Used `SFTTrainer` for 5 epochs (75 steps) on CPU. A `torchao` ImportError was fixed by uninstalling `torchao`, and CPU training was slow.
6. **Testing:** Evaluated 10 questions (5 seen, 2 paraphrased, 3 new). `model.disable_adapter()` was used to get the base model's answers and compare them with the fine-tuned model.

## Results and Evidence
- **Training loss:** The final loss at step 75 was **0.606**. The average training loss over the run was **0.75**.
- **Comparison test:**
  - **Style:** The base model gave long, generic answers. The fine-tuned model gave direct, short answers in the shop's voice (e.g. "Most repairs take 2-3 business days.").
  - **Seen questions:** 2 out of 5 were correct (repair time, printers). 3 out of 5 were wrong: student discount (it said 50% instead of 10%), opening hours (it said 7 days, 9-5 instead of Mon-Sat, 9-6) and location (it said San Francisco instead of 123 Tech Street).
  - **New questions:** The model gave fluent answers, but they were **hallucinated facts** (e.g. "international shipping for orders over $50", which is not in the dataset). This is a bad outcome, not a good one.

![Hardware check (CPU)](screenshots/01-hardware-cpu.png)
![Earlier GPU run (Tesla T4)](screenshots/01b-gpu-t4-earlier.png)
![Model load](screenshots/02-model-load.png)
![Dataset](screenshots/03-dataset.png)
![LoRA config](screenshots/04-lora-config.png)
![Training loss](screenshots/05-training.png)
![Base vs fine-tuned comparison](screenshots/06-comparison.png)

## Observations
- **Base vs fine-tuned style:** The base model was descriptive and generic. The fine-tuned model was direct and concise, matching the shop domain.
- **Seen questions (2/5 correct):** I think this happened because there were only 30 examples, the model is small (0.5B), and LoRA was applied only to `q_proj` and `v_proj` with `r=8`. Also, the loss is calculated on the full prompt (including the question tokens), not just the answer tokens. It is not because of CPU training: CPU vs GPU changes only the speed, not the model quality.
- **New questions:** The fluent but hallucinated answers show that LoRA changed the style but did not guarantee factual accuracy. This is a reason why RAG is needed for exact facts.
- **Fine-tuning vs RAG:** For exact facts, RAG is better because it retrieves the answer from a specific document and reduces hallucination. Fine-tuning is better for changing style and tone.
- **Problems hit:** A `torchao` ImportError (fixed with `!pip uninstall -y torchao`). The GPU quota was exhausted, so training ran on CPU, which was slow.
- **GPU for LLM fine-tuning:** I used a Tesla T4 (15 GB) in the earlier run. GPUs are useful because they perform the parallel matrix multiplications at the core of Transformers much faster than CPUs.

## Learning Outcomes
- I learned how to configure and apply LoRA to a pre-trained LLM using the `peft` library.
- I gained practical experience with Hugging Face `transformers`, `datasets` and `trl`.
- I learned how to troubleshoot environment errors (GPU data type support and `torchao` version conflicts) during model training.

## AI Use Declaration (this lab)
I used AI assistance to understand the LoRA setup, troubleshoot the `torchao` error, and check and format the README. I ran the code, and I checked the numbers in this README against my notebook outputs.


