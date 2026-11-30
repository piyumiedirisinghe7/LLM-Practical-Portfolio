# Lab 3 - Developing a Tiny Transformer Language Model

## Laboratory Session
Lab 3 - Developing a Tiny Transformer Language Model. Completed on 30 November 2026 (Google Colab, CPU backend due to GPU quota limits).

## Objective
To build a small character-level Transformer language model from scratch in PyTorch, train it on the TinyStories dataset to predict the next character, and observe how the number of layers, attention heads and training iterations affect loss, perplexity and generated text.

## Tasks and Implementation
The implementation follows the structure of Andrej Karpathy's "Let's build GPT: from scratch, in code, spelled out" (see References). Notebook: [`notebooks/lab03_tiny_transformer.ipynb`](notebooks/lab03_tiny_transformer.ipynb).

1. **Load and explore the dataset:** loaded the first 5,000 stories of `roneneldan/TinyStories` and checked their length (average 835 characters / 162 words; min 253 / 48, max 4,123 / 837).
2. **Preprocess and tokenize:** joined 2,000 stories into one text of 1,702,919 characters and used a character-level tokenizer (vocabulary size 80) with `stoi` / `itos` mappings and `encode` / `decode` functions.
3. **Prepare training data:** 90/10 train/validation split; `get_batch` builds input sequences `x` and targets `y` (x shifted by one character) with `block_size = 128` and `batch_size = 64`.
4. **Build the architecture:** `Head` (causal self-attention), `MultiHeadAttention`, `FeedForward`, `Block` (residual connections + LayerNorm) and `TinyGPT` (token + positional embeddings, 4 blocks, 6 heads, `n_embd = 192`, dropout 0.1).
5. **Initialise:** 1.83 M parameters, cross-entropy loss, AdamW optimiser (learning rate 1e-3).
6. **Train and monitor:** 700 iterations total (200 + 500), train/validation loss recorded every 100 steps.
7. **Evaluate:** final validation loss 1.11, perplexity ~3.03.
8. **Generate text:** generated stories from a prompt.
9. **Experiments:** compared four configurations (table below).
10. **Save:** model weights and configuration saved as `results/tinygpt_baseline.pt`.

## Results and Evidence
| Run | Layers | Heads | Iterations | Params | Train loss | Val loss | Perplexity |
|---|---|---|---|---|---|---|---|
| A | 4 | 6 | 1500 | 1.83 M | 1.0494 | 1.1310 | 3.10 |
| B | 2 | 6 | 1500 | 0.94 M | 1.1378 | 1.2078 | 3.35 |
| C | 4 | 2 | 1500 | 1.83 M | 1.0571 | 1.1347 | 3.11 |
| D (baseline) | 4 | 6 | 3000 | 1.83 M | 0.9251 | 1.0308 | 2.80 |
| *Final CPU run* | 4 | 6 | 700 | 1.83 M | 1.0333 | 1.1166 | 3.05 |

![GPU (CPU run)](screenshots/00-gpu.png)
![Dataset and length statistics](screenshots/01-dataset.png)
![Tokenization](screenshots/02-tokenization.png)
![Training batches](screenshots/03-batches.png)
![Training log](screenshots/06-training-log.png)
![Loss curves](screenshots/07-loss-curve.png)
![Perplexity](screenshots/08-perplexity.png)
![Generated text](screenshots/09-generated-text.png)
![Experiments](screenshots/10-experiments.png)

## Observations
- **Layers (A vs B):** Layers 4 ඉඳන් 2 ට අඩු කරද්දි model එකේ ඉගෙන ගන්න පුළුවන් capacity එක අඩු වෙනවා, ඒත් පොඩි dataset එකකට 2 layers වුණත් ප්‍රමාණවත් කියලා මට හිතෙනවා (perplexity 3.10 vs 3.35).
- **Heads (A vs C):** `n_embd` (192) fix නිසා heads 6 ඉඳන් 2 ට වෙනස් කරද්දිත් parameters එකම 1.83M, ඒකයි perplexity එකේ ලොකු වෙනසක් නොආවේ (3.10 vs 3.11).
- **Iterations (A vs D):** Iterations 1500 ඉඳන් 3000 ට දෙගුණ කරද්දි loss 1.1310 ඉඳන් 1.0308 ට බැස්සා. ඒකෙන් කියන්නේ layers/heads වෙනස් කරනවට වඩා iterations වැඩි කිරීම performance එකට වඩා හොඳයි කියලා.
- **Single run:** A vs C අතර 0.01 වගේ වෙනසක් ආවේ random initialization එකේ බලපෑම නිසා වෙන්න පුළුවන්. ඒක තහවුරු කරන්න අඩුම තරමේ seeds 3ක් වත් run කරන්න ඕනේ.
- **Generated text:** A එකේ "There were two friend" කියලා ආවට, C එකේ "achildenly with one snack" වගේ අමුතු වචන ආවා. ඒත් අපේ අලුත් CPU run එකේ (700 iters) "One day he wanted to scove old peopection" වගේ හොඳ text එකක් ආවා. ඒකෙන් පේනවා iterations වැඩි කරද්දි text quality එක වැඩි වෙනවා කියලා.
- **Problem I hit:** Running the training cell separately gave `NameError: name 'TinyGPT' is not defined` because the cells above had not been run in the new session. I fixed it by running all cells in order with Run all. A `try/except` wrapper added by an AI assistant hid the real error, so I removed it.

## Mechanisms that improve performance (lab sheet question)
- **Residual connections (`x + ...`):** Input එක output එකට එකතු කිරීමෙන් gradients හොඳට flow වෙන්න සහ deep networks වල vanishing gradient ප්‍රශ්නය අඩු කරන්න උදව් වෙනවා.
- **LayerNorm:** Layer එකක් ඇතුලේ activations stable කරලා training එක වේගවත් කරනවා.
- **Causal mask:** Future tokens බලන්න බැරි වෙන්න block කරනවා, එතකොට model එකට තමන්ට ඉදිරියෙන් තියෙන දේවල් "බලලා" cheat කරන්න බෑ.
- **Multi-head attention:** විවිධ heads වලට විවිධ patterns (උදා: grammar, meaning) එකවර ඉගෙන ගන්න පුළුවන් නිසා model එකේ ධාරිතාව වැඩි වෙනවා.
- **Positional embedding:** Transformer එකට sequence එකේ අකුරු වල පිහිටීම (order) දැනගන්න බැරි නිසා, ඒක දැනගන්න positional embeddings අවශ්‍යයි.
- **Dropout:** Training එකේදි random nodes කිහිපයක් disable කරලා overfitting අඩු කරනවා.

## Learning Outcomes
- මම මුලින්ම Transformer architecture එකේ කොටස් (attention, feed-forward, blocks) එකින් එක හදලා, ඒවා එකට එකතු කරලා TinyGPT model එකක් හදන්න ඉගෙන ගත්තා.
- Hyperparameters (layers, heads, iterations) වෙනස් කරද්දි model එකේ performance (loss/perplexity) වෙනස් වෙන විදිහ මම ප්‍රායෝගිකව බලලා තේරුම් ගත්තා.
- Colab එකේ CPU එකේ run කරද්දි එන errors (cells පිළිවෙලට run කරන්න ඕන කියන එක) හරියට හදාගන්න ඉගෙන ගත්තා.

## AI Use Declaration (this lab)
I followed Karpathy's "Let's build GPT" tutorial for the architecture. I used AI assistants during this lab: Claude for explanations, hints and language polishing; Gemini (Colab) for the plotting, perplexity and experiment cells; and DeepSeek for an earlier version of the Block, TinyGPT and training code. I ran and tested all the code, and the observations are my own.

## References
- Karpathy, A. (2023) *Let's build GPT: from scratch, in code, spelled out* [Video]. YouTube. Available at: https://www.youtube.com/watch?v=kCc8FmEb1nY
- Eldan, R. and Li, Y. (2023) *TinyStories: How small can language models be and still speak coherent English?* arXiv:2305.07759.
- Vaswani, A. et al. (2017) 'Attention is all you need', *Advances in Neural Information Processing Systems*, 30.