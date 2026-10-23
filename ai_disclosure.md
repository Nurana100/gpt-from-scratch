\# AI disclosure



Tool used: Claude (Anthropic), in the chat interface. No other AI tools were used.



| Part | Category | What I did myself |

|---|---|---|

| A. Tokenizer | code generation, concepts | Claude provided the BPE code and explained the merge and tie-break rules. I created the files, trained the tokenizer on the training split only (768 merges), checked that decode(encode(text)) == text on the full text, and saved the first 10 merges for the report. |

| B. Model | code generation, concepts | Claude provided the Transformer code and explained each component. I ran the tests myself: the parameter count (936,192) matches the assignment formula, the output shapes are right, and changing a token at position t does not change earlier logits. |

| C. Training pipeline | code generation, concepts | Claude provided train.py and bigram.py. I ran a smoke test, then run M, and the bigram baseline. I checked the logs and runs.csv, and confirmed M beats the bigram by 24.4%. |

| D. Inference | code generation, debugging | Claude provided the KV-cache change and generate.py. I ran the tests (cached and uncached greedy outputs are identical, top-k and top-p checks) and measured the speed-up (249.4 vs 424.6 tokens/s, 1.70x). I also fixed a mix-up where my generate.py and test\_generate.py contents were in the wrong files. |

| E. Experiments | code generation, debugging | Claude provided the ablation switches, configs and figure script. I edited model.py and train.py to add them, generated the configs, ran all 8 runs on a Colab T4, re-trained M to recover its checkpoint, verified that the checkpoint's validation loss (3.72178) matches runs.csv, and changed make\_figures.py to clean up the axis labels. |

| F. Report | code generation (text drafting), code review | Claude drafted the report text and the R1 to R5 answers from my own logs, runs.csv, samples.txt and commit history. I checked every number against runs.csv and the logs, chose which examples and bug to describe, and edited the wording myself. |



