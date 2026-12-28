---
date: 2026-12-26
description: What 15 small SFT runs on a 1B model taught me about weight precision, epochs, data, LoRA and prompt masking.
image: bf16_vs_fp32.png
---
# Five lessons from 15 small SFT runs

*Notes from the RLHF Book, part 1: supervised fine-tuning*

I'm working through Nathan Lambert's [RLHF Book](https://rlhfbook.com) and running my own experiments on every chapter that comes with code. This series is what I learn along the way. Part 1 is about [chapter 4, instruction fine-tuning](https://rlhfbook.com/c/04-instruction-tuning).

Everything here builds on Nathan's work. He made the book free to read online, recorded lectures for it, and published [small training scripts](https://github.com/natolambert/rlhf-book/tree/main/code/instruction_tuning) that run on one GPU, with public logs to compare against. That's a rare gift to people learning this field. If SFT is new to you, read his chapter first. If you know SFT, skip to lesson 1.

## The setup in one minute

SFT uses the same loss as pretraining, on text formatted as a chat, and counts only the tokens of the assistant's answer.

The book's example trains [OLMo-2 1B](https://huggingface.co/allenai/OLMo-2-0425-1B) on [No Robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots), 9,500 conversations written by people. It runs for 3 epochs with a batch size of 32 and a learning rate of 5e-6.

It works nicely. Ask the base model "What is the capital of France?" and it replies with more questions. By step 300 it says "The capital of France is Paris." and stops.

I added one measurement, the loss on 500 test rows the model never trains on, and then changed one thing at a time. That took 15 runs, about 11 hours of training and roughly $17. **The untrained model has a test loss of 2.135**, so that's the number to beat.

## 1. With a small learning rate, bf16 weights lose most of their updates

The example stores the weights in bf16, which helps it fit on a 24 GB GPU. I ran it again with fp32 weights, keeping the data, the order and the learning rate the same.

![Test loss with bf16 and fp32 weights over three epochs](bf16_vs_fp32.png)

After one epoch, test loss was 2.078 with bf16 weights and 2.036 with fp32. The bf16 run looked converged. In fact, most of its updates were being rounded away.

bf16 keeps only two to three significant digits. Near a weight of 0.02, the next bf16 number is 0.00012 away, but an Adam step at this learning rate is about 0.000005. So the result rounds back to where it started, every time:

```text
0.02 plus 0.000005, 1,000 times
  fp32   0.025
  bf16   0.0200195  (never moved)
```

I took one real optimizer step at this learning rate and counted: only 3.4% of the weights changed.

The standard fix is mixed precision, which stores the weights in fp32 and does the matrix math in bf16. None of this is new: [Micikevicius et al. (2018)](https://arxiv.org/abs/1710.03740) explained why small updates vanish when the weights have too few digits. In my run, it gave the same loss as full fp32 and was three times faster per step. The price is memory: a peak of 33 GiB instead of 16. (The book's reward model code already works this way.) Keeping bf16 and raising the learning rate 10 times also recovered most of the gap, reaching 2.041.

**The lesson:** a learning rate only means something together with the precision of your weights. If you copy one from a config, check the other.

## 2. One epoch beat three on test loss

Look at the fp32 line again. Its best point is the end of epoch 1, the last moment when every row is still new.

Over the next two epochs, the average training loss improved by 0.22. The test loss got worse by 0.011. That's a small cost, but the direction matters: training loss said "keep going" and test loss said "stop".

But a worse test loss doesn't have to mean worse answers. When [Ouyang et al. (2022)](https://arxiv.org/abs/2203.02155) trained InstructGPT, their SFT models also overfit after one epoch, and people still preferred the answers of models that had trained for longer. I only measured the loss.

**The lesson:** once rows start repeating, training loss partly measures memorizing. Held-out loss shows you where that begins. To decide when to stop, look at real answers too.

## 3. Extra steps helped only when the rows were new

If a run on less data does worse, is that because of the data, or because it took fewer steps? To separate them, I ran a 2 x 2:

| Test loss | 111 steps | 296 steps |
|---|---|---|
| **1,184 rows, repeated** | 2.071 | **2.332** |
| **Every row new** | 2.050 | 2.041 |

With new rows, more steps helped a little. But eight passes over the same 1,184 rows ended **worse than the untrained model**.

![Training loss falls while test loss rises when rows repeat](repeated_rows.png)

The training loss looked great the whole time, falling to 1.18. The sample answers looked normal too. Only the test loss showed the problem.

One more surprise: a single pass over 1,184 rows already gave about 80% of the improvement I got from all 9,500.

**The lesson:** for a small job like this, spend your effort on more good rows, not on more passes.

## 4. LoRA matched full fine-tuning with far less memory

LoRA ([Hu et al., 2022](https://arxiv.org/abs/2106.09685)) freezes the model and trains a small add-on next to each weight matrix. I used rank 16 on every linear layer inside the transformer blocks, for one epoch:

| | Trained weights | Test loss | Peak memory |
|---|---|---|---|
| Full fine-tuning | 1,485 million | 2.041 | 16.4 GiB |
| LoRA | 12 million (0.8%) | 2.042 | 8.2 GiB |

The full run in this table keeps its weights in bf16. Against the fp32 setup from lesson 1, LoRA needs only a quarter of the memory (8.2 GiB instead of 33), but its loss is slightly behind (2.042 against 2.036).

I tried three LoRA learning rates from 1e-4 to 1e-3, and all of them landed within 0.004 of each other. [Schulman and Thinking Machines Lab (2025)](https://thinkingmachines.ai/blog/lora/) tested this at a much larger scale. They also found that LoRA matches full fine-tuning on small and medium datasets, and that it falls behind when there's more data than it can hold. LoRA wasn't faster, though. Each step took about 12% longer, because the full model still runs, plus the add-ons.

**The lesson:** when the job is mostly learning a format from a small dataset, LoRA is a strong first choice. I wouldn't assume the same when there's much more to learn.

## 5. Masking the prompt made no measurable difference here

Hiding the user's prompt from the loss is standard practice. I turned it off, and test loss on the answers went from 2.041 to 2.043. Compared row by row, that difference is about the size of the noise.

The likely reason is that answers already make up 63% of the tokens in this dataset. I'd still mask, because it's free. It can matter more when the answers are short. [Huerta-Enochian and Ko (2024)](https://arxiv.org/abs/2401.13586) found that for such data, giving the prompt a small weight in the loss worked better on some benchmarks than hiding it completely.

**The lesson:** some standard choices matter a lot, and some barely matter for your data. It's cheap to find out which.

## What I'd do in a real project

- Store the weights in fp32 and do the math in bf16. If memory doesn't allow it, choose the learning rate with rounding in mind.
- Measure held-out loss every few dozen steps, and keep the best checkpoint.
- Start with one epoch, and compare real answers before training for longer.
- For a small job, try LoRA first.
- **Before comparing with someone else's run, compare the loss before any training.** Mine didn't match the public log at first. Nothing had been learned yet, so the optimizer couldn't be the cause. It turned out that a library version was splitting the text differently, and a [small fix](https://github.com/natolambert/rlhf-book/pull/556) is now in the repo.

## What this doesn't show

This is one model, one dataset and one seed per run. The big gaps, like the one in lesson 3, are safe. Small ones, like the 0.011 in lesson 2, could change with another seed. The baseline in lessons 3 to 5 is bf16 weights with a learning rate of 5e-5, not the best setup from lesson 1, and the LoRA add-ons are in fp32. And test loss tells you how well a model predicts human answers, not how good its own answers are. For that, you'd need to judge real generations.

## Thank you, Nathan

I learned this much because someone took the time to write the book, share working code and publish the logs. If you want to understand post-training, start with the [RLHF Book](https://rlhfbook.com), then run its code and break something. It's also available [in print](https://www.manning.com/books/reinforcement-learning-from-human-feedback).

Next in the series: chapter 5, reward models.

*Code, configs and logs: [github.com/AliBuildsAI/rlhf-book-experiments](https://github.com/AliBuildsAI/rlhf-book-experiments/tree/main/01-sft). I ran these experiments with help from Claude Code. This is a personal project, and the views are my own.*

## References

- Hu et al. (2022). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). ICLR 2022.
- Huerta-Enochian and Ko (2024). [Instruction Fine-Tuning: Does Prompt Loss Matter?](https://arxiv.org/abs/2401.13586) EMNLP 2024.
- Micikevicius et al. (2018). [Mixed Precision Training](https://arxiv.org/abs/1710.03740). ICLR 2018.
- Ouyang et al. (2022). [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155). NeurIPS 2022.
- Schulman and Thinking Machines Lab (2025). [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/). Thinking Machines Lab blog.
