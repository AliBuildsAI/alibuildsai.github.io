---
date: 2026-12-28
description: How to test whether a better reward model would help, before you build one. Shown on rejection sampling, with two small models and 30 training runs.
image: after_training.png
---
# Is the reward model the bottleneck? A cheap test for rejection sampling

*Notes from the RLHF Book, part 3: rejection sampling*

Let a language model answer a question eight times, let a reward model pick the best answer, and accuracy goes up. That's **best-of-N**. It works well, but you pay for eight answers every time someone asks.

**Rejection sampling** tries to pay only once. You collect the picked answers on a set of training questions and fine-tune the model on them. Then one answer should be enough.

I tried both with a small model on math questions. Picking the best of 8 answers raised accuracy from 81% to 92%. Fine-tuning on the picked answers raised it by only half a point, which is within the noise.

The obvious next step is a better reward model. But would it help? If you can check which answers are right, there's a cheap way to find out before you build one:

1. Fine-tune on the picks of a **perfect** reward model, which always takes a right answer if there is one.
2. Fine-tune again on the picks of your own reward model turned **upside down**, so that it takes the answer it likes *least*.
3. Compare the two. If the model scores the same after both, the reward model isn't what's holding you back.

In my setup, the scores were 81.9% and 81.8%. So for this training recipe, building a better reward model would have been wasted work. This post walks through that test, looks for what the real problem is, and asks what would change with a bigger model and harder questions.

I checked three possible reasons for the missing ten points:

- **Does the reward model pick too many wrong answers? No.** That's the test above. Training on *randomly* picked answers gave 81.7%, so even the perfect reward model added nothing I could measure.
- **Are the questions too easy, so that there's little left to fix? That's not enough to explain it.** I took a weaker model that makes many more mistakes, and fine-tuned it on two different sets of its own answers. In one set, 89% of the answers were right. In the other, only 39% were. Afterwards, the two test scores were just 1 point apart.
- **Does the model change too little during training? It does, but changing it more didn't help.** In the standard setup, rounding throws away most of each update, and only 4% of the weights change at all. When I stored the weights with more digits, 87% changed. But then the model scored *lower* than before training: 80.8% with the reward model's picks and 79.4% with random picks, down from 81.7%.

Two more things are useful beyond this experiment:

- **A small test set can tell you the opposite of a large one.** In one comparison, training on the reward model's picks looked 3.8 points *worse* than training on random picks when I tested on 200 questions. On all 1,319 questions, it was 1.4 points *better*. Repeating the training with other random seeds doesn't reveal this.
- **Rejection sampling needs questions that the model still gets wrong.** [Yuan et al. (2023)](https://arxiv.org/abs/2308.01825) fine-tuned five LLaMA models on their own right answers, on the same dataset. Four of them got 53 to 72% of their answers right, and training gained them about 5 to 6 points. The fifth already got 89% right, and it gained nothing. My model was at 85%.

This is part 3 of my notes on Nathan Lambert's [RLHF Book](https://rlhfbook.com), after [SFT](https://alibuildsai.github.io/posts/five-lessons-sft/) and [reward models](https://alibuildsai.github.io/posts/five-lessons-reward-models/). You don't need to have read those. I started from [Nathan's code](https://github.com/natolambert/rlhf-book/tree/main/code/rejection_sampling) and settings for [chapter 9](https://rlhfbook.com/c/09-rejection-sampling), and changed one thing at a time.

## The data: school math with one right number

[GSM8K](https://huggingface.co/datasets/openai/gsm8k) is a set of math word problems for school children, each with a single number as the answer. Here's one from the training set:

> James writes a 3-page letter to 2 different friends twice a week. How many pages does he write a year?

The right answer is 624. That's 3 pages, times 2 friends, times 2 letters a week, times 52 weeks.

I used 1,000 training questions and all 1,319 test questions. The dataset also comes with written solutions, but the model never sees them. It only learns from its own answers. The right number is used for testing, and later to build a perfect judge.

This makes GSM8K a good place to study reward models. In most RLHF data, "better" is an opinion. Here I can check every answer the reward model picks.

## The three steps

**1. Write.** [Qwen3 1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) writes 8 answers to each of the 1,000 training questions, with some randomness (temperature 0.8) and with its long "thinking" mode switched off. That gives 8,000 answers of about 270 tokens each.

**2. Judge.** [AceMath 7B RM](https://huggingface.co/nvidia/AceMath-7B-RM), a reward model trained to tell right math solutions from wrong ones, gives every answer a score. I'll call it the judge. These are the scores for James's question:

| Reward | Final number | |
|---|---|---|
| **9.1** | **624** | right |
| 8.3 | 624 | right |
| 7.4 | 624 | right |
| -0.8 | 312 | wrong |
| -1.3 | 312 | wrong |
| -1.4 | 312 | wrong |
| -2.4 | 312 | wrong |
| -2.7 | 312 | wrong |

Five of the eight answers forget "twice a week" and say 312. A majority vote would pick the wrong number. The judge puts all three right answers on top.

It isn't perfect. For another question, its favorite was a tidy solution that adds five prices and gets 133 instead of 143. That wrong answer went into the training set.

**3. Train.** Keep the answer with the highest score for each question, and fine-tune the 1.7B model on these 1,000 answers. This is plain supervised fine-tuning: two passes over the data, 250 steps, a learning rate of 5e-6.

## How I measured it

**The test.** The model answers all 1,319 test questions once, always taking its most likely token. The score is the percentage of right final numbers. The standard error of one score is about 1 point. When I compare two models, I compare them question by question, which gives a smaller error.

**Two controls.** Nathan's code already has the most important one: train on a *random* answer to each question instead of the judge's pick. Everything else stays the same, so the gap between the two is what the judge is worth. I added a second one, the score before any training.

**Seeds.** I trained every setting three times with different random seeds and averaged. In total, this post uses 30 training runs and about $13 of GPU time.

## At answer time, the judge is worth a lot

First, no training at all. The untrained model wrote 64 answers to each of the first 200 test questions. From those I computed the accuracy for any smaller number of answers. There's an exact formula for this, so no extra sampling is needed.

![Accuracy when the model writes n answers and one is kept, for four ways to pick](answer_time.png)

With 8 answers, the judge lifts accuracy from 81% to 92%. With 64, it reaches 95%. A perfect judge, which finds a right answer whenever there is one, would get 94% and 97.5%.

**The quality of the judge matters here.** A majority vote needs no reward model and gets 85% with 8 answers. My own 0.6B reward model from [part 2](https://alibuildsai.github.io/posts/five-lessons-reward-models/), which learned from general chat preferences, reaches only 83%.

So there's a good judge, and an 11-point gain to be had. Can training keep it?

## After training, the gain is gone

| The 1.7B model, trained on | Right answers in the training set | Test score |
|---|---|---|
| Nothing (before training) | | 81.7% |
| Random picks, average of 3 runs | 84.5% | 81.7% |
| The judge's picks, average of 3 runs | 92.4% | 82.2% |

The judge did its job: its training set has clearly more right answers. But the trained model is only 0.5 points better than with random picks, with a standard error of 0.5. In the three pairs of runs, the difference was -0.5, +0.6 and +1.3. I can't tell that from zero.

It isn't proof that the gain *is* zero. Compared with the untrained model, the 95% interval reaches up to about +1.9 points. Even then, more than four fifths of the best-of-8 gain didn't make it into the model.

Notice the random picks, too. Training on them changed nothing, and that's what theory says. If a model trains on random samples of its own text, the push from each sample cancels out on average. It already writes like that. **So the model can only learn something from *which* answer gets picked.** (Sampling at temperature 0.8 adds a small push toward what's already likely, but it carries no information about right and wrong.)

Where does the gain get lost? There are three suspects: the judge makes mistakes, the questions leave too little to fix, or the model changes too little during training. The next three sections test them one at a time.

## Suspect 1: the judge makes mistakes

If the judge's mistakes are the problem, the fix is a better reward model. That's expensive, so it's worth knowing first what the best possible one would bring. Because every question in GSM8K has a known right answer, I can fake two judges:

- **A perfect judge** always picks a right answer if there is one.
- **The judge upside down** picks the answer that the real judge likes *least*.

The perfect judge raises the share of right answers in the training set to 94%. The upside-down judge drops it to 70%. After training, the test scores are 81.9% and 81.8%. That's a gap of 0.1 points, with a standard error of 0.5. The whole test took six training runs and less than $2.

**If a perfect judge can't bring the ten points back, a better reward model won't either.** With that error, it could still be worth about a point, but nowhere near ten.

## Suspect 2: the questions leave too little to fix

The 1.7B model gets 85% of its training answers right. For 693 of the 1,000 questions, all eight answers were right, and for 56, all eight were wrong. The judge can only make a difference on the other 251, which have both right and wrong answers. In the end, its training set had only about 80 more right answers than a random one.

A weaker model leaves more to fix. So I ran the same experiment with [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), which writes the answers and is then trained on them. Only 66% of its answers are right, and 513 of the 1,000 questions have both right and wrong ones. If easy questions were the reason, picking right answers should help this model much more.

| Trained on (average of 3 runs) | 1.7B: right in training set | 1.7B: test score | 0.6B: right in training set | 0.6B: test score |
|---|---|---|---|---|
| Nothing (before training) | | 81.7% | | 62.2% |
| The judge upside down | 70.1% | 81.8% | 38.7% | 62.1% |
| Random picks | 84.5% | 81.7% | 66.2% | 62.8% |
| The judge's picks | 92.4% | 82.2% | 86.3% | 64.6% |
| A perfect judge's picks | 94.4% | 81.9% | 88.8% | 63.1% |

It doesn't. Compare the perfect judge with the upside-down one for the 0.6B model. **With 50 points more right answers in the training set, the test score is only 1 point higher** (standard error 0.7). Before running this, I had predicted at least 3 points. So having more to fix isn't enough. In this setup, something else keeps the model from learning it.

![Test score against the share of right answers in the training set, for both models](after_training.png)

One number stands out. The real judge's picks bring the 0.6B model to 64.6%, which is 1.9 points better than random picks (standard error 0.7). But right answers can't be the reason: the perfect judge has more of them, and it scores 1.5 points lower (standard error 0.7). The real judge may also prefer clearer solutions, and that could help. Or it's luck. The length of the answers doesn't explain it, and this experiment can't tell which it is.

## Suspect 3: the model changes too little

In [part 1](https://alibuildsai.github.io/posts/five-lessons-sft/) I showed how this kind of setup loses most of its updates to rounding. The weights are stored in bf16, a number format with few digits, and the learning rate is small, so most updates are too small to register. The same happens here: after 250 steps, only 4% of the weights had changed.

So I trained the 1.7B model again with the weights in fp32, a format with enough digits to keep those small updates. The data, the number of steps and the learning rate stayed the same. Now 87% of the weights changed, and the total change was five times larger.

| Test score of the 1.7B model (average of 3 runs) | bf16: 4% of the weights change | fp32: 87% of the weights change |
|---|---|---|
| Trained on random picks | 81.7% | 79.4% |
| Trained on the judge's picks | 82.2% | 80.8% |
| *Before training* | *81.7%* | *81.7%* |

Two things are different with fp32:

- **It now matters who picks the training answers.** The model trained on the judge's picks scores 1.4 points higher than the one trained on random picks (standard error 0.6). With bf16, that gap was 0.5, within the noise.
- **But training no longer helps at all.** The model trained on random picks lost 2.4 points compared with before training (standard error 0.8). The one trained on the judge's picks lost 0.9, which could still be noise (standard error 0.9). So the judge's picks didn't make the model better at math. At best, they made it lose less.

The training loss hints at the reason. It hardly moved while every answer was new. At step 126, when the model starts to see the same answers for the second time, it dropped from about 0.10 to 0.06. That looks like memorizing: the model gets better at repeating these 1,000 answers, not at solving new questions.

## So where do the ten points go?

Picking the best of 8 answers gives much better answers, but almost none of that improvement ends up in the model. Three things explain it, as far as I can tell.

**1. The improvement gets lost in training, not in judging.** With bf16 weights, the model hardly changes, and even 50 points more right answers moved the test score by only about 1 point. With fp32 weights, the model changes much more, but it ends up below where it started.

**2. The signal is small compared with the text it's hidden in.** [Beirami et al. (2025)](https://arxiv.org/abs/2401.01879) prove an upper bound on how far best-of-N can move away from the model it samples from: log(N) - (N - 1)/N, measured in KL divergence. For 8 answers that's 1.2 nats per answer. Spread over 270 tokens, it's 0.004 per token, while the training loss is about 0.07 per token. So even a model that learned the selection perfectly would lower its loss by about 6% at most. The rest is the normal variety of its own writing. This is a rough calculation, but it explains why the loss curve tells you so little here.

**3. A wrong answer is mostly right.** This one is a guess. A solution with a wrong final number usually has the right format, and most of its steps are fine. Token by token, a right and a wrong solution teach nearly the same thing.

Best-of-N has none of these problems. It doesn't have to change the model, and it gets to choose again for every new question.

## Would this hold with a serious model and dataset?

School math is easy for today's models, and a 1.7B model is tiny. Others have published close relatives of this experiment with larger models or harder questions. Here's what I think carries over and what doesn't.

**The half point doesn't carry over.** [Yuan et al. (2023)](https://arxiv.org/abs/2308.01825) trained LLaMA models on their own right answers, on this same dataset. They call it rejection sampling fine-tuning (RFT). The recipe is stronger than mine: 100 samples per question, every *different* right solution is kept, and the human solutions stay in the training set.

| Model | Right answers among its own samples | Points gained by training on them |
|---|---|---|
| LLaMA 7B | 53% | +5.8 |
| LLaMA 2 7B | 61% | +5.9 |
| LLaMA 13B | 63% | +6.1 |
| LLaMA 2 13B | 72% | +4.8 |
| LLaMA 33B | 89% | -0.1 |
| *My Qwen3 0.6B, judge's picks* | 66% | +2.4 |
| *My Qwen3 1.7B, judge's picks* | 85% | +0.5 |

Compare the pattern and not the exact numbers. Their gains are measured against the same model trained on human solutions only, and mine against the untrained model. But their last row and mine tell the same story: **a model that already gets 85 to 90% right has little to learn from its own answers.** The authors add a second reason. Their 33B model's right answers were too much alike, and they say that other sampling settings might have helped.

**"Most of the gain stays behind" does carry over, in a milder form.** The same paper also lets each model answer 100 times and takes a majority vote. That gains 12 to 14 points. From their table, I calculate that training kept 41 to 50% of it. That's far more than I got, and still at most half.

**What counts is the room to improve, not the size of the model.** In the table, the largest model gained the least, because it had the least left to learn. On harder questions, that changes. [Singh et al. (2024)](https://arxiv.org/abs/2312.06585) used the same idea, under the name ReST-EM, with PaLM 2 on competition math, which is much harder. There, the larger model gained slightly *more* than the smaller one (6.3 points against 5.9).

Room to improve isn't enough on its own, though. My 0.6B model got only 66% right, about as many as the LLaMA models that gained 5 to 6 points, and it gained 2.4. The difference is probably in the recipe: Yuan et al. kept every different right solution out of 100 samples per question, and I kept one answer out of eight.

**Right answers matter less than you'd think, at scale too.** This is the finding I trust most, because others saw it in much larger experiments:

- [Li et al. (2025)](https://arxiv.org/abs/2502.07374) fine-tuned a 32B model only on long solutions with a *wrong* final answer. It scored just 3.2 points lower than with right ones.
- In OpenMathInstruct-2 ([Toshniwal et al., 2024](https://arxiv.org/abs/2410.01560)), models trained on 256,000 solutions or more lost little or nothing when up to 20% of them were wrong.
- In OpenThoughts ([Guha et al., 2025](https://arxiv.org/abs/2506.04178)), no way of filtering the answers beat keeping all of them.

There's one big difference, though. In those projects a stronger model writes the answers, so even a wrong one teaches the student something new. My model only sees its own answers, so all it can learn from is which one was picked.

**More rounds probably matter more than a better judge.** On harder math, [Xiong et al. (2025)](https://arxiv.org/abs/2504.11343) trained a 7B base model with RAFT++, which learns only from right answers. It went from 23.6% to 56.1%, almost level with GRPO at 56.3%, though GRPO pulls ahead late in training. The basic idea is the same as mine. But RAFT++ draws fresh samples from the improved model again and again, and I sampled only once.

Here's my guess for the serious version, say a 7B model on competition math with several rounds. Training would gain several points, and best-of-N would still be ahead. What I'd keep exactly as it is are the checks: random picks, a perfect and an upside-down judge, and a large enough test set.

## The 200-question trap

By default, the book's code tests on 200 questions to keep it cheap, and its README warns that small gaps at that size are noise. Here's how large a "small gap" can be.

Take the fp32 runs from suspect 3, three trained on the judge's picks and three on random picks:

| Tested on | Judge's picks | Random picks | Gap | Standard error |
|---|---|---|---|---|
| The first 200 questions | 78.3% | 82.2% | **-3.8** | 1.8 |
| All 1,319 questions | 80.8% | 79.4% | **+1.4** | 0.6 |

Both gaps are more than two standard errors, enough to pass the usual test for significance. And they point in opposite directions. With the default setting, I could have written a confident post about how reward models *hurt* rejection sampling.

Training with more seeds doesn't protect you from this. On the first 200 questions, random picks won in all three pairs of runs, by 6.5, 3.0 and 2.0 points. **More seeds average out the luck of training. They can't average out the luck of which questions you ask,** because every seed gets the same 200.

The same caution applies to this post. It rests on more than twenty comparisons, and with that many, one or two will look significant by chance. So treat every gap here that's close to two standard errors as a hint, not a fact.

## What I'd do in a real project

- **Before improving the reward model, replace it with a perfect one, and then with an upside-down one.** If you have a way to check answers, this needs no new reward model. If the model scores the same after training on either one, the problem is in the training, and a better reward model won't fix it.
- **Always run two controls:** random picks, and no training at all. Without them, I'd have had a list of scores around 82% and no way to tell what the judge or the training had added.
- **Decide what would count as a real effect before you run the test.** Otherwise it's easy to read 1 point with a standard error of 0.7 as "a positive trend".
- **Choose the test size from the effect you want to see.** To see a gap of 1 point, 200 questions are far too few. Even with 1,319 questions and three runs of each kind, the standard error is about 0.5. And use more seeds *and* more questions, because they fix different problems.

What I'd try next is harder questions, a learning rate chosen for fp32 weights, and more rounds, with fresh samples from the improved model each time. Taken further, that leads to policy gradients, which is where this series goes next.

## What this doesn't show

This is one round of rejection sampling with one recipe, on one easy dataset, with two small models from the same family. The comparison with larger projects is my reading of their papers, not something I tested. I used one learning rate, and it was chosen for bf16 weights, so the fp32 result doesn't mean that fp32 is bad. I measured best-of-N on 200 test questions, and for the 1.7B model only, so my own warning about 200 questions applies to it. My standard errors cover the choice of test questions, but not all of the luck in training. And the judge may have seen GSM8K's training questions before, so I'd trust its results on the test questions more.

## Thank you, Nathan

All of this starts from Nathan's [book](https://rlhfbook.com) and code. The random control that this whole post depends on was already there. If rejection sampling is new to you, start with [the chapter](https://rlhfbook.com/c/09-rejection-sampling).

*Code, configs and results: [github.com/AliBuildsAI/rlhf-book-experiments](https://github.com/AliBuildsAI/rlhf-book-experiments/tree/main/03-rejection-sampling). I ran these experiments with help from Claude Code. This is a personal project, and the views are my own.*

## References

- Beirami et al. (2025). [Theoretical guarantees on the best-of-n alignment policy](https://arxiv.org/abs/2401.01879). ICML 2025.
- Guha et al. (2025). [OpenThoughts: Data Recipes for Reasoning Models](https://arxiv.org/abs/2506.04178). arXiv:2506.04178.
- Li et al. (2025). [LLMs Can Easily Learn to Reason from Demonstrations. Structure, not content, is what matters!](https://arxiv.org/abs/2502.07374) arXiv:2502.07374.
- Singh et al. (2024). [Beyond Human Data: Scaling Self-Training for Problem-Solving with Language Models](https://arxiv.org/abs/2312.06585). TMLR.
- Toshniwal et al. (2024). [OpenMathInstruct-2: Accelerating AI for Math with Massive Open-Source Instruction Data](https://arxiv.org/abs/2410.01560). arXiv:2410.01560.
- Xiong et al. (2025). [A Minimalist Approach to LLM Reasoning: from Rejection Sampling to Reinforce](https://arxiv.org/abs/2504.11343). arXiv:2504.11343.
- Yuan et al. (2023). [Scaling Relationship on Learning Mathematical Reasoning with Large Language Models](https://arxiv.org/abs/2308.01825). arXiv:2308.01825.
