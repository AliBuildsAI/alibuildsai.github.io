---
date: 2026-12-27
description: What 15 small reward model runs taught me about length, random seeds, noisy labels and overconfidence.
image: one_run.png
---
# Five lessons from 15 small reward model runs

*Notes from the RLHF Book, part 2: reward models*

A reward model scores an answer with one number. In RLHF, a language model is then trained to get a high score. So whatever the reward model wrongly likes, the language model learns to produce. That's called reward hacking.

This is part 2 of my notes on Nathan Lambert's [RLHF Book](https://rlhfbook.com). [Part 1](https://alibuildsai.github.io/posts/five-lessons-sft/) was about supervised fine-tuning. Here I use the preference reward model from [chapter 5](https://rlhfbook.com/c/05-reward-models), with [Nathan's code](https://github.com/natolambert/rlhf-book/tree/main/code/reward_models) and settings as the baseline.

## The setup in one minute

The training data is pairs of answers to the same question, where one was judged better. The model scores each answer on its own, and the Bradley-Terry loss pushes the better one's reward above the other's.

- **Model:** [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B-Base) with one extra linear layer that outputs the reward.
- **Data:** about 4,200 pairs from [UltraFeedback](https://huggingface.co/datasets/argilla/ultrafeedback-binarized-preferences-cleaned), where GPT-4 did the judging. Two epochs.
- **Tests:** 3,684 unseen pairs from the same dataset (**held-out**), and about 3,000 pairs from RewardBench ([Lambert et al., 2024](https://arxiv.org/abs/2403.13787)), which has other kinds of questions.

Accuracy means how often the better answer gets the higher reward. I trained five versions, three times each with different random seeds. That took under 8 GPU hours and about $9.

## 1. Compare accuracy with a rule that needs no model

The baseline picks the better answer in 77% of the held-out pairs. That sounds decent, until you try a rule without any model: **always pick the longer answer. It gets 66%.**

So I split the test pairs by length:

| Held-out pairs | Longer wins | Reward model |
|---|---|---|
| All | 66% | 77% |
| Better answer is longer | 100% | 84% |
| Better answer is shorter | 0% | 62% |

The model did learn more than length. But when the better answer is the shorter one, it's much weaker. On RewardBench, it drops to 43% there, which is worse than a coin flip.

This is a known problem. [Singhal et al. (2024)](https://arxiv.org/abs/2310.03716) used length alone as the reward in RLHF, and it brought most of the improvement that a real reward model did.

**The lesson:** put the score of the simplest rule next to every accuracy, and split the test set by the shortcut you're worried about.

## 2. One run per setting fooled me twice

At first, I ran each experiment once. Two results stood out on RewardBench. Balancing the training data by length seemed to ruin the model. And 10% wrong labels seemed to *improve* it. I even had an explanation ready for the first one.

Then I ran everything twice more, changing only the random seed.

![RewardBench accuracy of three runs for each of three settings](one_run.png)

Both surprises were gone. With 10% wrong labels, the same data and settings gave 48%, 62% and 70%.

The held-out pairs hide this. The three baseline runs were within one point of each other there. On the RewardBench pairs where the better answer is shorter, they were 10 points apart. My guess is that the training data says little about such cases, so the random start decides more. [Eisenstein et al. (2024)](https://arxiv.org/abs/2312.09244) describe the same pattern at a larger scale: reward models that agree on familiar data often disagree on new data.

**The lesson:** run a few seeds before you explain a result. For the rest of this post, I only call something a difference if all three runs land on the same side of all three baseline runs, and the gap is more than two standard errors.

## 3. Balancing the data removed most of the length habit

In this dataset, the better answer is the longer one about twice as often as the shorter one. I took more pairs, dropped some until both cases were equally common, and trained on the same number as before.

![Accuracy when the better answer is shorter or longer, before and after balancing](length_gap.png)

The gap shrank from 22 points to 8. Overall accuracy went from 77% to 74%, but the runs overlap, so I can't say if that drop is real. A small drop would make sense, because the held-out pairs have the same length habit as the original data.

**The lesson:** if you can measure a shortcut, you can often balance it away. Check the overall score too, because the shortcut was earning points.

## 4. Without clean labels, you can't tell how good the model is

I swapped the two answers in some of the training pairs, to imitate labeling mistakes:

| Labels swapped | Held-out pairs, clean labels | Validation pairs, same mistakes |
|---|---|---|
| None | 77% | 77% |
| 10% | 73% | 68% |
| 25% | 68% | 60% |

The right column is the training script's own validation set, 465 pairs with the same share of swapped labels.

With a quarter of the labels wrong, the model lost 8 points. If I had only looked at the validation set, I would have reported a loss of 17. About half of that comes from the test labels, not from the model.

**The lesson:** if you can only afford to check some labels carefully, check the test set first.

## 5. A second epoch bought confidence, not skill

I compared two epochs on 4,200 pairs with one epoch on twice as many. The number of training steps is almost the same.

| Held-out pairs | Two epochs | One epoch, twice the pairs |
|---|---|---|
| Accuracy | 76.7% | 78.4% |
| Loss (lower is better) | 0.56 | 0.44 |
| How often it's right when it's more than 90% sure | 88% | 96% |

Accuracy improved a little, and the loss improved a lot. After a second pass over the same pairs, the model puts larger gaps between the two rewards without being right more often. That matters in RLHF, because a confident mistake is exactly what the language model can exploit.

In all three baseline runs, the best validation loss came before the second epoch started. [Ouyang et al. (2022)](https://arxiv.org/abs/2203.02155) reported the same for InstructGPT's 6B reward model: several epochs quickly overfit it, so they trained for one. It was the same story [in part 1](https://alibuildsai.github.io/posts/five-lessons-sft/): new rows help more than repeated ones.

**The lesson:** for a reward model, watch the loss and not only the accuracy. Stop when the loss turns.

## What I'd do in a real project

- Report "longer wins" next to every accuracy, and the accuracy on pairs where the better answer is shorter.
- Run at least three seeds before believing a difference, above all on a benchmark that looks different from the training data.
- Keep a small test set with labels I trust.
- Start with one epoch, and spend the budget on more pairs.

I opened a [pull request](https://github.com/natolambert/rlhf-book/pull/559) that adds a RewardBench evaluation to the book's code, with "longer wins" printed next to every score.

## What this doesn't show

This is one small model and one dataset, with GPT-4's preferences instead of people's. Three seeds give a rough idea of the spread, not an exact one. My wrong labels are random, while real mistakes have patterns. And I never trained a language model with these rewards, which is the test that counts in the end.

## Thank you, Nathan

As in part 1, all of this starts from Nathan's [book](https://rlhfbook.com) and code. If reward models are new to you, read [his chapter](https://rlhfbook.com/c/05-reward-models) first. It also covers outcome and process reward models, which I left out here.

*Code, configs and results: [github.com/AliBuildsAI/rlhf-book-experiments](https://github.com/AliBuildsAI/rlhf-book-experiments/tree/main/02-reward-models). I ran these experiments with help from Claude Code. This is a personal project, and the views are my own.*

## References

- Eisenstein et al. (2024). [Helping or Herding? Reward Model Ensembles Mitigate but do not Eliminate Reward Hacking](https://arxiv.org/abs/2312.09244). COLM 2024.
- Lambert et al. (2024). [RewardBench: Evaluating Reward Models for Language Modeling](https://arxiv.org/abs/2403.13787). arXiv:2403.13787.
- Ouyang et al. (2022). [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155). NeurIPS 2022.
- Singhal et al. (2024). [A Long Way to Go: Investigating Length Correlations in RLHF](https://arxiv.org/abs/2310.03716). COLM 2024.
