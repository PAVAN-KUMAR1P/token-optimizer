# 01b · Persona classifier v2 report

## Data report

**Rows per role**

| role       |   train (hand-labelled) |   test (WildChat, held out) |   Dolly/BPO pool (v1 labels) |
|:-----------|------------------------:|----------------------------:|-----------------------------:|
| developer  |                      87 |                          27 |                         1509 |
| student    |                     149 |                          43 |                         2953 |
| writer     |                     208 |                          63 |                          617 |
| researcher |                      89 |                          14 |                         2915 |
| business   |                      51 |                          14 |                          249 |
| general    |                     320 |                          39 |                         2945 |

## Training report

**Best 15 settings (5-fold CV, WildChat rows)**

|   C |   pool_weight |   threshold |   cv_accuracy |   cv_macro_f1 |
|----:|--------------:|------------:|--------------:|--------------:|
| 8   |             0 |        0    |        0.6149 |        0.566  |
| 8   |             0 |        0.25 |        0.6132 |        0.5646 |
| 8   |             0 |        0.3  |        0.6117 |        0.5645 |
| 4   |             0 |        0.3  |        0.6145 |        0.5633 |
| 1   |             0 |        0    |        0.6113 |        0.5632 |
| 2   |             0 |        0.25 |        0.6099 |        0.5619 |
| 8   |             0 |        0.35 |        0.6083 |        0.5614 |
| 1   |             0 |        0.25 |        0.6125 |        0.5613 |
| 2   |             0 |        0    |        0.6083 |        0.5605 |
| 2   |             0 |        0.3  |        0.6093 |        0.5597 |
| 4   |             0 |        0.25 |        0.6096 |        0.5573 |
| 4   |             0 |        0    |        0.6096 |        0.5573 |
| 0.5 |             0 |        0    |        0.6112 |        0.5563 |
| 1   |             0 |        0.3  |        0.6006 |        0.5548 |
| 0.5 |             0 |        0.25 |        0.6089 |        0.553  |

![CV macro-F1 vs pool weight](figures/cv_pool_weight.png)

## Evaluation report

**Per-role scores · v1**

|              |   precision |   recall |   f1-score |   support |
|:-------------|------------:|---------:|-----------:|----------:|
| developer    |       0.302 |    0.481 |      0.371 |    27     |
| student      |       0.429 |    0.209 |      0.281 |    43     |
| writer       |       0.526 |    0.476 |      0.5   |    63     |
| researcher   |       0.065 |    0.143 |      0.089 |    14     |
| business     |       0.3   |    0.429 |      0.353 |    14     |
| general      |       0.393 |    0.282 |      0.328 |    39     |
| accuracy     |       0.355 |    0.355 |      0.355 |     0.355 |
| macro avg    |       0.336 |    0.337 |      0.32  |   200     |
| weighted avg |       0.401 |    0.355 |      0.363 |   200     |

**Per-role scores · v2**

|              |   precision |   recall |   f1-score |   support |
|:-------------|------------:|---------:|-----------:|----------:|
| developer    |       0.5   |    0.556 |      0.526 |     27    |
| student      |       0.491 |    0.605 |      0.542 |     43    |
| writer       |       0.724 |    0.667 |      0.694 |     63    |
| researcher   |       0.222 |    0.286 |      0.25  |     14    |
| business     |       0.467 |    0.5   |      0.483 |     14    |
| general      |       0.538 |    0.359 |      0.431 |     39    |
| accuracy     |       0.54  |    0.54  |      0.54  |      0.54 |
| macro avg    |       0.49  |    0.495 |      0.488 |    200    |
| weighted avg |       0.554 |    0.54  |      0.541 |    200    |

**Held-out real WildChat prompts (200 rows)**

| model              |   accuracy |   macro_f1 |
|:-------------------|-----------:|-----------:|
| v1 (mapped labels) |      0.355 |      0.32  |
| v2 (hand labels)   |      0.54  |      0.488 |

![Confusion matrices, v1 vs v2](figures/confusion_v1_v2.png)

**Most confident v2 mistakes**

| text                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | role       | v2         |   v2_conf |
|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------|:-----------|----------:|
| Write a set of three laws of moral panic, based on the Three Laws of Robotics                                                                                                                                                                                                                                                                                                                                                                                          | writer     | student    |     0.981 |
| disadvantages of hub motor in electrical vechicle                                                                                                                                                                                                                                                                                                                                                                                                                      | student    | developer  |     0.93  |
| I just talked to my PhD advisor on a paper rebuttal via zoom. Given that the day after tmr is thanksgiving, is it a good idea to to send him a slack msg "oh btw since we are not meeting tmr, happy thanksgiving!"                                                                                                                                                                                                                                                    | general    | writer     |     0.899 |
| Order the following according to their importance for living happy and fulfilled life, in your opinion: a good education, a good job, getting on with your family, good self-esteem. Do you think any of the four can exist without the other three?                                                                                                                                                                                                                   | general    | student    |     0.88  |
| Joke: Papyrus and Comic Sans walk into a bar. The bartender says, "Get out -- we don't serve your type."                                                                                                                                                                                                                                                                                                                                                               | general    | writer     |     0.856 |
|                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |            |            |           |
| Explain what makes the joke funny.                                                                                                                                                                                                                                                                                                                                                                                                                                     |            |            |           |
| explain c langague character set in minimum 2000 words                                                                                                                                                                                                                                                                                                                                                                                                                 | developer  | student    |     0.831 |
| Discuss the role of colonization in the trans mountain pipeline expansion                                                                                                                                                                                                                                                                                                                                                                                              | student    | researcher |     0.81  |
| please improve my sentences: Dear [Author’s Name],                                                                                                                                                                                                                                                                                                                                                                                                                     | writer     | student    |     0.805 |
|                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |            |            |           |
| I recently came across your article [Article Title] and found the methods section particularly interesting. I am writing to request more information on how The connectivity of the 6 regions of the entire brain was represented by 299 models in your study.                                                                                                                                                                                                         |            |            |           |
|                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |            |            |           |
| This information is important to me I am conducting similar research and would like to learn from your methodology .                                                                                                                                                                                                                                                                                                                                                   |            |            |           |
|                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |            |            |           |
| I am eager to learn more about this topic and would greatly appreciate any additional insights or resources you could provide.                                                                                                                                                                                                                                                                                                                                         |            |            |           |
| Thank you for your time and consideration                                                                                                                                                                                                                                                                                                                                                                                                                              |            |            |           |
|                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |            |            |           |
| Best regards, [Your Name]                                                                                                                                                                                                                                                                                                                                                                                                                                              |            |            |           |
| hypothetically "There are some that have argued that regular citizens do not possess the capacity to decide complex issues of fact and that only those with legal training could possibly be the most effective jurists and the only ones that should serve jury duty. Do you agree? Why? Explain."                                                                                                                                                                    | researcher | student    |     0.794 |
| 请总结成一句话：In conclusion, the data presented in Table 6 indicates that Chinese non-English major students possess a moderate level of reading comprehension monitoring ability. They perceive themselves as competent in monitoring their behavioral performance, maintaining reading focus, and utilizing their working memory. Although self-efficacy received a slightly lower mean score, it still indicates a positive belief in their monitoring abilities. | researcher | student    |     0.788 |
| What are the main problems encountered in designing a research study?                                                                                                                                                                                                                                                                                                                                                                                                  | researcher | student    |     0.784 |
| if your in a forest in europe, below you is grass and if you dig down then there is dirt but what is below the dirt?                                                                                                                                                                                                                                                                                                                                                   | general    | student    |     0.783 |
| Is gaming headset good choice for office use?                                                                                                                                                                                                                                                                                                                                                                                                                          | general    | developer  |     0.781 |
| Define the word nocturnal and use it in a sentence                                                                                                                                                                                                                                                                                                                                                                                                                     | student    | writer     |     0.774 |
| Hi all,                                                                                                                                                                                                                                                                                                                                                                                                                                                                | writer     | researcher |     0.749 |
|                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |            |            |           |
| Just looking at the quotes and noticed that they both seem to be expired. With the sinking fund in mind, would it be okay if Harry and I get a few more quotes to see if we are able to get a bit cheaper?                                                                                                                                                                                                                                                             |            |            |           |
| please reword this                                                                                                                                                                                                                                                                                                                                                                                                                                                     |            |            |           |
