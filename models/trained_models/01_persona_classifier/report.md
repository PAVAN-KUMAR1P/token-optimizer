# 01 · Persona classifier report

**Dolly category → role (rows)**

| category               |   business |   developer |   general |   researcher |   student |   writer |
|:-----------------------|-----------:|------------:|----------:|-------------:|----------:|---------:|
| brainstorming          |         37 |          13 |      1707 |            0 |         0 |        0 |
| classification         |         28 |          33 |      2071 |            0 |         0 |        0 |
| closed_qa              |         33 |          25 |         0 |         1698 |         0 |        0 |
| creative_writing       |         39 |           8 |         0 |            0 |         0 |      650 |
| general_qa             |         36 |          43 |         0 |            0 |      2017 |        0 |
| information_extraction |         11 |          23 |         0 |         1438 |         0 |        0 |
| open_qa                |         52 |          62 |         0 |            0 |      3575 |        0 |
| summarization          |         22 |          10 |         0 |         1148 |         0 |        0 |

**WildChat-2k task type → role (rows)**

| type             |   business |   developer |   general |   researcher |   student |   writer |
|:-----------------|-----------:|------------:|----------:|-------------:|----------:|---------:|
| analysis         |          0 |           6 |         0 |           79 |         0 |        1 |
| coding           |          0 |          93 |         0 |            0 |         0 |        0 |
| creative         |          0 |           2 |         0 |            0 |         0 |      318 |
| decision_making  |         35 |           2 |         0 |            0 |         0 |        0 |
| evaluation       |          0 |           1 |         0 |           26 |         0 |        1 |
| explanation      |          0 |          28 |         0 |            0 |       277 |        0 |
| knowledge_recall |          0 |          38 |         0 |            0 |       313 |        0 |
| lists            |          0 |           3 |       114 |            0 |         0 |        6 |
| messaging        |          0 |           1 |         0 |            0 |         0 |       83 |
| planning_design  |         66 |           2 |         0 |            0 |         0 |        0 |
| problem_solving  |          0 |          14 |        32 |            0 |        77 |        0 |
| rewriting        |          0 |           0 |         0 |            0 |         0 |      115 |
| roleplay         |          0 |           4 |         0 |            0 |         0 |       40 |
| summarization    |          0 |           0 |         0 |           46 |         0 |        5 |
| translation      |          0 |           0 |        52 |            0 |         0 |        0 |

## Data report

**Cleaning funnel**

| step                        |   rows |   change | note                   |
|:----------------------------|-------:|---------:|:-----------------------|
| Dolly-15k loaded            |  15011 |        0 |                        |
| drop empty instructions     |  15011 |        0 |                        |
| drop duplicate instructions |  14779 |     -232 |                        |
| + BPO code prompts          |  16074 |     1295 | 1295 developer prompts |
| cap 3000 per role           |  11420 |    -4654 |                        |

**Rows per role and split**

| label      |   test_in_domain |   test_wildchat |   train |   validation |
|:-----------|-----------------:|----------------:|--------:|-------------:|
| developer  |              151 |             194 |    1210 |          151 |
| student    |              300 |             667 |    2400 |          300 |
| writer     |               65 |             569 |     520 |           65 |
| researcher |              300 |             151 |    2400 |          300 |
| business   |               26 |             101 |     206 |           26 |
| general    |              300 |             198 |    2400 |          300 |

![Role distribution and prompt lengths](figures/data_roles_and_lengths.png)

**10 random training examples**

| label      | source   | text                                                                                                                                                                  |
|:-----------|:---------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| researcher | dolly    | Give me a bulleted list of all artists that performers on the Trolls World Tour Soundtrack.                                                                           |
| developer  | bpo_code | Rewrite this channeling from the perspective of an over-the-top stereotypical New York mobster: "What is it? Because I'm busy debugging something I'm trying to add." |
| student    | dolly    | Write a review of Roger Zalazny's Lord of Light                                                                                                                       |
| general    | dolly    | Identify which instrument is string or percussion: Ghatam, Monochord                                                                                                  |
| general    | dolly    | Which characters belong to DC or Marvel Universe? Reptil, Beast Boy                                                                                                   |
| researcher | dolly    | Extract the types of communication methods that domestic cats use.                                                                                                    |
| researcher | dolly    | What is the meaning of "Nnedi" in Nnedi Okarafor's name?                                                                                                              |
| developer  | bpo_code | How can I extract a python dict from an escaped text stringß                                                                                                          |
| general    | dolly    | Give me six story ideas for writing a children's book.                                                                                                                |
| researcher | dolly    | When did Virgin Australia start operating?                                                                                                                            |

## Training report

**Validation score for each C**

|    C |   val_accuracy |   val_macro_f1 |
|-----:|---------------:|---------------:|
| 0.25 |         0.6944 |         0.6562 |
| 0.5  |         0.6979 |         0.6589 |
| 1    |         0.7014 |         0.6644 |
| 2    |         0.704  |         0.6654 |
| 4    |         0.697  |         0.6615 |
| 8    |         0.7067 |         0.6711 |

![Validation score vs C](figures/training_c_grid.png)

**Validation score for each confidence threshold**

|   threshold |   macro_f1 |   accuracy |   share_kept |
|------------:|-----------:|-----------:|-------------:|
|        0.2  |     0.6711 |     0.7067 |       1      |
|        0.25 |     0.6711 |     0.7067 |       1      |
|        0.3  |     0.671  |     0.7067 |       0.9965 |
|        0.35 |     0.6731 |     0.7067 |       0.9886 |
|        0.4  |     0.6721 |     0.6996 |       0.9527 |
|        0.45 |     0.673  |     0.6935 |       0.9098 |
|        0.5  |     0.66   |     0.6681 |       0.8415 |
|        0.55 |     0.6392 |     0.6384 |       0.7601 |
|        0.6  |     0.6277 |     0.6191 |       0.6883 |
|        0.65 |     0.6114 |     0.5928 |       0.6182 |
|        0.7  |     0.5817 |     0.5622 |       0.5543 |
|        0.75 |     0.5515 |     0.5333 |       0.4869 |
|        0.8  |     0.5349 |     0.5123 |       0.4229 |

![Confidence threshold](figures/training_threshold.png)

## Evaluation report

**test_in_domain:** accuracy **0.703**, macro-F1 **0.673** on 1,142 prompts

**Per-role precision / recall / F1 · test_in_domain**

|              |   precision |   recall |   f1-score |   support |
|:-------------|------------:|---------:|-----------:|----------:|
| developer    |       0.853 |    0.848 |      0.85  |   151     |
| student      |       0.632 |    0.613 |      0.623 |   300     |
| writer       |       0.411 |    0.6   |      0.488 |    65     |
| researcher   |       0.755 |    0.667 |      0.708 |   300     |
| business     |       0.467 |    0.808 |      0.592 |    26     |
| general      |       0.78  |    0.77  |      0.775 |   300     |
| accuracy     |       0.703 |    0.703 |      0.703 |     0.703 |
| macro avg    |       0.65  |    0.718 |      0.673 |  1142     |
| weighted avg |       0.716 |    0.703 |      0.707 |  1142     |

![Confusion matrix (test_in_domain)](figures/confusion_test_in_domain.png)

**test_wildchat:** accuracy **0.378**, macro-F1 **0.332** on 1,880 prompts

**Per-role precision / recall / F1 · test_wildchat**

|              |   precision |   recall |   f1-score |   support |
|:-------------|------------:|---------:|-----------:|----------:|
| developer    |       0.313 |    0.639 |      0.42  |   194     |
| student      |       0.694 |    0.231 |      0.346 |   667     |
| writer       |       0.576 |    0.501 |      0.536 |   569     |
| researcher   |       0.15  |    0.291 |      0.198 |   151     |
| business     |       0.14  |    0.238 |      0.176 |   101     |
| general      |       0.262 |    0.399 |      0.317 |   198     |
| accuracy     |       0.378 |    0.378 |      0.378 |     0.378 |
| macro avg    |       0.356 |    0.383 |      0.332 |  1880     |
| weighted avg |       0.5   |    0.378 |      0.387 |  1880     |

![Confusion matrix (test_wildchat)](figures/confusion_test_wildchat.png)

![Confidence histogram (WildChat-2k)](figures/confidence_histogram.png)

**WildChat-2k accuracy by task type**

| type             |   rows |   accuracy |
|:-----------------|-------:|-----------:|
| knowledge_recall |    351 |      0.348 |
| creative         |    320 |      0.55  |
| explanation      |    305 |      0.184 |
| problem_solving  |    123 |      0.179 |
| lists            |    123 |      0.537 |
| rewriting        |    115 |      0.374 |
| coding           |     93 |      0.817 |
| analysis         |     86 |      0.279 |
| messaging        |     84 |      0.524 |
| planning_design  |     68 |      0.221 |
| translation      |     52 |      0.115 |
| summarization    |     51 |      0.471 |
| roleplay         |     44 |      0.432 |
| decision_making  |     37 |      0.297 |
| evaluation       |     28 |      0.214 |

**Most confident mistakes (WildChat-2k)**

| text                                                                                                                                                                                                                                                                                                                                                                                                                                                         | label      | pred      |   confidence |
|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------|:----------|-------------:|
| write a summary putting this tpgether and make sound good:2 trades out both supposed to be a 1.5bn. Nomura was out overnight. Tomorrow we may have a trade or two. We have employment number Friday. It will be a quieter week.                                                                                                                                                                                                                              | researcher | business  |        1     |
|                                                                                                                                                                                                                                                                                                                                                                                                                                                              |            |           |              |
| This morning we are seeing better selling.                                                                                                                                                                                                                                                                                                                                                                                                                   |            |           |              |
|                                                                                                                                                                                                                                                                                                                                                                                                                                                              |            |           |              |
|                                                                                                                                                                                                                                                                                                                                                                                                                                                              |            |           |              |
| 1-3 wider from Monday levels. See hf selling they taking advantage of being opportunistic  ex. CVS 53s now its 3 wider on the day. More selling on the long end of the curve. In general, hf selling asset manager are net buyers.                                                                                                                                                                                                                           |            |           |              |
|                                                                                                                                                                                                                                                                                                                                                                                                                                                              |            |           |              |
| Estimates are 5-10bn this week from MS and skewed towards fins.                                                                                                                                                                                                                                                                                                                                                                                              |            |           |              |
| please rewrite. Except project, I am involved "healthcare Business operator regulatory council" hosted by Korea consumer agency and Korea medical devices industry association. In the council, it improve safety factors for consumers and to continuously collaborate with the private sector to jointly respond to consumer safety issues, such as Improvement of home healthcare product labeling for the prevention of low-temperature burn accidents.  | writer     | business  |        0.999 |
| And I am checking the Medical device assessment with all market Ras.                                                                                                                                                                                                                                                                                                                                                                                         |            |           |              |
| For starting project, I set up the product introduction session gathering alignment with PD team and affiliate market Ras.                                                                                                                                                                                                                                                                                                                                   |            |           |              |
| As Device Ras, I am involved at the beginning stage for ITM project.                                                                                                                                                                                                                                                                                                                                                                                         |            |           |              |
| Write a prompt to be used in AI text to image website using stable diffusion website, to describe the picture of Colorful blue curlew standing on a wooden shelf                                                                                                                                                                                                                                                                                             | writer     | developer |        0.999 |
| the image should be creative and in portrait mode                                                                                                                                                                                                                                                                                                                                                                                                            |            |           |              |
| write an email in turkish to Ankara Üniversitesi AB Eğitim Programları Koordinatörlüğü that am applying now to the eresmus and I reach to the page I should add the english langusge score but an error showing I will put an screan shot of the error and say in the email that I need thir help                                                                                                                                                            | writer     | developer |        0.999 |
| What are the strategic, financial and management issues that have affected Lego since 2012?                                                                                                                                                                                                                                                                                                                                                                  | researcher | business  |        0.998 |
| whats a good simple database thats scalabale, can search for info fast and that is decently future proofed?                                                                                                                                                                                                                                                                                                                                                  | business   | developer |        0.998 |
| I might just use plain sql but what do you think?                                                                                                                                                                                                                                                                                                                                                                                                            |            |           |              |
| please write a literature review about sports marketing include the following: Introduction:                                                                                                                                                                                                                                                                                                                                                                 | student    | business  |        0.998 |
|                                                                                                                                                                                                                                                                                                                                                                                                                                                              |            |           |              |
| What is Sports Marketing:                                                                                                                                                                                                                                                                                                                                                                                                                                    |            |           |              |
|                                                                                                                                                                                                                                                                                                                                                                                                                                                              |            |           |              |
| Distinguishing characteristics of Sports Marketing:                                                                                                                                                                                                                                                                                                                                                                                                          |            |           |              |
|                                                                                                                                                                                                                                                                                                                                                                                                                                                              |            |           |              |
| Evolution of Sports Marketing:                                                                                                                                                                                                                                                                                                                                                                                                                               |            |           |              |
|                                                                                                                                                                                                                                                                                                                                                                                                                                                              |            |           |              |
| Significance and Growth of Sports Marketing:                                                                                                                                                                                                                                                                                                                                                                                                                 |            |           |              |
|                                                                                                                                                                                                                                                                                                                                                                                                                                                              |            |           |              |
| The 5Ps Framework of Sports Marketing:                                                                                                                                                                                                                                                                                                                                                                                                                       |            |           |              |
|                                                                                                                                                                                                                                                                                                                                                                                                                                                              |            |           |              |
| Strategies for Marketing through Sports:                                                                                                                                                                                                                                                                                                                                                                                                                     |            |           |              |
| please  include credible in text citations and reference list                                                                                                                                                                                                                                                                                                                                                                                                |            |           |              |
| What is the difference between Product Managers and Consultants?                                                                                                                                                                                                                                                                                                                                                                                             | student    | business  |        0.998 |
| He told me that their inks are not authentic ink or brand but they have offer quality and good prices.                                                                                                                                                                                                                                                                                                                                                       | writer     | business  |        0.997 |
| They should use better quality images for the ad and update their website as it looks old. Despite, his use of interests in the campaigns CTR remains really low. As that is a new account I advised to focus on campaigns for traffic or sales with vc/atc in order to have more data.                                                                                                                                                                      |            |           |              |
|                                                                                                                                                                                                                                                                                                                                                                                                                                                              |            |           |              |
| Next time speak about black friday.                                                                                                                                                                                                                                                                                                                                                                                                                          |            |           |              |
| can you write this in formal english?                                                                                                                                                                                                                                                                                                                                                                                                                        |            |           |              |
| what is important for a designer and sports brand collaboration to succees                                                                                                                                                                                                                                                                                                                                                                                   | researcher | business  |        0.997 |
| Write me an essay about "Developing an Observation Scheme in a Social Psychological Experiment"                                                                                                                                                                                                                                                                                                                                                              | student    | writer    |        0.997 |
| How does an E-Sports company build brand awareness?                                                                                                                                                                                                                                                                                                                                                                                                          | student    | business  |        0.997 |
| Now you are expert in the field and you are mentoring me, I need free resources for Isode x.400 client api for research and development, please guide me                                                                                                                                                                                                                                                                                                     | student    | developer |        0.997 |
| Write me a 1000-word blog post on lasooni palak paneer                                                                                                                                                                                                                                                                                                                                                                                                       | student    | writer    |        0.997 |
| rewrite "My taste in setting TS is to write a minimum number of items just to cover the main items requested by the national partner. By doing this, the probability of having at least three acceptable offers for the tender will increase. However, it is better to have these files reviewed by an upstream FAO expert before release"                                                                                                                   | writer     | business  |        0.995 |
| Write a tutorial on how to make a wheel rorate in sync with a phys_pulleyconstraintsystem in the Valve Hammer Editor for the Source Engine.                                                                                                                                                                                                                                                                                                                  | student    | developer |        0.994 |
| You are an expert book writer. Write me a 1000 characters book summary on Parenting: Nurturing Strong Bonds and Meaningful Communications. This is not a novel. Summary should be unique and original. Do not copy paste similar content in the internet. Rephrase and paraphrase to make it original.                                                                                                                                                       | researcher | writer    |        0.993 |
| Prove the following using the original definitions of O, Ω, 𝜃, o, 𝑎𝑛𝑑 𝜔.                                                                                                                                                                                                                                                                                                                                                                                     | student    | developer |        0.993 |
| 20n^3 + 3n^2 ∈ ω(n^2). ω(f(n)) is the set of functions g(n) which satisfy the following condition:                                                                                                                                                                                                                                                                                                                                                           |            |           |              |
| • g(n) is ω(f(n)): For every positive real constant c, there exists a positive integer N, for which                                                                                                                                                                                                                                                                                                                                                          |            |           |              |
| g(n)>=cf(n) for all n>=N                                                                                                                                                                                                                                                                                                                                                                                                                                     |            |           |              |
| There is this girl at the gym that I really like. We haven't met yet, and I want to start a conversation with her in a way that is natural.                                                                                                                                                                                                                                                                                                                  | general    | business  |        0.991 |
|                                                                                                                                                                                                                                                                                                                                                                                                                                                              |            |           |              |
| I think approaching her given a certain situation might seem more natural. Maybe she is nodding her head to the music, so I say "Hey, looks like you like this song too!" Maybe I see her just talk to a trainer, so I ask "Hi, do they have personal trainers here at this gym?"                                                                                                                                                                            |            |           |              |
|                                                                                                                                                                                                                                                                                                                                                                                                                                                              |            |           |              |
| Can you provide at least 10 approaches that in a similar manner as the above examples, are only appropriate in certain situations? Make sure they are approaches that would be attractive to this girl and would engage her in the conversation.                                                                                                                                                                                                             |            |           |              |
| I wake up unwantedly during the night 2-3 times. I get thoughts about coding and bug fixes in dreams as I am a software developer. This is unusual, shows bad quality sleep and makes me worry. Why this happens and how to avoid this?                                                                                                                                                                                                                      | student    | developer |        0.991 |

**Plan target (≥ 0.85 accuracy on WildChat-2k):** ❌ not met
