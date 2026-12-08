# Hand-labelled role data

`real_prompts_labeled.csv` has 1,104 real user prompts, each labelled with one of the six TEPO roles.
The labels were written by Claude (Opus 5.5) in December 2026, one prompt at a time.

| Column | Meaning |
|---|---|
| `id` | `p0000` … `p1103` |
| `source` | `wildchat` (800 English prompts from WildChat-2k-TypeTopic, CC BY 4.0) or `dolly` (304 from Dolly-15k, CC BY-SA 3.0) |
| `text` | the prompt, as in the source dataset |
| `role` | `developer`, `business`, `writer`, `researcher`, `student` or `general` |

The sample was drawn at random with `random_state=7`.

## Label rules

Apply the rules in this order; the first rule that matches decides the role.

1. **developer**: code, software, IT and networking, tech troubleshooting, and AI/ML concepts.
2. **business**: marketing, sales, SEO and product copy, company strategy or plans, and business finance questions.
3. **writer**: stories, poems, role-play, scripts, rewriting, grammar fixes, translation, and any email or message the user is composing (work emails included).
4. **researcher**: summarising or extracting from a text the user gives, analysis, comparisons, literature reviews, and evaluating claims.
5. **student**: homework, maths and science problems, concept explanations, academic essays, and language learning.
6. **general**: trivia, advice, everyday questions, opinions, and anything else.

## Counts

| Role | WildChat | Dolly | Total |
|---|---|---|---|
| general | 156 | 203 | 359 |
| writer | 251 | 20 | 271 |
| student | 174 | 18 | 192 |
| developer | 107 | 7 | 114 |
| researcher | 56 | 47 | 103 |
| business | 56 | 9 | 65 |

## Caveats

- There is a single labeller and no second pass, so some borderline prompts could reasonably take another role.
- The prompts are English only.
- Before evaluating on these rows, remove any Dolly prompt that also appears in a classifier's training data.
