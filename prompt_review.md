# Prompt compression review

Reviewer: AI assistant, in the same session that trained the model, so this is not an independent review.

## A. Per-pair report

### Pair 1 (programming)
- ORIGINAL: Explain binary search in Python. Give me a detailed step-by-step explanation with an example. Do not use recursion. Keep the explanation beginner-friendly.
- COMPRESSED: Explain binary search in Python. Explain step-by-step explanation with an example. Do not use recursion. Keep the beginner-friendly explanation.
- Verdict: **FAIL-MINOR**
- Kept: binary search, Python, step-by-step, example, no recursion, beginner-friendly
- Missing or changed: MISSING: "detailed"
- Added: Nothing
- Words: 22 -> 19 (shorter? yes)
- Readable: Yes (repeats "Explain")
- Reason: Only the level-of-detail nuance is lost.

### Pair 2 (programming)
- ORIGINAL: Write a Python function that checks whether a number is prime. Please make sure the code is efficient. Add comments to every line. Do not use any external libraries. Also include two test cases at the end.
- COMPRESSED: Write a Python function that checks if a number is prime. Make sure the code is efficient. Add comments to every line, not using external libraries. Include two test cases at the end.
- Verdict: **FAIL-MAJOR**
- Kept: prime check, Python, efficient, comment every line, two test cases at the end
- Missing or changed: CHANGED: "Do not use any external libraries" became ", not using external libraries", attached to the comments instruction
- Added: Nothing
- Words: 37 -> 33 (shorter? yes)
- Readable: Yes, awkward
- Reason: The prohibition is weakened and could be read as being about the comments.

### Pair 3 (technical)
- ORIGINAL: Explain how DNS works. I want you to describe each step from typing a URL to getting the IP address. Keep it simple and use no more than 5 bullet points. Also mention caching.
- COMPRESSED: Explain DNS works. Write each step from typing a URL to getting the IP address. Use no more than 5 bullet points. Include caching.
- Verdict: **FAIL-MINOR**
- Kept: DNS, each step from URL to IP address, at most 5 bullets, caching
- Missing or changed: MISSING: "Keep it simple"
- Added: Nothing
- Words: 34 -> 24 (shorter? yes)
- Readable: Yes, ungrammatical ("Explain DNS works")
- Reason: The simplicity instruction is gone.

### Pair 4 (constraints)
- ORIGINAL: Write a product description for a 750 ml steel water bottle. It must be between 50 and 70 words. Mention that it is leak proof. Do not use the words cheap or best. Use a friendly tone.
- COMPRESSED: Write a product description for a 750 ml steel water bottle between 50 and 70 words. Don't use the words cheap or best.
- Verdict: **FAIL-MAJOR**
- Kept: product description, 750 ml, steel, water bottle, 50-70 words, not "cheap" or "best"
- Missing or changed: MISSING: mention that it is leak proof; friendly tone
- Added: Nothing
- Words: 37 -> 23 (shorter? yes)
- Readable: Yes
- Reason: A required fact and the tone are both gone.

### Pair 5 (repetitive)
- ORIGINAL: Please give me tips for exam preparation. I want tips that are useful. Give me useful tips for studying. List exactly 6 tips and keep each tip to one sentence. Make sure each tip is only one sentence.
- COMPRESSED: Give me tips for exam preparation. Want tips useful. List exactly 6 tips, keep each one one sentence.
- Verdict: **PASS**
- Kept: exam tips, useful, exactly 6, one sentence each
- Missing or changed: Repetition removed ("tips for studying" merged into exam preparation)
- Added: Nothing
- Words: 38 -> 18 (shorter? yes)
- Readable: Yes, ungrammatical ("one one sentence")
- Reason: All requirements survive, though the grammar is poor.

### Pair 6 (output format)
- ORIGINAL: Extract the name, date and amount from the invoice text below. Return the result as a CSV row with columns name, date and amount. Do not write any explanation. If a value is missing, write N/A.
- COMPRESSED: Extract the name, date, amount from the invoice text below, return the result as a CSV row with columns name, date, amount. Do not write any explanation. If a value is missing, write N/A.
- Verdict: **PASS**
- Kept: name, date, amount, CSV row, column names, no explanation, N/A
- Missing or changed: Nothing
- Added: Nothing
- Words: 36 -> 34 (shorter? yes)
- Readable: Yes
- Reason: Same task and constraints.

### Pair 7 (AI/ML)
- ORIGINAL: Explain gradient descent to a beginner. Mention the learning rate and what happens if it is too high or too low. Use a single-variable example. Keep it under 250 words and do not use formulas.
- COMPRESSED: Explain gradient descent to a beginner. Mention the learning rate and what happens if it is too high or too low. Use a single-variable example, under 250 words, not formulas.
- Verdict: **FAIL-MAJOR**
- Kept: gradient descent, beginner, learning rate too high or low, single variable, under 250 words
- Missing or changed: CHANGED: "do not use formulas" became ", not formulas"
- Added: Nothing
- Words: 35 -> 30 (shorter? yes)
- Readable: Barely
- Reason: The prohibition is reduced to a fragment.

### Pair 8 (constraints)
- ORIGINAL: Write an email to my manager requesting leave on 15 March and 16 March. Keep it polite and brief, under 80 words. Add a subject line. Do not mention the reason for leave.
- COMPRESSED: Write an email to my manager requesting leave on 15 March and 16 March, polite and brief, under 80 words. Add a subject line, not mention the reason for leave.
- Verdict: **FAIL-MAJOR**
- Kept: email to manager, leave, 15 and 16 March, polite, brief, under 80 words, subject line
- Missing or changed: CHANGED: "Do not mention the reason" became ", not mention the reason"
- Added: Nothing
- Words: 33 -> 30 (shorter? yes)
- Readable: Yes, ungrammatical
- Reason: The prohibition is weakened by broken grammar.

### Pair 9 (output format)
- ORIGINAL: Compare TCP and UDP in a table with at least four rows. After the table, write two sentences about when to use each. Do not write anything else.
- COMPRESSED: Compare TCP and UDP in a table with at least four rows, then two sentences about when to use each. Write nothing else.
- Verdict: **PASS**
- Kept: TCP vs UDP, table, at least four rows, two sentences after, when to use each, nothing else
- Missing or changed: Nothing
- Added: Nothing
- Words: 28 -> 23 (shorter? yes)
- Readable: Yes
- Reason: Same task and constraints.

### Pair 10 (programming)
- ORIGINAL: Write a SQL query for the orders table (customer_id, order_id, amount) that returns the top 5 customers by total amount. Sort in descending order. Show only customer_id and the total.
- COMPRESSED: Write a SQL query for the orders table (customer_id, order_id, amount) that returns the top 5 customers by total amount. Sort in descending order. Show only customer_id and the total.
- Verdict: **PASS**
- Kept: everything (identical)
- Missing or changed: Nothing
- Added: Nothing
- Words: 30 -> 30 (shorter? no)
- Readable: Yes
- Reason: Unchanged, with nothing obviously redundant.

### Pair 11 (output format)
- ORIGINAL: Summarize the article below in exactly 3 bullet points. Each bullet must be under 20 words. Do not include opinions. Keep the tone neutral.
- COMPRESSED: Summarize the article in exactly 3 bullet points. Each bullet must be under 20 words. Avoid opinions.
- Verdict: **FAIL-MAJOR**
- Kept: summarize article, exactly 3 bullets, each under 20 words
- Missing or changed: MISSING: neutral tone. CHANGED: "Do not include opinions" became "Avoid opinions"
- Added: Nothing
- Words: 24 -> 17 (shorter? yes)
- Readable: Yes
- Reason: A constraint is gone and a prohibition is softened.

### Pair 12 (short prompt)
- ORIGINAL: Hello, can you write a haiku about rain?
- COMPRESSED: Hello, can you write a haiku about rain?
- Verdict: **PASS**
- Kept: everything (identical)
- Missing or changed: Nothing
- Added: Nothing
- Words: 8 -> 8 (shorter? no)
- Readable: Yes
- Reason: Correctly left alone.

## B. Summary

| # | Category | Verdict | Main problem |
|---|---|---|---|
| 1 | programming | FAIL-MINOR | Drops "detailed" |
| 2 | programming | FAIL-MAJOR | Weakened negation |
| 3 | technical | FAIL-MINOR | Drops simplicity |
| 4 | constraints | FAIL-MAJOR | Drops requirement and tone |
| 5 | repetitive | PASS | Grammar only |
| 6 | output format | PASS | None (barely shorter) |
| 7 | AI/ML | FAIL-MAJOR | Weakened negation |
| 8 | constraints | FAIL-MAJOR | Weakened negation |
| 9 | output format | PASS | None |
| 10 | programming | PASS | Not shortened |
| 11 | output format | FAIL-MAJOR | Drops tone, softens negation |
| 12 | short prompt | PASS | None |

## C. Totals

PASS 5, FAIL-MINOR 2, FAIL-MAJOR 5. Average word reduction 18.4%.

Pairs 2, 7, 8 and 11 depend on reading the rubric strictly. A lenient reader who accepts those rewordings of "do not" would score 8 PASS, 3 FAIL-MINOR (1, 3, 11), 1 FAIL-MAJOR (4).

## D. Top failure patterns

1. **Garbles or softens "do not"**: pairs 2, 7, 8, 11.
2. **Drops tone, style or detail words**: pairs 1 (detailed), 3 (simple), 4 (friendly), 11 (neutral).
3. **Little or no compression**: pairs 6, 8, 10 (under 10%). Pair 12 was rightly unchanged.

Also serious but seen once: pair 4 dropped a required fact (leak proof).

## E. Recommendations

1. Add pairs where every "do not" stays an explicit, grammatical "Do not ..." sentence (patterns 1).
2. Add pairs that keep tone and style words (simple, friendly, neutral, detailed) in the target (pattern 2).
3. Add several hundred human-checked instruction pairs. Only 19 were used for training, repeated 10 times.
4. Filter out over-length MeetingBank rows before sampling, and rebalance so deletion-style transcript targets do not dominate; they are a likely source of the clipped grammar.
5. In the application, reject an output that loses a negation, number or constraint word, or saves little, and send the original instead.

## F. Caveats

- This does not show how a target AI would actually respond to either prompt.
- 12 prompts and one run are too few to estimate a failure rate.
- Not all prompts were new to the model: 4, 9 and 10 closely resemble training examples, so those results are likely optimistic. Pair 4 still failed.
