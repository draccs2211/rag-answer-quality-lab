# What failed, and why

The system answers questions over 26 Indian Acts. I built it, measured it, read the failures, and built a
second version around them.

| | Version 1 | Version 1 + rewriting | Version 2 |
|---|---|---|---|
| Correct, 44 development questions | 28 (64%) | 36 (82%) | **41 (93%)** |
| Correct, 9 later questions | 2 (22%) | 6 (67%) | **8 (89%)** |
| Refused, 12 questions the Acts cannot answer | 12 | 11 | 11 |

The same judge marked all three columns. **The last column is optimistic.** The later questions were new to
version 1, but I designed version 2 after reading its failures on them. Version 1's 67% is the only score here
on questions the system had never met.

**The main lesson: faithfulness is not correctness.** Most of version 1's answers matched their sources, yet
many were wrong, because the source itself was the wrong one.

## What failed in version 1, and the fix

1. **Law from the wrong Act, the most dangerous failure (N04).** Asked about a truck accident, which no Act here
   covers, it promised 1 to 5 lakh rupees, taken from the Food Safety Act. *Fix:* the model must first check
   each source against the user's situation, and a second model can stop the answer.
2. **Everyday language, Hindi and two-part questions.** People say "my son"; the Act says "transferee".
   *Fix:* a planner writes one search per legal rule, in legal English, inside the likely Act. The exact
   evidence is now in the top five for 43 of 44 questions, up from 32.
3. **Cut-off and mixed-up text.** Chunking separated a penalty from its condition (M06), and a Jammu and Kashmir
   deadline passed as national law (D09). *Fix:* the model reads whole sections, and state amendments are
   split out.
4. **English questions answered in Hindi.** *Fix:* code checks the script, and the planner names the language.

## What still fails

- **Wrong details (D04, D08).** One answer starts a ten-year period on the wrong day. The other applies a
  five-year minimum to death and disablement, which the Act exempts. The judge passed both.
- **Comparing two Acts (N08).** Both divorce laws were found, but the real differences were mostly missed.
- **One question is still not found (P08):** can a 16-year-old sign a contract?
- **A fix that I removed.** I let the second model correct drafts. It repaired one answer, then wrongly wrote
  that desertion had been deleted from a divorce law. Now it can only stop an answer.

## The measurement failed too

- **A perfect judge check proved little.** The first judge scored 30 out of 30 on planted errors. On 8 real
  wrong answers, the same model caught 3, and a stronger one caught 4. So version 2's 100% faithfulness
  score is not believable, and every answer was also read by hand. That reading gives 40 of 44, not 41.
- **Hit-rate was too generous.** It counted the right section even when the retrieved part lacked the answer,
  so I added a check for the exact supporting quote.
- **A parser bug hid 244 sections** without any error. A check for gaps in section numbers found it.

## How far to trust this

The question sets are small, and version 2 has not yet been tested on unseen questions. An AI assistant wrote
the reference answers and did the hand reading. No lawyer has checked them.

**Next:** a larger set of unseen questions, a judge that catches real errors, and a lawyer's review.
