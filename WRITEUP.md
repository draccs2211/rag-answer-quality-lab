# What failed, and why

The system answers questions over 26 Indian Acts. I measured it, read the failures, fixed three causes and
measured again. The best setup rose from **73% to 82%** correct on the questions I developed it with. On
**fresh questions it got 67%** (6 of 9). That lower number is the one to believe, although 9 is a small sample.

| Correct answers | Before fixes | After fixes | Fresh questions |
|---|---|---|---|
| Without rewriting | 28/44 (64%) | 27/44 (61%) | 3/9 (33%) |
| With rewriting | 32/44 (73%) | 36/44 (82%) | **6/9 (67%)** |

"Rewriting" turns the question into legal English before searching. The fresh questions were committed to Git
before the system was run on them.

**The main lesson: faithfulness is not correctness.** On the development questions at least 90% of answers
were fully supported by their sources, yet many were wrong or incomplete, because the source itself was
the wrong one.

## What I fixed

1. **A cut section lost its legal condition (M06).** Cancelling a business licence applies only to an
   employer convicted before. Chunking cut the text just after that, so the model gave cancellation as the
   normal penalty. *Fix:* search small chunks, but give the model whole sections.
2. **Regional law passed as national law (D09).** The dataset mixes state amendments into the section text,
   so the model gave a Jammu and Kashmir deadline as the national one. *Fix:* split them out (20 sections).
3. **Over half the answers to English questions came back in Hindi.** *Fix:* code now chooses the script. This only
   half worked: about a fifth of them now come back in Hinglish.

## What still fails

- **Law from the wrong Act, the most dangerous failure (N04).** Asked about a truck accident, which no Act
  here covers, the system promised 1 to 5 lakh rupees. That comes from the Food Safety Act. It happened only
  with rewriting, which made the question sound like a section on compensation. Without it, the system refused.
- **Everyday language.** People say "my son"; the Act says "transferee". Adding keyword search made this
  worse, not better (hit@5 of 68% against 77%).
- **Hindi and Hinglish need rewriting.** Without it, 0 of 4 development questions were right; with it, 3 of 4.
- **Comparing two Acts (N07, N08).** Both sections were found, but the model invented a difference between
  two identical time limits, and missed the real differences between two divorce laws.

## Failures in the measurement

- **A perfect judge check proved little.** The judge scored 30 out of 30 on planted errors, then passed real
  ones. It accepted the food-law answer above as fully supported. It also marked N12 correct, although the answer
  gave the 90-day limit for the inquiry instead of the three months allowed for complaining. By my reading
  the fresh scores are nearer 2/9 and 5/9.
- **Correctness punishes short answers.** "Thirty days." got only "partial" because my reference also
  mentions extensions.
- **Hit-rate was too generous.** It counted the right section even when the retrieved part lacked the
  answer, so I added a stricter check for the exact supporting quote.
- **A parser bug hid 244 sections** without any error. A check for gaps in section numbers found it.

## How far to trust this

- Only 13 fresh questions: 9 answerable and 4 not. Five of the 9 use sections already covered in development.
- The same model, gpt-4o-mini, writes and judges the answers.
- An AI assistant wrote the reference answers and did the error review. No lawyer has checked them.

## Next

Check that the retrieved Act actually covers the situation before answering, use a different model as
judge, and collect a larger set of fresh questions.
