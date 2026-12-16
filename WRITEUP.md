# What failed, and why

The system answers questions over 26 Indian Acts. I measured it, read the failures, fixed three causes and
measured again. The best setup went from **73% to 82%** correct on 44 answerable questions, and it refuses
all 8 questions the corpus cannot answer.

| | Before | After | Before, with rewriting | After, with rewriting |
|---|---|---|---|---|
| Exact evidence in the top 5 | 68% | 73% | 77% | **93%** |
| Correct answers | 28/44 | 27/44 | 32/44 | **36/44** |
| Answers fully supported by sources | 31/34 | 33/36 | 38/40 | 37/41 |
| English questions answered in Hindi or Hinglish | 19/34 | 8/35 | 23/37 | 8/37 |

"Rewriting" turns the question into legal English before searching.

**The main lesson: faithfulness is not correctness.** Support rates were above 90% throughout, while up to
39% of answerable questions had no fully correct answer. A model can quote its source faithfully when the source is wrong.

## What I fixed

1. **A cut section lost its legal condition (M06).** Cancelling a business licence applies only to an
   employer convicted before. Chunking cut the text just after that condition, so the model gave
   cancellation as the normal penalty. *Fix:* search small chunks, but give the model whole sections.
2. **Regional law passed as national law (D09).** The dataset mixes state amendments into the section text,
   so the model gave a Jammu and Kashmir deadline as the national one. *Fix:* split them out (20 sections).
3. **English questions were answered in Hindi.** The prompt said to match the question's language.
   *Fix:* code now chooses the script. This only half worked: the model switched to Hinglish instead.

## What still fails

- **Everyday language.** People say "my son" and "my house"; the Act says "transferee" and "transferor".
  Adding keyword search to semantic search made this worse, not better (hit@5 of 68% against 77%).
- **Hindi and Hinglish without rewriting: 0 of 4**, because the embedding model only knows English. With
  rewriting, 3 of 4.
- **A repealed Act answers for the current one (M03).** Without rewriting, the fine for disobeying a
  consumer commission still comes from the 1986 Act instead of the 2019 Act.
- **"Not in my sources" became "does not exist" (M01).** The model said the RTI Act has no daily fine. It
  does; that section was not retrieved.

## Failures in the measurement

- **A perfect judge check proved little.** The judge scored 30 out of 30 on planted errors, then passed real
  ones: the wrong Act (M03), a wrong deadline (M02), and a source number given as a section number (C06).
  It also flagged harmless closing sentences such as "you would have more time to sue".
- **Correctness punishes short answers.** Without rewriting, the fixes found more evidence, yet the score fell
  by one. Three answers that were right before and after dropped to "partial". "Thirty days." lost marks because my
  reference also mentions extensions.
- **Hit-rate was too generous.** It counted the right section even when the retrieved part lacked the
  answer, so I added the stricter "exact evidence" measure.
- **A parser bug hid 244 sections** without any error. A check for gaps in section numbers found it.

## How far to trust this

- The fixes and the rewriting were designed after seeing failures on these same questions. The gains need
  a fresh question set before they can be believed in full.
- The set is small: one question is about 2 points, and only 4 questions are in Hindi or Hinglish.
- The same model, gpt-4o-mini, writes and judges the answers.
- An AI assistant wrote the questions and did the error review. No lawyer has checked them.

## Next

Test on new questions with a different model as judge, detect the question's language properly, and mark
repealed Acts so that they are used only when asked for.
