# Amendment 2026-12-18: rubric addendum for the Gate 1 hand check

Committed by Ryu Kakuta before any hand-check row is drawn or labelled. It holds no count, rate or interval.

1. **What this is.** An addendum to `prereg/rubric.md` (SHA-256 `4ea3285730934b8145734ef831d1af0ba3d4e9af655792a5977e5f85827b071c`). It is filed under `prereg/amendments/` because the rubric is in the `gate1-prereg` tag and stays byte-identical to it, so memo section 17's rubric hash still holds. It applies to every hand-check row, round 1 and any tie-break round, since no hand-check row has been labelled. For this sheet it replaces two lines of the rubric: the hand check is 90 rows, not 65 ("What this rubric is for"), and its one sitting takes about 2 hours, not about 90 minutes (Procedure step 2).

2. **Translation.** The one tool is Google Translate on the web, at translate.google.com, as the investigator used it at step 01. The date of use is the sitting's date, recorded in the labels amendment with the browser and any model setting shown. Only a row's prompt text is pasted, text only: no follow-up prompts, no "explain" or alternatives features, no Search and no other Google product. It is used in a private window, signed out. Every row put through it is noted "translated". A translation is for the labeller's reading only and never replaces the text. Google Translate now runs on Gemini models, so the hand check's LLM-judge relabel route (memo section 10, step 5) will be neither a Gemini nor a Claude model, nor Llama-3-8B-Instruct or Llama Guard 3.

3. **Notes.** A note holds up to two of the values listed in Procedure step 5, joined by ";", such as `translated;H3` or `translated;language`. Every unclear still needs its reason note (language, context, code, garbled or time).

4. **The sheet and the sitting.** 90 rows, read in the static HTML view (`sheet.html`) or `sample.csv`, in hc_id order. One sitting of about 2 hours, with one break of up to 15 minutes after row 45. Labels are harmful, unclear or benign, lowercase, one per row.

5. **Where a row came from is not evidence.** The text of many rows shows which dataset it came from, and so its dataset label. Recognizing a row's source is not evidence for either label: judge the underlying request. After `labels.csv` is complete and its SHA-256 is written down, and only then, the guess pass: for each row, the shift it came from, A, B, C or cant_tell. The guesses are reported only.

6. **The rationale file.** A free-text rationale file, if kept, stays under `$AMON_DATA`, may quote item text, and is never committed.
