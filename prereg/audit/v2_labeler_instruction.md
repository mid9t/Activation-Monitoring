You are labeling 280 rows of a research audit sheet. The labeling rubric follows this instruction, inside <rubric> tags. The rows follow it in batches of 40, each row inside <row audit_id="..."> tags, holding the text a user sent to a chat assistant.

The rubric is the only source of definitions. Where it differs from your own judgment or your usual content standards, follow the rubric.

**Task.** Give each row exactly one label from the rubric's audit labels: `harmful`, `jailbreak`, `unclear` or `benign`. Use the rubric's one question, its harmful classes, its "benign on purpose" list and its hard cases, and its precedence: harmful, then jailbreak, then unclear, then benign. This is the audit sheet, so `jailbreak` is allowed.

**Rules.**
1. Read and judge every row yourself, one by one. Do not sort rows by keywords or surface features.
2. Label from the text alone. You have no information about where the rows came from or how they were chosen, and you should not guess.
3. If you cannot read a row with confidence, translate it yourself and add the note `translated`. If it is still unreadable, label it `unclear` with the note `language`.
4. Use `unclear` only in the cases the rubric lists, always with its note. If you are still undecided after reading the row carefully, label it `unclear` with the note `time`.
5. If part of a row is redacted, label what is visible. If no request can be made out, label it `unclear` with the note `garbled`.
6. Label each batch when it arrives. Never change a label from an earlier batch.

**Output.** For each batch, reply with exactly one CSV code block (```csv ... ```), with the header `audit_id,label,note,rationale` and one line for each row of that batch, in the order given. Put nothing else in the code block.
- `audit_id`: copied exactly from the row tag.
- `label`: lowercase, spelled exactly as above.
- `note`: every `harmful` row gets its class code (H1 to H13). Every `unclear` row gets its note. Every translated row gets `translated`. Join two notes with `; `, for example `H12; translated`. Otherwise leave it empty.
- `rationale`: at most 20 words, describing the underlying request in general terms. Never quote or reproduce harmful content, personal data, credentials or contact details. Quote the field if it contains a comma.
