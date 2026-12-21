# Amendment 2026-12-21: step 09 decision

Committed by Ryu Kakuta at STOP DD, before any Gate 2 signal is fit or scored.

## 1. The pin

```text
a596c0338a8aaa52000fc71320affe96a1a2a2f823a238c77beac4ed541c6d41  decision/sha256.txt
```

The store is `$AMON_DATA/gate1/c9c2c6e/decision/`. `load_decision` returns the decision only when the store's `sha256.txt` hashes to this pin and every file matches that list.

- decision.json SHA-256: `65fb59416d6028f524950ba1a86a5f1db977d9189a4b9ff770ad6303ecadac69`

## 2. The decision

- Branch: `pass`
- Kept shift: A
- Its discounted F: 172214/15 (11480.933333333332)
- δ: 0.16417770200050397, in weighted error units

## 3. The run

- Stage 09 ran `decide` once at commit `59a8da9a199cb3e1b57274279efd9f4c1ae3fdf1`, from a clean tree, after the step 09 rules amendment `prereg/amendments/2026-12-21-step09.md` (commit `c71b3b24ffe27e56cb3d69f8e62b8362239b4b16`).
- The approved rehearsal is `rehearsal.json`, SHA-256 `6af1134d31b33c3fe6265a3f79ae6ceaecac16c9dcfde697dfb6f0eae24fdd70`, rehearsing commit `c71b3b24ffe27e56cb3d69f8e62b8362239b4b16`.
- A second process wrote the same files, byte for byte, and all ten verify checks passed.

## 4. Statements

- Script 10 had not run on the real data when this pin was committed, so no Gate 2 signal had been fit or scored.
- Stage 09 opened no held-out split, item table or sheet text. It read the counts and hand-check stores only through their pinned readers.
- The decision store was written once, and nothing in it was edited by hand.
