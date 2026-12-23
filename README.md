# Recall Notice

**Cars get recalled when a part turns out to be faulty. AI answers don't. This RAG system recalls its own.**

When a document changes, most RAG systems start giving the new answer to the *next* person. Everyone who already got the old one is still acting on it. Recall Notice remembers what it told people, works out which of those answers an edit has made wrong, and drafts a correction for a person to approve.

![Demo: publishing a new handbook edition and reviewing the recalls](docs/img/demo.gif)

The demo replays real history. In early 2026 a US government staff handbook went from "up to 4 hours" of paid leave to vote to "generally on your own time". The app finds the person who was told the old rule and leaves alone the people whose answers still hold.

## Results

141 held-out cases from **real edits** to that handbook between 2023 and 2026. In 63 of them the old answer had gone bad.

| Which past answers get flagged? | Stale answers caught | False alarms | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Any cited document changed | 62 of 63 | 74 | 0.46 | 0.98 | 0.62 |
| Cited passage changed (how answer caches work) | 59 of 63 | 59 | 0.50 | 0.94 | 0.65 |
| Ask again and compare the answers | 55 of 63 | 32 | 0.63 | 0.87 | 0.73 |
| **Recall Notice** | **55 of 63** | **11** | **0.83** | **0.87** | **0.85** |

The gain over the passage method is 0.13 to 0.28 F1 (95% bootstrap interval), and over asking again it is 0.05 to 0.19. The trade is clear: about 80% fewer false alarms than the passage method, for four more missed answers.

When the RAG system answers first and its own citations are watched, it reaches 0.84 F1 on the 109 questions it answered from the right sentence.

### What did not work

- **Searching new text with old questions barely helped.** I expected this step to be the breakthrough, because a new rule on another page changes nothing the old answer cited. On the test set it caught one more stale answer and added one more false alarm. It stays in, under a strict false-alarm budget, but the ablation shows no measurable gain.
- **My first version was worse than leaving that step out** (0.74 against 0.84 F1). One model was doing two jobs. Splitting it into two judges fixed it. See [benchmark/README.md](benchmark/README.md) for both test runs.
- **It still misses quiet changes**, such as a review day moving from Monday to Tuesday, or one tool dropped from a list of three.

## How it works

```mermaid
flowchart LR
  Q[Question] --> R[Hybrid search<br/>BM25 + vectors + reranker]
  R --> A[Answer with cited sentences]
  A --> L[(Answer ledger)]
  D[New document release] --> W[Watch<br/>did a cited sentence change?]
  D --> P[Percolate<br/>does a new sentence answer an old question?]
  L --> W
  L --> P
  W --> J{Judge<br/>does it matter?}
  P --> J
  J -->|no| K[Leave the answer alone]
  J -->|yes| N[Draft a correction]
  N --> H[A person approves it]
```

1. **Watch.** Every answer stores the exact sentences it relied on. A sentence that only moved to another page or was reformatted counts as unchanged.
2. **Percolate.** New sentences are matched against old questions, which is normal search in reverse.
3. **Judge.** Two small gradient-boosted models, trained on edits from 2019 to 2022, decide whether a change matters. One scores edited text. The other scores new rules.
4. **Correct.** The message quotes the old and new answers. Nothing is sent until a person approves it, and nothing leaves the machine unless you set a webhook.

Design choices worth a look:

- **No API key needed.** Search, reranking and judging run on a laptop CPU with pinned, checksummed ONNX models.
- **Grounded LLM answers.** With an LLM turned on, any sentence without a valid citation, or with a number or address its source lacks, is dropped. If nothing survives, the system says it doesn't know.
- **A provably safe shortcut.** The judge is monotonic, so scoring the best possible case gives an upper bound. If even that can't trigger a recall, the costly search is skipped with an identical result.
- **Time travel.** The knowledge base can be read as of any past release, so each answer can be audited against what the system knew that day.

## Run it

Needs Python 3.11 to 3.14. The first run downloads about 115 MB of models.

```bash
git clone https://github.com/aravind-dumpeti/recall-notice.git
cd recall-notice
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
recall-notice serve --demo      # open http://127.0.0.1:8000
```

The first start takes a minute or two while the handbook is indexed. Or try the small public demo in Docker: `docker build -t recall-notice . && docker run -p 7860:7860 recall-notice`

### Use your own documents

Run `recall-notice serve` without `--demo`, open the page and drop in your files. PDF, Word, Markdown and text files work. To update a document, add the new version with the same file name.

| You can | What happens |
|---|---|
| Ask a question | The answer shows the exact sentence it came from. If nothing covers it, the system says so. |
| Change a document | Before publishing, you see whose past answers would break. |
| Review | Edit, approve or reject each message. An approved correction is watched too, in case the rule changes again. |
| Add missing information | People who asked earlier and got no answer are listed, with a message ready for them. |
| Keep a record | Download every answer, its source and any correction as a CSV file. |

The same from the command line:

```bash
recall-notice publish my-docs/
recall-notice ask "How long is the refund window?" --as priya@example.com
recall-notice check my-docs/                         # dry run after editing: whose answers would break?
recall-notice publish my-docs/ && recall-notice recalls
recall-notice audit record.csv
```

`check --fail-on-recall` exits with an error when an edit would break past answers, so it can guard a docs repository in CI. Scanned PDFs need text recognition (OCR) first.

### Send corrections automatically

Set `RECALL_NOTICE_WEBHOOK` to a URL and a send button appears under Messages. Each approved message is posted there as `{"to": "...", "text": "..."}`, which tools such as Zapier or your own script can turn into an email or chat message.

### Use it with other people

Out of the box only your own computer can open the page. To let others in, open **People** and create an admin account, which turns sign-in on. Then add people in one of three roles:

| Role | Can do |
|---|---|
| Staff | Ask questions. See only their own answers and approved corrections. |
| Reviewer | Also change documents, see everyone's answers, approve corrections and download the record. |
| Admin | Also manage accounts, read the activity log and erase a person's data. |

Other computers need HTTPS. The simplest way is a proxy such as [Caddy](https://caddyserver.com) on the same machine, pointed at `127.0.0.1:8000`. If you have a certificate, use `recall-notice serve --host 0.0.0.0 --certfile cert.pem --keyfile key.pem`. The server refuses to open to the network while there are no accounts.

```bash
recall-notice user add "Aravind" --role admin      # the same from the command line
recall-notice erase --person "Sam"                 # delete everything one person asked
recall-notice erase --older-than 365               # delete answers older than a year
```

What is protected, what is not, and what to check before real use: [SECURITY.md](SECURITY.md).

### Put the demo online

The Docker image is a public demo with a made-up warehouse guide. Every visitor works in a private copy that is held in memory and deleted after an hour, so nobody can see or spoil anyone else's. It fits a server with 512 MB of memory and a tenth of a processor.

[Deploy to Render](https://render.com/deploy?repo=https://github.com/aravind-dumpeti/recall-notice) reads [render.yaml](render.yaml) and uses the free plan. A free server goes to sleep when nobody visits, so the first visit after a quiet spell takes about a minute.

### Use an LLM

```bash
export RECALL_NOTICE_LLM=ollama RECALL_NOTICE_LLM_MODEL=llama3.2
```

`openai` (or any compatible server) and `anthropic` also work. See [.env.example](.env.example). With `openai` or `anthropic`, questions and the passages used to answer them are sent to that company. The page tells people so. Set `RECALL_NOTICE_DOCS=1` to serve the API description at `/openapi.json`.

## Test it

```bash
pip install -e ".[dev]"
pytest                               # 76 tests, under a minute, no downloads
python benchmark/evaluate.py         # reproduces the results table, about 6 minutes on 2 CPU cores
```

## Limits

- One public handbook in English. Results may differ on contracts, medical text or tables.
- An AI assistant wrote the benchmark questions and labels before the engine existed. A script checks each quote against the real text, but no second person has reviewed the labels.
- By default answers are quoted sentences, which can miss context. The reviewer can edit every message.
- Checking 191 past answers against one release took 82 seconds on 2 CPU cores. Checks run when you publish, so a large history takes a while. Vector search is brute force, which suits thousands of passages, not millions.
- Security has been tested by its author and an AI assistant, not by an independent tester. There is no single sign-on, two-factor sign-in or per-document permission. See [SECURITY.md](SECURITY.md).

## Related work

The pieces are not all new, and this project builds on others' ideas:

- [ThatKJ/errata](https://github.com/ThatKJ/errata) also finds sent answers that a changed fact made wrong. A person describes each change, and it is tested on 30 synthetic answers. Recall Notice detects changes from the documents themselves and is tested on real edits.
- [LLM Memory After Source Revocation](https://arxiv.org/abs/2612.12564) studies invalidating stored RAG answers when a source is *revoked*.
- Answer caches such as [Coalent](https://coalent.ai/blog/stale-vs-expensive) drop cached answers when a source changes, which protects the next reader but not the last one.
- Matching new documents to stored queries is known as percolation in search engines.

## Credits

Handbook text: [18F/handbook](https://github.com/18F/handbook), CC0, a US Government work. Individual staff emails are masked. This is an independent project with no link to GSA. Models: all-MiniLM-L6-v2 and ms-marco-MiniLM-L-6-v2 (Apache 2.0), ONNX exports by Xenova. Font: Overpass (OFL). Built with AI assistance (Claude).

MIT licence.
