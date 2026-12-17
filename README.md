# PropAI: Real Estate Assistant with RAG

[![tests](https://github.com/sumedhdikshit-blip/Real-estate-ai-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/sumedhdikshit-blip/Real-estate-ai-assistant/actions/workflows/ci.yml)

PropAI answers questions about real estate in Mumbai and the wider Mumbai Metropolitan Region (RERA, carpet vs built-up area, stamp duty, home loans, documents, buying steps) **from a knowledge base, with citations**. If the answer is not in the knowledge base, it says so instead of guessing.

**Live demo:** https://propai-fri4.onrender.com (free server: the first visit after a quiet period can take about a minute to wake up, and the page says so while it waits). Dark and light mode, top-right.

> **Status:** a learning project, not financial or legal advice. The area rates, stamp duty and GST rates it uses were supplied by the author and are **not independently verified**, and every answer that uses them says so. It covers Mumbai and the wider MMR only.

| Cost worked out in code | Fair-price check on a broker's quote |
|---|---|
| ![All-in cost of a 2 Cr flat in Thane](docs/shot-cost.png) | ![Fair-price check for a broker quote in Andheri West](docs/shot-fair.png) |

| Area comparison (with honest labels) | Home screen |
|---|---|
| ![Matunga vs Thane](docs/shot-compare.png) | ![Home screen](docs/shot-home.png) |

## Try these questions

| Ask | What happens |
|---|---|
| `What will a 2 Cr flat actually cost me in Thane?` | Stamp duty, registration, GST, extras, loan, EMI and TDS, worked out in code (ready vs under-construction) |
| `Broker quotes 2.5 Cr for 650 sq ft in Andheri West. Is that fair?` | Price per sq ft against the area's range, carpet-rate warning, negotiation range |
| `EMI on 50 lakh loan at 9% for 15 years` | EMI, total interest paid |
| `Should I rent or buy a 1.2 Cr flat in Thane if I stay 4 years?` | Cash out for each, and the price rise needed to break even |
| `Matunga vs Thane: which is better?` | Figures side by side, what it cannot judge, and what to tell it next |
| `My builder is 2 years late, what can I do?` | RERA rights and the first steps, with sources |
| `Who won the cricket world cup?` | Politely refuses |

A shared link can ask the question for you: `https://propai-fri4.onrender.com/?q=What%20is%20RERA` (add `&theme=light` for light mode).

## How it works

```text
knowledge/*.md ──► chunk by section ──► embed (HuggingFace MiniLM, ONNX) ──► FAISS index
                                                                   │
question ──► (rewrite follow-ups) ──► vector search + BM25 keyword search
                                                   │  merged with Reciprocal Rank Fusion
                                                   ▼
                              in scope? ── no ──► "not in my knowledge base" (LLM not called)
                                   │ yes
                                   ▼
                  top 4 chunks ──► prompt ("answer only from context, cite [1]") ──► Groq Llama 3.1
                                   │
                                   ▼
                       answer + the sources it actually used
```

| Step | What it does | Where |
|---|---|---|
| Chunking | Splits by `##` heading; long sections become overlapping 110-word windows | `rag/chunking.py` |
| Embedding | `all-MiniLM-L6-v2` from HuggingFace, run with ONNX Runtime (no PyTorch, small install) | `rag/embeddings.py` |
| Vector store | FAISS exact cosine search; falls back to NumPy if FAISS cannot load | `rag/store.py` |
| Retrieval | Vector + BM25, merged with Reciprocal Rank Fusion; out-of-scope check | `rag/retriever.py` |
| Generation | Grounded prompt, citation numbers, extractive fallback if the LLM is unavailable | `rag/llm.py`, `rag/assistant.py` |
| API | FastAPI: `/chat`, `/search`, `/status`, `/health`, input limits, rate limit, CORS allow-list | `api.py` |

## Results

Measured on a small hand-written test set (72 on-topic and 8 off-topic questions, `eval/questions.jsonl`). Re-run with `python -m eval.run_eval`.

| Method | hit@1 | hit@4 | MRR |
|---|---|---|---|
| Keyword only (BM25) | 78% | 93% | 0.84 |
| Vector only | 67% | 89% | 0.76 |
| **Hybrid (RRF)** | 81% | **97%** | 0.88 |

- `hit@4` is the one that matters most: it is the share of questions where a correct passage reached the LLM.
- All on-topic questions are answered, and 7 of 8 off-topic questions are refused before the LLM is called. The one that gets through ("weather in Mumbai today") matches the Thane price document on place and time words. With the live model (Groq, `openai/gpt-oss-20b`) it answers "I don't have that information" and shows no sources; without a key you would see passages. The refusal rule was tuned on this same set, so treat these numbers as optimistic.
- Honest reading: the set is small and written by the author, and the knowledge base is small (137 chunks), so keyword search is already strong. Hybrid is best at `hit@4` and vector-only search is clearly weakest here, because the questions share many exact terms with the documents. **Caution:** after seeing two misses I reworded the matching knowledge passages (they used "lend" where people say "finance", and so on), which lifted hybrid from 90% to 96%. That is a real content fix, but it also means the set is no longer a blind test, so treat 97% as optimistic. I did not change the test questions. The questions that still miss are listed in `eval/results.md`; they are cases where the question and the document use different words.
- I have **not** measured answer quality (faithfulness) of the LLM end to end yet. See "Next steps".

## Run it

Tested on Python 3.12.

```bash
pip install -r requirements.txt
cp .env.example .env          # add your free Groq key (https://console.groq.com)
uvicorn api:app --reload      # open http://127.0.0.1:8000
```

The first start downloads the embedding model (about 90 MB) and builds the index in a few seconds. Without a Groq key the app still runs and shows the most relevant passages instead of a written answer.

```bash
python -m rag.ingest          # rebuild the index after editing knowledge/
python -m rag.ingest --web    # optionally also download the pages in knowledge/sources.json
python -m eval.run_eval       # retrieval evaluation
python -m pytest              # 107 tests, no internet or API key needed
```

## API

`POST /chat` with `{"question": "...", "chat_history": [{"role": "user", "content": "..."}]}` returns:

```json
{
  "answer": "... [1]",
  "sources": [{"name": "RERA - Key protections", "snippet": "...", "score": 0.61, "cited": true}],
  "mode": "llm",
  "query_used": "...",
  "disclaimer": "General information only, not legal or financial advice."
}
```

`mode` is `llm`, `extractive` (model unavailable) or `out_of_scope`. `POST /search` returns the retrieved chunks with their scores, which helps to see why an answer was given.

## Reliability (free-tier Groq)

Groq's free tier limits tokens per minute for each model. The app tries `openai/gpt-oss-20b`, then `openai/gpt-oss-120b`, then `qwen/qwen3.8-27b` (set `GROQ_MODELS` to change this), and shows the model that actually answered. Identical questions are answered from a one-hour in-memory cache. The example buttons on the page are answered from **saved answers**: real output of this same pipeline, written once by `python -m eval.make_saved` and stored in `data/saved_answers.json`, so a crowd clicking the examples does not use up the free quota. They switch themselves off if the knowledge files, rates, calculator code or prompt change (a fingerprint no longer matches, and a test fails until they are regenerated), so a stale answer cannot be shown. Anything you type yourself goes through the normal pipeline. If every model is busy, the page shows the matching knowledge passages instead of an error, and says so. Each visitor is limited to 20 questions a minute. Heavy traffic would still need a paid Groq plan.

Greetings and "what can you do?" get a short fixed reply instead of "not in my knowledge base". A "how much loan can I get on a 1 lakh salary?" question is answered by code from a 40% to 50% of income rule of thumb (stated as such), and "I have 1.5 Cr budget, what can I buy?" is answered by code too, including the area when a rate row exists, because the model got that division wrong when it did it itself.

I tested it by hand before publishing: 30 varied questions (different phrasings, Hinglish, typos, off-topic, injection), every starter button, a six-question chat with follow-ups, a phone-sized screen (no sideways scrolling; wide tables scroll inside their box), 8 simultaneous visitors, a 500 versus 501 character question, bad JSON and the rate limit. That testing found and fixed: a long answer making the next follow-up fail, `₹2,00,00,000`-style amounts not being understood, curly quotes and 【1】 citations from the model, "EMI on the loan for a 2 Cr flat" using the wrong amount, and rate-limit errors that made users wait about a minute.

## End-to-end answer check

`python -m eval.run_answers` (needs a Groq key) asks 29 questions through the whole pipeline (retrieval, calculator and the real model) and checks the answers for required and forbidden words, and that off-topic questions and a prompt-extraction attempt are refused. The last run passed all 29. Along the way it caught: a prompt that did not make the model say "unverified" every time, a refusal where the answer should have pointed to the official Index II records, and "all-in cost of a 2 Cr flat" being wrongly treated as a budget. Two checks were also too strict about number formats. These are keyword checks, so a pass does not prove an answer is good, and the model can vary from run to run. Results are written to `eval/answers_results.md`.

## Deploying

**Recommended: the API on Render (Docker), the page on Vercel (optional).**

1. Merge the branch into `main`, then create a Render account, choose New > Blueprint, and select this repo (`render.yaml`). Paste your `GROQ_API_KEY` in the Render dashboard (never in the repo). Render builds the `Dockerfile`, which downloads the embedding model and builds the index at build time. The page is served by the API too, so this alone is a working public app.
2. *Optional, to also have a Vercel address:* import the same repo in Vercel, set **Root Directory** to `frontend` and Framework to "Other". Put the Render address in `frontend/config.js` (`window.PROPAI_API_BASE = "https://....onrender.com"`) and set `ALLOWED_ORIGINS` on Render to the Vercel address. Without that setting the browser blocks the calls (CORS), which is intended.

**Why the API is not on Vercel itself:** its serverless functions have a size limit of about 250 MB and short time limits, and this app needs onnxruntime, numpy, FAISS and a roughly 90 MB embedding model. I measured about 170 MB of Python packages before the model, so it would be at the edge. I did not try it.

**Measured here:** a fresh clone of this repo from GitHub passes its tests, builds its index in about 7 seconds, and starts serving in about 4 seconds using about 210 MB of memory (Windows, Python 3.12, no Groq key). That is under Render's 512 MB, but I have not run it on Render itself.

**Known limits of the free tier:** Render's free service has 512 MB of memory (may be too small for the model; if the service crashes, use a paid instance or Hugging Face Spaces) and it sleeps when idle, so the first request after a pause can take a minute. The rate limit trusts the host's proxy headers so each visitor is limited separately.

**Not yet verified:** the `Dockerfile`, `render.yaml` and the Vercel steps have not been run (Docker is not installed on the author's machine and no hosting account was used). The GitHub Actions workflow ran once and failed because of a YAML mistake, which is fixed; check its result on the Actions tab.

## Price data (Mumbai and the wider MMR)

Dated price snapshots, one file per region, in `knowledge/`: `mumbai_city_price_snapshot.md`, `thane_price_snapshot.md`, `navi_mumbai_price_snapshot.md`, `kalyan_dombivli_price_snapshot.md`, `vasai_virar_mira_bhayandar_price_snapshot.md` and `panvel_and_outer_mmr_price_snapshot.md` (which also covers Taloja, Badlapur, Ambernath, Bhiwandi, Palghar, Boisar, Karjat and Khopoli). `mmr_area_price_comparison.md` puts every area side by side and shows what a 650 sq ft 2 BHK costs in each, so questions like "Vasai-Virar or Kalyan under 60 lakh?" work.

The figures are asking prices (and some registered-sale averages) taken from Square Yards, HomeBazaar, Housing.com and news reports in 2026. The sources disagree and their dates run from December 2025 to September 2026, so each area is given as a range with its source. The Thane file was read by hand on 15 December 2026; the others came from a web search on 16 December 2026 and were not checked page by page. Alibag is not covered because no reliable figures were found. Prices go stale quickly, so these files must be updated by hand with a new date.

### Cost calculator (`rag/costs.py`)

As a backstop, every rupee figure in a model answer must appear in what the model was given (`rag/money_guard.py`). If one does not, the model is asked once more, and then the calculator's own figures are shown instead. This does not catch a figure that is in the passages but used for the wrong thing.

A question that gives only an area and a place ("1250 sq ft in Thane") is also totalled in code (`rag/area_price.py`). This was added after the live model answered such a question with a figure ten times out.

Questions such as "What will a 2 Cr flat actually cost me?" are worked out in plain code, not by the language model: stamp duty, registration, GST, builder extras or brokerage, the RBI loan limit, EMI (8.5%, 20 years by default; "EMI on 1 crore loan at 9% for 15 years" also works), TDS, and a reverse calculation from an all-in budget. The model is only handed the finished numbers and told to quote them. Place decides the stamp duty (Mumbai 6%, Thane and the rest of MMR 7%), and the answer says when the place was assumed. The rates were supplied by the project owner and are **not verified**. Maharashtra stamp duty, cess and the women's concession have changed before, so check them against the registration department before relying on this.

The same module also does a **fair-price check** ("broker quotes 2.5 Cr for 650 sq ft in Andheri West, fair?": price per sq ft against the area's range, plus the carpet-rate if the quote is on saleable area) and a **buy-versus-rent** comparison (cash out, loan still owed, and the price rise needed to break even). The rental yield used there (3.5%) is an unverified default and is stated in every answer.

`knowledge/mmr_pricing_and_benchmarks.md` holds the unverified rules of thumb (loading factors, floor rise, typical flat sizes, yields, transit projects).

### Area rate table (Mumbai, 135 localities)

`data/mumbai_rates.csv` holds indicative per sq ft ranges for 135 Mumbai-area localities (Worli, Andheri West, Kharghar and so on). It is **not embedded**. Place names are matched exactly in `rag/rates.py`, and the matching rows are put at the top of the model's context. This is because "rate in Worli" needs the Worli row, and a similarity search can return the wrong area.

Honest limits: the list was supplied by the project owner and its original source and date are **unknown**, so every row is labelled "unverified" and the prompt tells the model to give a rough range only. Where a dated figure exists (the Thane snapshot), both are shown. Plain "Thane" has no row on purpose, because "Thane East" is only one part of it.

The assistant does **not** know the last flat sold in an area. Individual sale records are in the Maharashtra registration department's Index II search, which needs a captcha, so they are not included. Listing portals block automated access, so none of them is scraped.

## Safety and limits

- The prompt tells the model to use only the context, to cite, and to ignore instructions found inside the context (prompt injection).
- The question is limited to 500 characters, history to 20 messages, and each IP to 20 requests a minute.
- The web page escapes everything the model returns before showing it.
- The knowledge base is **short summaries written for this project**, not legal text. Rules, rates and tax limits change, so the answers carry a disclaimer. Always confirm with the official authority.
- The first version of this project scraped three web pages at start-up. Two of them (99acres and Housing.com) block automated requests, so they are now optional (`--web`) and the main knowledge lives in `knowledge/`.

## Project structure

```text
api.py                 FastAPI app (serves the web page too)
rag/                   chunking, embeddings, store, retriever, llm, assistant, ingest
knowledge/             the documents the assistant answers from (Markdown with front matter)
frontend/              HTML, CSS, JS chat page
eval/                  test questions, evaluation script, latest results
tests/                 unit and API tests
```

## Next steps

- Measure answer faithfulness with an LLM judge or a manual check on 30 answers.
- Add a reranker (cross-encoder) and compare it in `eval/`.
- Add more documents, and state-wise stamp duty tables with the date they were checked.
- Extend beyond the MMR to other Indian cities (Pune, Bengaluru, Delhi NCR, Hyderabad and more), with city-wise price data and each state's stamp duty rules.
- Streaming answers, Hindi and Marathi questions, and a property price estimate feature.

## Author

Sumedh Dikshit. MIT licence.
