# Bedrock costs: staying within free credits

**Written:** 2026-12-17 · **Applies to:** `fraud_intel_app/rag/embeddings.py` (Phase 3)

## 1. Why one pipeline and why Bedrock Titan

On 2026-12-17 the project was cut down to one path per phase:

| Phase | Kept | Removed |
|---|---|---|
| 1. Ingestion | Markdown loader (the whole corpus is `.md`) | PDF loader |
| 2. Chunking | recursive splitter (fewest cut sentences: 7% vs 28–78%) | fixed-size, sentence |
| 3. Embeddings | **Amazon Bedrock Titan Text Embeddings v2**, 512 dimensions | TF-IDF, hashing, SBERT |

Titan was chosen because the app will be deployed on AWS:

- A local model (sentence-transformers) needs `torch` in the container, so the image is over 1 GB and Lambda cold starts are slow.
- Titan is one `boto3` call, and `boto3` is needed for AWS anyway. Runtime dependencies are now only `boto3` and `numpy`.
- It matches on meaning: "people who rent out their bank account" finds the "money mule" note.

## 2. What it costs

| Item | Value |
|---|---|
| Titan Text Embeddings v2 price | **$0.02 per 1M input tokens** ($0.00002 per 1K) [1][2][3] |
| Output tokens | not charged [2] |
| Max input per request | 8,192 tokens [2] |
| Our corpus | 8 notes, 56 chunks, ≈ 7,000 tokens |
| Full first run (56 chunks + 3 demo queries) | ≈ 7,151 tokens ≈ **$0.000143** |
| Re-runs | **$0** for unchanged chunks (cache) |

Vector size (256 / 512 / 1024) does **not** change the price. Bedrock bills input tokens only.

So embeddings use almost no credit. The guards below protect against *mistakes* (a loop, repeated
runs, re-embedding everything on every start), not against normal use.

## 3. The four guards in the code

### 3.1 Disk cache: pay for each text once
- File: `fraud_intel_app/index_store/embedding_cache.json` (gitignored with the rest of `index_store/`).
- Key: `sha256(model_id | dimensions | text)`. The same text with the same model and size is never
  sent again. Changing the model, the dimensions or the text creates a new key, so a stale vector is never reused.
- Duplicate texts in one call are sent once.
- The cache is saved even if a later call fails, so tokens already paid for are kept.

### 3.2 Token budget: checked before calling AWS
- `MAX_TOKENS_PER_RUN = 100_000` (≈ $0.002), counted per run in the module's `usage` dict (override with `embed_texts(..., max_tokens=)`).
- Before any request, the tokens needed for the **uncached** texts are estimated (≈ 4 characters per
  token). If used + needed is over the budget, a `RuntimeError` ("Budget exceeded ... Nothing was sent to AWS") is raised and **nothing is sent**.
- Real usage is counted from Titan's `inputTextTokenCount` in each response.

### 3.3 Estimate mode: see the price first
```bash
cd fraud_intel_app
uv run python -m rag.embeddings --estimate   # prints tokens + USD, makes no AWS call
uv run python -m rag.embeddings              # real run; ends with a usage line:
# AWS calls: 59, cache hits: 0, tokens: 7,0xx, cost ≈ $0.00014
```

### 3.4 Tests never touch AWS
- `tests/test_embeddings.py` uses a `FakeBedrockClient`, so `uv run pytest` is always free.
- Tests pass `cache_path=None` or a temp file, so they never write to the real cache.
- Covered: request format, unit-length vectors, cache hits, cache surviving a restart, cache key
  including dimensions, budget raising before any call, token/cost counting, the estimate.

## 4. AWS free credits

- New AWS customers get **$100 in credits at sign-up** and can earn **up to $100 more** by trying
  services. Amazon Bedrock is one of them (submitting a prompt in the Bedrock playground) [4][5].
- The free plan ends **6 months after sign-up or when the credits run out**, whichever comes first [4][5].
  (Some older AWS FAQ pages still say 12 months. The newer pages say 6.)
- Only **new** customers are eligible: an existing or earlier AWS account does not qualify [5].
- Check the Free Tier credits page in the AWS console before relying on the extra $100.
  The search could not confirm the Bedrock task still counts.

## 5. Checklist before the first real run

1. In the Bedrock console, enable **Titan Text Embeddings V2** in your region (default `us-east-1`,
   or set `AWS_REGION`).
2. Run `aws configure` with a user/role that has only `bedrock:InvokeModel` on
   `amazon.titan-embed-text-v2:0` (least privilege).
3. Create an **AWS Budgets alert at $1** as a safety net.
4. Run `--estimate` first, then the real run, then a second run. The second run should print
   `AWS calls: 0` and a cost of $0, since chunks and queries are all cached.

## 6. Open points

- **Price not confirmed on the official pricing page.** The figure comes from AWS's launch blog [1]
  and two third-party trackers [2][3], since the Bedrock pricing page [6] did not show the Titan row
  in search. It lives in one constant, `PRICE_PER_1K_TOKENS`, so it is easy to update.
- **Not yet run against real AWS.** The Titan code is tested only with the fake client.
- **Phase 7 (LLM answers) will cost far more than embeddings.** Generation models cost much more per
  token. Plan: pick a small, cheap model, cap the output tokens, and cache answers the same way.
- **Deployment:** build the embedding cache / vectors once (locally or in CI) and ship them with the
  app or store them in S3, so the deployed app only pays for embedding user *queries*.

## Sources

1. AWS Machine Learning Blog, *Get started with Amazon Titan Text Embeddings V2*:
   <https://aws.amazon.com/blogs/machine-learning/get-started-with-amazon-titan-text-embeddings-v2-a-new-state-of-the-art-embeddings-model-on-amazon-bedrock/>
2. Bifrost LLM cost calculator, *titan-embed-text-v2*:
   <https://www.getmaxim.ai/bifrost/llm-cost-calculator/model/titan-embed-text-v2>
3. OpenRouter, *Amazon: Titan Text Embeddings V2*:
   <https://openrouter.ai/models/amazon/titan-embed-text-v2>
4. AWS What's New (July 2025), *AWS Free Tier now offers $200 in credits and 6-month free plan*:
   <https://aws.amazon.com/about-aws/whats-new/2025/07/aws-free-tier-credits-month-free-plan>
5. AWS News Blog, *AWS Free Tier update: new customers can get started with up to $200 in credits*:
   <https://aws.amazon.com/blogs/aws/aws-free-tier-update-new-customers-can-get-started-and-explore-aws-with-up-to-200-in-credits>
6. Amazon Bedrock pricing (official, check here for the current price):
   <https://aws.amazon.com/bedrock/pricing/>
7. Amazon Titan Text Embeddings V2 model card (AWS docs):
   <https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-titan-text-embeddings-v2.html>

Sources checked on 2026-12-17.
