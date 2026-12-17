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

## 5. Answer generation (Phase 5): Amazon Nova Micro, region Mumbai (ap-south-1)

`fraud_intel_app/rag/generation.py` calls **Amazon Nova Micro** through the Converse API.
The default AWS region is **`ap-south-1` (Mumbai)**, for Titan and Nova alike (`AWS_REGION` changes it).
Converse works the same for every Bedrock model, so switching is one constant or `LLM_MODEL_ID`.

| Item | Value |
|---|---|
| Nova Micro, in-region Mumbai (`amazon.nova-micro-v1:0`) | **$0.041 per 1M input tokens, $0.164 per 1M output tokens** [11][13][20] |
| Nova Micro, APAC cross-region profile (`apac.amazon.nova-micro-v1:0`) | $0.037 / $0.148 [20] |
| For comparison: US regions | $0.035 / $0.14 [8][9][10][12] · EU: $0.04 / $0.16 [13][14] |
| Context window | 128K tokens [9] |
| One question | system prompt + 3 chunks + question ≈ 900 input tokens, ≤ 300 output tokens |
| Cost per question (Mumbai) | ≈ 900 × $0.041/1M + 300 × $0.164/1M ≈ **$0.00009** (about 11,000 questions per $1) |
| Repeated question | **$0** (answer cache) |
| Tax | AWS bills in USD; AWS India invoices add **GST** on top [20] |

The code computes the cost from the model id that was actually used (`PRICES_PER_1K`).
Output tokens cost 4× more than input tokens, so the output cap matters most.
**Check the Mumbai rows yourself** on the official pricing page [6]; the figures above come from the
reviews pasted on 2026-12-17. The Titan price in `embeddings.py` is still the US price ($0.02 per 1M).

**Four guards, same idea as embeddings:**
1. **Answer cache** (`index_store/answer_cache.json`): key = model + prompt version + question
   (case/spaces ignored) + the retrieved chunk ids. A changed prompt (`PROMPT_VERSION`), model or
   chunks gives a new key, so a stale answer is never reused.
2. **Skip the LLM when nothing is relevant:** if the best chunk scores below `MIN_SCORE`,
   the answer is "I don't know" with **no LLM call** (see 5.3).
3. **Short answers:** `maxTokens = 300`, `temperature = 0`. A cut answer is marked
   "[answer cut at the length limit]".
4. **Token budget:** `MAX_LLM_TOKENS_PER_RUN = 50_000` (about 50 questions), checked before the call.

### 5.1 Model id: in-region first, APAC profile as fallback

| Try | Model id | Where the request runs |
|---|---|---|
| 1st | `amazon.nova-micro-v1:0` | **in Mumbai only**, the data stays in India |
| 2nd (only if the 1st is refused) | `apac.amazon.nova-micro-v1:0` | APAC profile: Mumbai, Tokyo, Seoul, Singapore or Sydney [21][22] |

- Bedrock refuses a plain id where on-demand use needs an inference profile, with a
  `ValidationException`: "Invocation of model ID … with on-demand throughput isn't supported" [15][21].
  The code catches exactly that error, retries once with the `apac.` id, and remembers the working
  id for the rest of the run. **A refused call is not billed.** Any other error (e.g. access denied)
  is raised, not retried.
- **Do not use `us.amazon.nova-micro-v1:0` from Mumbai:** it routes to US regions (latency, and
  cross-region policy checks).
- **Strict data residency in India?** Set `LLM_MODEL_ID=amazon.nova-micro-v1:0`. Then only that id is
  used, with no fallback; if Bedrock refuses it, the call fails instead of leaving India.
- In other regions the fallback is the region's profile (`us.` / `eu.` / `apac.`).

### 5.2 Least-privilege IAM policy (Mumbai + APAC profile)

Converse is authorised by `bedrock:InvokeModel`. Replace `ACCOUNT_ID` with your 12-digit account id:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "TitanEmbeddingsMumbai",
      "Effect": "Allow",
      "Action": "bedrock:InvokeModel",
      "Resource": "arn:aws:bedrock:ap-south-1::foundation-model/amazon.titan-embed-text-v2:0"
    },
    {
      "Sid": "NovaMicroApacInferenceProfile",
      "Effect": "Allow",
      "Action": "bedrock:InvokeModel",
      "Resource": "arn:aws:bedrock:ap-south-1:ACCOUNT_ID:inference-profile/apac.amazon.nova-micro-v1:0"
    },
    {
      "Sid": "NovaMicroModelMumbaiAndProfileRegions",
      "Effect": "Allow",
      "Action": "bedrock:InvokeModel",
      "Resource": [
        "arn:aws:bedrock:ap-south-1::foundation-model/amazon.nova-micro-v1:0",
        "arn:aws:bedrock:ap-northeast-1::foundation-model/amazon.nova-micro-v1:0",
        "arn:aws:bedrock:ap-northeast-2::foundation-model/amazon.nova-micro-v1:0",
        "arn:aws:bedrock:ap-southeast-1::foundation-model/amazon.nova-micro-v1:0",
        "arn:aws:bedrock:ap-southeast-2::foundation-model/amazon.nova-micro-v1:0"
      ]
    }
  ]
}
```

- For **strict India-only** use, keep only the Titan statement and the `ap-south-1` Nova line, and
  drop the profile statement.
- The exact destination regions of the `apac.` profile are listed in the Bedrock console under
  *Cross-region inference*; match the list above to it.
- Before the first call, check in the Bedrock console (Mumbai) that **Titan Text Embeddings V2**
  and **Nova Micro** are available and enabled there.

### 5.3 `MIN_SCORE = 0.15` is a temporary floor

- Titan v2 vectors are unit length, so scores are cosines (in practice about 0 to 1 for text).
  The Titan Text Embeddings AWS AI Service Card says unrelated sentences score around **0.08** and
  near-identical sentences around **0.90** [23].
- 0.15 only removes obvious noise. In real RAG pipelines it is usually **too permissive** and lets
  weak chunks reach the LLM; expect to raise it to about **0.35–0.55** [1][23].
- **Phase 6 will set it from real data:** log the top score for questions the notes *do* answer and
  for questions they don't, and pick the value that separates them.

## 6. Checklist before the first real run

1. In the Bedrock console, **region Asia Pacific (Mumbai) `ap-south-1`**, enable **Titan Text
   Embeddings V2** and **Amazon Nova Micro**.
2. Run `aws configure` (region `ap-south-1`) with a user/role that has only the policy in 5.2.
3. Create an **AWS Budgets alert at $1** as a safety net.
4. Run `--estimate` first, then the real run, then a second run. The second run should print
   `AWS calls: 0` and a cost of $0, since chunks and queries are all cached.

## 7. Open points

- **Price not confirmed on the official pricing page.** The figure comes from AWS's launch blog [1]
  and two third-party trackers [2][3], since the Bedrock pricing page [6] did not show the Titan row
  in search. It lives in one constant, `PRICE_PER_1K_TOKENS`, so it is easy to update.
- **Not yet run against real AWS.** The Titan code is tested only with the fake client.
- **LLM answers cost more than embeddings** (≈ $0.00007 vs ≈ $0.0000004 per question), still tiny.
  Done in Phase 5 with Nova Micro + the four guards above.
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

8. CloudZero, *Amazon Bedrock pricing in 2026*:
   <https://www.cloudzero.com/blog/amazon-bedrock-pricing/>
9. Price Per Token, *Nova Micro 1.0 API pricing*:
   <https://pricepertoken.com/pricing-page/model/amazon-nova-micro-v1>
10. CloudRoute, *Amazon Nova pricing, every model tier*:
    <https://www.cloudroutehq.com/aws-ai/amazon-nova-pricing>
11. LLM Reference, *Nova Micro on AWS Bedrock*:
    <https://www.llmreference.com/model/nova-micro/aws-bedrock>

Sources 12–23 come from verification reviews pasted into the conversation on 2026-12-17;
they were not re-opened when this was written.

12. AWS Machine Learning Blog, *Prompting for the best price-performance*:
    <https://aws.amazon.com/blogs/machine-learning/prompting-for-the-best-price-performance/>
    and Developers Digest, *Nova Micro*: <https://www.developersdigest.tech/models/nova-micro>
13. Bifrost cost calculator, *Bedrock amazon.nova-micro-v1:0*:
    <https://www.getmaxim.ai/bifrost/llm-cost-calculator/provider/bedrock/model/amazon.nova-micro-v1-0>
14. Model Prices, *eu.amazon.nova-micro-v1:0*:
    <https://model-prices.com/providers/amazon-bedrock/eu.amazon.nova-micro-v1-0/>
15. AWS docs, *Supported Regions and models for inference profiles*:
    <https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles-support.html>
16. AWS docs, *Amazon Nova Micro model card*:
    <https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-nova-micro.html>
    and *What is Amazon Nova*: <https://docs.aws.amazon.com/nova/latest/userguide/what-is-nova.html>
17. Preloop, *Bedrock provider guide*:
    <https://github.com/preloop/preloop/blob/main/docs/guide/providers/bedrock.md>
18. AWS re:Post, *For Titan embedding model, which distance metric to use*:
    <https://repost.aws/questions/QUqExIWrn0SMO8mrtjSKfuFg/for-titan-embedding-model-which-distance-metric-to-use>
19. AWS samples, *Titan V2 Embeddings notebook*:
    <https://github.com/aws-samples/amazon-bedrock-samples/blob/main/embeddings/Titan-V2-Embeddings.ipynb>

20. Review pasted on 2026-12-17 (India): Bedrock pricing [6], Bifrost [13] and Developers Digest [12]
    for the ap-south-1 and `apac.` rates and the GST note.
21. AWS docs, *Increase throughput with cross-region inference*:
    <https://docs.aws.amazon.com/bedrock/latest/userguide/cross-region-inference.html>
22. AWS What's New (Feb 2025), *Amazon Nova understanding models in Europe and Asia Pacific*:
    <https://aws.amazon.com/about-aws/whats-new/2025/02/amazon-nova-understanding-models-europe-asia-pacific/>
23. AWS AI Service Card, *Amazon Titan Text Embeddings*:
    <https://docs.aws.amazon.com/ai/responsible-ai/titan-text-embeddings/overview.html>

Sources checked on 2026-12-17.
