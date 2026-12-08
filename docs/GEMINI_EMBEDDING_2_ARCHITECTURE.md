# Multimodal embedding and decision pipeline

## Retrieval flow

1. Ingest caller-authorized video, audio, image, document, or text objects and retain stable source IDs and access metadata.
2. Split long video into scene-aware windows with start/end offsets. A 15-second window is a tunable policy, not a model requirement; preserve overlap and source timestamps.
3. Embed each text or media window with `gemini-embedding-2` using the official API and record model ID, dimensions, source hash, timestamp interval, and embedding date.
4. Store vectors in a vector database for scale or in the included SQLite index for small local corpora. Re-embed deliberately when model/version/normalization changes.
5. Retrieve nearest candidates, apply metadata filters, then select the relevant timestamp interval for playback or clipping.

Google's model documentation describes a shared multimodal embedding space for text, image, audio, video, and documents and output dimensions up to 3,072. Check current API support, limits, prices, and version behavior in the [official model docs](https://docs.cloud.google.com/gemini/platform/models/gemini/embedding-2) and [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing/).

## Optional decision tier

Use `gemini-decision-1` through the [Gemini Decisions API](https://blog.google/innovation-and-ai/technology/developers-tools/gemini-decisions-api/) only when the task is a closed set of candidates or labels. The API supports yes/no (`noul`), multiple choice (`choice`), and ordered score (`score`) decisions. Treat its output as a model decision, not a proof: define thresholds, log evidence IDs, and fail closed for missing/ambiguous inputs. Verify current price and modality support before use.

## Three-tier pattern

1. **Recall:** vector retrieval produces a bounded candidate set.
2. **Decision:** a deterministic rule or closed-set decision model tags, ranks, or deduplicates candidates.
3. **Action:** only validated metadata and explicit policy permit clip creation, indexing, or downstream delivery.

Never store secrets or access-controlled source content in an index intended for public distribution. Keep source authorization and deletion propagation with the corpus owner.
