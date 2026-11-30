# CausalRAG2 for Kotlin/JVM

The Kotlin port builds a hierarchical graph with Leiden and LLM-verified causal
gates. It retrieves evidence by seeding entities, communities, edges, and text
units, expanding the subgraph, and reranking context before generating the
answer. The prompt templates come from the Python implementation.

The Gradle project and injectable embedding interface follow the structure of the
[CausalRAG Kotlin port](https://github.com/takanori-ugai/CausalRAG/tree/main/kotlin).

## Run

Use JDK 21 and the included Gradle wrapper. The LangChain4j OpenAI client reads
`OPENAI_API_KEY` and optional `OPENAI_BASE_URL` from the environment or a
`.env` file in the current or parent directory. The default model is
`gpt-6-luna`.

```bash
cd kotlin
./gradlew test
./gradlew installDist

cli=./build/install/causalrag2/bin/causalrag2
"$cli" index ../data/holisqa/computer_science/all_abstracts.txt ../runs/kotlin-graph
"$cli" query ../runs/kotlin-graph "What evidence do the articles give about model performance?"
```

For a small example, pass a passage directly to `index`.

```bash
"$cli" index 'Aspirin reduces inflammation. Inflammation can cause pain.' ../runs/kotlin-demo
"$cli" query ../runs/kotlin-demo 'How can aspirin reduce pain?' --precise
```

Indexing accepts raw text, a text file, a directory of `.txt` files, or a JSONL
file with a `text`, `context_text`, or `abstract` field. Use `--extractive-reports`
to generate summaries locally and `--no-causal` to skip causal-gate verification.
The query command emits JSON containing the answer, retrieved context, usage,
and retrieval metadata. See `"$cli" --help` for all CLI flags.

## Kotlin API

```kotlin
import causalrag2.*
import java.nio.file.Path

val root = buildGraph(
    listOf(
        "Aspirin reduces inflammation.",
        "Inflammation can cause pain.",
    ),
    Path.of("runs/kotlin-demo"),
)

val result = runSingle(mapOf("question" to "How can aspirin reduce pain?"), root)
println(result.answer)
println(result.retrievedContext)
```

Use `IndexOptions` and `QueryOptions` to configure graph construction and retrieval.
Both entry points accept a custom `LanguageModel` and `EmbeddingModel`. A
`CausalRAG2Pipeline(loadGraph(root), client)` instance reuses the graph and node
embeddings across queries.

## Python interoperability

Both implementations read and write the Parquet tables under `output/` and
`output_causal/`. Kotlin uses JVM Leiden and LangChain4j's local, non-quantized
`all-MiniLM-L6-v2` through ONNX Runtime. MiniLM is the default for both entity
canonicalization and search. Existing graphs can be queried directly. Rebuild
a graph from source to apply MiniLM to its entity canonicalization.

The model is bundled with the distribution. Like Python's sentence-transformers
configuration, Kotlin truncates embedding inputs on the right at 256 WordPiece
tokens, including the two special tokens. The inference runtimes can produce
small numerical differences near ranking ties. Supply a custom
`EmbeddingModel` to override the default.
Pass `embedding = null` to `buildGraph` to use TF-IDF, or use
`HashingEmbedding()` for the lightweight search backend.

Kotlin stores extraction responses in `causalrag2_cache/extraction/` and keeps
query embeddings in memory for the lifetime of a pipeline instance. The tests
use a deterministic language model and run without an API key. HolisQA dataset
generation uses the repository's Python scripts.

### Graph construction parity

| Stage | Kotlin behavior compared with Python |
| --- | --- |
| Input and chunking | Uses the same field priority for JSONL, whitespace splitting, and overlap measured in Unicode code points. Plain-text input skips malformed UTF-8 bytes. |
| Entity and relationship extraction | Uses the shared GraphRAG prompt and tuple delimiters. Both indexers leave the sampling temperature unspecified. Kotlin retries transient indexing errors through LangChain4j. |
| Entity canonicalization | Matches Python's ASCII name normalization, first surface form per normalized key, fuzzy matching, semantic merge order, description selection, and evidence ordering. Kotlin uses local MiniLM by default. Python uses MiniLM when sentence-transformers is installed and can fall back to TF-IDF. |
| Hierarchy and reports | The JVM Leiden implementation uses weighted modularity and recursive partitioning. Python selects its Leiden implementation or NetworkX, so cluster boundaries and IDs can vary. Both generate reports from the finest level upward so parents can include child titles. |
| Causal gates | Both check unordered peers, prune children of each module and its accepted peers before checking the next level, and store accepted gates symmetrically. |
| Persistence | Both write the same Parquet table and column structure. Kotlin's extraction cache is keyed by the full rendered prompt and model, so changing entity types invalidates affected entries. Python's cache is keyed by passage and model. |

### Retrieval parity

| Stage | Python and Kotlin behavior |
| --- | --- |
| Seed selection | Both combine embedding and lexical scores, apply MMR to node seeds, and add seeds from community summaries, source text units and edges. When a node has equal support from several text units, the ranked text-unit order decides which unit is recorded. |
| Expansion | Both support fixed hops and gain-based stopping, direction switches, causal gates, per-node fanout, hop decay and edge weights. A positive node limit caps the subgraph. A nonpositive limit allows expansion without a node cap. |
| Context assembly | Both use Parquet graph order to break score ties, group forward and reverse copies of relationship and hierarchy edges, and use query-centered text excerpts with Unicode code-point limits. |
| Reranking | Both render one item per line, protect summary seeds under the prompt budget, remove the lowest-scoring unprotected items, and assign short IDs after trimming. Both accept short IDs embedded in text and use the ranked context when the model returns no valid IDs. Relation-specific evidence is selected from the items that survived trimming. |
| Answer generation | Both can return either recall context or reranked context. The final prompt uses the reranked evidence, optionally includes the draft answer, and trims evidence to the answer prompt budget. |

Kotlin accepts custom embedding models, including the hashing scheme used by
Python's search fallback. Kotlin uses JTokkit with `cl100k_base` for
prompt budgets and for estimating usage when the API omits it. Python uses the
same encoding when tiktoken is installed. Kotlin tokenizes special-token
spellings in the input as ordinary text. API-reported usage takes precedence.
