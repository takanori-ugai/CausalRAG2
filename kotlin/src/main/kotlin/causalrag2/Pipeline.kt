package causalrag2

import com.fasterxml.jackson.annotation.JsonProperty
import java.nio.file.Path

data class ContextOptions(
    val maxPromptNodes: Int = 60,
    val maxPromptEdges: Int = 120,
    val maxNodeChars: Int = 240,
    val maxEdgeChars: Int = 200,
    val maxTextUnitChars: Int = 400,
    val includeCommunitySummary: Boolean = true,
    val includeTextUnits: Boolean = true,
    val globalTextUnits: Boolean = false,
    val textUnitsTopK: Int = 5,
    val textUnitMinScore: Double? = null,
    val textUnitMinTokenLength: Int? = null,
    val retrievedMode: RetrievedContextMode = RetrievedContextMode.RECALL,
    val retrievedMaxNodes: Int = 0,
    val retrievedMaxEdges: Int = 0,
    val retrievedMaxTextUnits: Int? = null,
    val retrievedMaxItems: Int = 0,
)

enum class RetrievedContextMode { RECALL, PRECISE }

enum class RerankMode { COUNTERFACTUAL, CAUSAL }

data class GenerationOptions(
    val model: String = DEFAULT_OPENAI_MODEL,
    val temperature: Double = 0.0,
    val rerankMode: RerankMode = RerankMode.COUNTERFACTUAL,
    val rerankMaxOutputTokens: Int = 512,
    val answerMaxOutputTokens: Int = 512,
    val preciseMaxItems: Int = 10,
    val counterfactualMaxItems: Int = 10,
    val draftMaxWords: Int = 80,
    val returnDraftAnswer: Boolean = true,
    val useDraftAnswer: Boolean = true,
    val forceRelationTextUnit: Boolean = true,
    val rerankPromptMaxTokens: Int = 0,
    val answerPromptMaxTokens: Int = 0,
    val answerContextMaxItems: Int = 0,
    val saveQueryMeta: Boolean = true,
)

data class QueryOptions(
    val seed: SeedOptions = SeedOptions(),
    val expansion: ExpansionOptions = ExpansionOptions(),
    val context: ContextOptions = ContextOptions(),
    val generation: GenerationOptions = GenerationOptions(),
)

data class QueryResult(
    val answer: String,
    @get:JsonProperty("retrieved_context") val retrievedContext: List<String>,
    val usage: TokenUsage,
    val meta: Map<String, Any>,
)

data class ContextItem(
    val type: String,
    @get:JsonProperty("original_id") val originalId: String,
    val content: String,
    val score: Double,
    @get:JsonProperty("edge_ids") val edgeIds: List<String> = emptyList(),
)

fun runSingle(
    example: Map<String, String>,
    graphRoot: Path,
    options: QueryOptions = QueryOptions(),
    client: LanguageModel = OpenAiLanguageModel(options.generation.model),
    embedding: EmbeddingModel = MiniLmEmbedding,
): QueryResult =
    CausalRAG2Pipeline(loadGraph(graphRoot), client, embedding)
        .run(example["gold_question"].orEmpty().ifEmpty { example["question"].orEmpty() }, options)

/** Reuses graph and node embeddings across queries against the same index. */
class CausalRAG2Pipeline(
    private val graph: GraphData,
    private val client: LanguageModel,
    private val embedding: EmbeddingModel = MiniLmEmbedding,
) {
    private val vectors by lazy {
        val encoded = embedding.encodeAll(graph.nodes.map(Node::embeddingText))
        require(encoded.size == graph.nodes.size) { "Expected one embedding per node" }
        graph.nodes
            .map(Node::key)
            .zip(encoded)
            .toMap()
    }

    fun run(
        question: String,
        options: QueryOptions = QueryOptions(),
    ): QueryResult {
        val seeds = chooseSeeds(graph, question, embedding, vectors, options.seed, options.expansion)
        val subgraph = expandSubgraph(seeds.nodes, graph, seeds.nodeScores.mapValues { it.value.combined }, options.expansion)
        val contexts = buildContexts(graph, subgraph, seeds, question, options)
        val generation = options.generation
        val counterfactual = generation.rerankMode == RerankMode.COUNTERFACTUAL
        val template = if (counterfactual) "ct_causal_rerank_prompt" else "causal_rerank_prompt"

        fun rerankPrompt(table: Map<String, ContextItem>): String =
            prompt(
                template,
                "query" to question,
                "context_table" to table.entries.joinToString("\n") { (id, item) -> "$id: ${item.content}" }.ifBlank { "(none)" },
                "max_precise_items" to generation.preciseMaxItems.positiveOr(table.size.coerceAtLeast(1)),
                "max_ct_precise_items" to generation.counterfactualMaxItems.positiveOr(table.size.coerceAtLeast(1)),
                "max_answer_words" to generation.draftMaxWords.positiveOr(80),
            ) + if (generation.returnDraftAnswer) "" else "\n\nNote: Set p_answer to an empty string."

        val relationQuery = generation.forceRelationTextUnit && filteredWords(question, 3).any { it in relationWords }
        val relationEvidence =
            if (relationQuery) {
                contexts.textUnits.firstOrNull { item -> relationWords.any { it in normalize(item.content) } }
                    ?: contexts.textUnits.firstOrNull()
            } else {
                null
            }
        val rerankItems = contexts.rerank.toMutableList()
        var table = assignIds(rerankItems)
        var rerankInput = rerankPrompt(table)
        while (generation.rerankPromptMaxTokens > 0 && estimateTokens(rerankInput) > generation.rerankPromptMaxTokens) {
            val drop =
                rerankItems.indices
                    .filter { rerankItems[it].originalId !in seeds.summaries && rerankItems[it] != relationEvidence }
                    .minByOrNull { rerankItems[it].score } ?: -1
            if (drop < 0) break
            rerankItems.removeAt(drop)
            table = table.filterValues { it in rerankItems }
            rerankInput = rerankPrompt(table)
        }
        if (rerankItems.size != contexts.rerank.size) {
            table = assignIds(rerankItems)
            rerankInput = rerankPrompt(table)
        }
        val debug = mutableMapOf<String, Any>()
        var usage = TokenUsage()

        fun complete(
            stage: String,
            input: String,
            system: String,
            maxTokens: Int,
            promptBudget: Int,
        ): String {
            if (promptBudget > 0 && estimateTokens(input) > promptBudget) {
                debug["llm_${stage}_error"] = "Prompt exceeds its $promptBudget-token budget."
                return ""
            }
            val result =
                try {
                    client.complete(CompletionRequest(input, system, maxTokens, generation.temperature, generation = true))
                } catch (e: InterruptedException) {
                    Thread.currentThread().interrupt()
                    throw e
                } catch (e: Exception) {
                    debug["llm_${stage}_error"] = e.message ?: e.javaClass.simpleName
                    return ""
                }
            usage += result.usage ?: TokenUsage(
                estimateTokens(input),
                estimateTokens(result.text),
                estimated = true,
            )
            return result.text
        }
        val rerankOutput =
            complete(
                "define",
                rerankInput,
                "You are a careful analyst.",
                generation.rerankMaxOutputTokens,
                generation.rerankPromptMaxTokens,
            )
        val parsed = jsonObject(rerankOutput)
        var preciseIds = parsed.strings("precise").limited(generation.preciseMaxItems)
        val counterfactualIds = parsed.strings("ct_precise").limited(generation.counterfactualMaxItems)
        var precise = resolveIds(preciseIds, table, generation.preciseMaxItems).map(table::getValue)
        if (precise.isEmpty()) precise = table.values.toList().limited(generation.preciseMaxItems)

        if (relationQuery && precise.none { it.type == "text_unit" }) {
            val units =
                contexts.textUnits.mapNotNull { candidate ->
                    table.entries.firstOrNull { it.value == candidate }
                }
            val unit =
                units.firstOrNull { (_, item) -> relationWords.any { it in normalize(item.content) } }
                    ?: units.firstOrNull()
            if (unit != null) {
                precise = (listOf(unit.value) + precise).limited(generation.preciseMaxItems)
                preciseIds = (listOf(unit.key) + preciseIds.filter { it != unit.key }).limited(generation.preciseMaxItems)
                parsed.putArray("precise").also { ids -> preciseIds.forEach(ids::add) }
            }
        }

        val draft =
            parsed
                .string("p_answer")
                .trim()
                .takeIf { generation.returnDraftAnswer }
                .orEmpty()
        val answerItems = precise.limited(generation.answerContextMaxItems).toMutableList()

        fun answerPrompt(): String =
            prompt(
                "final_answer_prompt",
                "query" to question,
                "report_context" to answerItems.joinToString("\n") { "- ${it.content}" }.ifBlank { "(none)" },
                "draft_answer" to draft.takeIf { generation.useDraftAnswer }.orEmpty().ifBlank { "(none)" },
            )
        var answerInput = answerPrompt()
        while (generation.answerPromptMaxTokens > 0 && estimateTokens(answerInput) > generation.answerPromptMaxTokens &&
            answerItems.isNotEmpty()
        ) {
            answerItems.removeLast()
            answerInput = answerPrompt()
        }
        val answerOutput =
            complete(
                "answer",
                answerInput,
                "You are a helpful assistant.",
                generation.answerMaxOutputTokens,
                generation.answerPromptMaxTokens,
            )
        val selected = if (options.context.retrievedMode == RetrievedContextMode.PRECISE) precise else contexts.recall

        fun nodeDetails(key: String): Map<String, Any?> {
            val node = graph.nodeIndex.getValue(key)
            val score = seeds.nodeScores.getValue(key)
            return mapOf(
                "id" to key,
                "type" to node.type,
                "title" to node.title,
                "summary" to node.summary,
                "level" to node.level,
                "cosine" to roundedScore(score.cosine),
                "lexical" to roundedScore(score.lexical),
                "combined" to roundedScore(score.combined),
            )
        }

        val seedKeys = seeds.nodes.limited(options.expansion.maxNodes)
        val metadata =
            mutableMapOf<String, Any>(
                "seed_nodes" to seedKeys,
                "seed_edges" to seeds.edges,
                "seed_entities" to seedKeys.filter { graph.nodeIndex.getValue(it).type == "entity" }.map(::nodeDetails),
                "seed_communities" to seedKeys.filter { graph.nodeIndex.getValue(it).type == "community" }.map(::nodeDetails),
                "seed_text_unit_ids" to seeds.units,
                "seed_community_summary_keys" to seeds.summaries,
                "subgraph_nodes" to subgraph.nodes.size,
                "subgraph_edges" to subgraph.edges.size,
                "subgraph_nodes_detail" to graph.nodes.filter { it.key in subgraph.nodes }.map { nodeDetails(it.key) },
                "subgraph_edges_detail" to
                    subgraph.edges.map {
                        mapOf(
                            "id" to it.id,
                            "type" to it.type,
                            "source" to it.source,
                            "target" to it.target,
                            "source_title" to graph.nodeIndex.getValue(it.source).title,
                            "target_title" to graph.nodeIndex.getValue(it.target).title,
                            "description" to it.description,
                            "direction" to it.direction,
                        )
                    },
                "causal_llm_mode" to if (counterfactual) "ct" else "causal",
                "retrieved_context_mode" to
                    options.context.retrievedMode.name
                        .lowercase(),
                "causal_precise_ids" to preciseIds,
                "causal_p_answer" to draft,
            )
        metadata.putAll(debug)
        if (resolveIds(counterfactualIds, table, generation.counterfactualMaxItems).isNotEmpty()) {
            metadata["causal_ct_precise_ids"] =
                counterfactualIds
        }
        if (generation.saveQueryMeta) {
            metadata.putAll(
                mapOf(
                    "causal_llm_prompt" to rerankInput,
                    "causal_llm_response" to rerankOutput,
                    "causal_llm_json" to parsed,
                    "answer_llm_prompt" to answerInput,
                    "answer_llm_response" to answerOutput,
                    "short_id_map" to table,
                ),
            )
        }
        return QueryResult(answerOutput.trim().ifBlank { "Insufficient context." }, selected.map(ContextItem::content), usage, metadata)
    }
}

private fun Int.positiveOr(fallback: Int): Int = if (this > 0) this else fallback

private fun roundedScore(score: Double): Double = kotlin.math.round(score * 1_000_000) / 1_000_000

private val relationWords = setOf("spouse", "husband", "wife", "married", "partner")

private val shortIdPattern = Regex("""(?<![\p{L}\p{N}_])[CNTE][0-9]+(?![\p{L}\p{N}_])""")

private fun resolveIds(
    ids: List<String>,
    items: Map<String, ContextItem>,
    limit: Int,
): List<String> =
    ids
        .limited(limit)
        .mapNotNull { value ->
            val trimmed = value.trim()
            if (trimmed in items) trimmed else shortIdPattern.findAll(trimmed).map { it.value }.firstOrNull { it in items }
        }.distinct()

private fun assignIds(items: List<ContextItem>): Map<String, ContextItem> {
    val counters = mutableMapOf<String, Int>()
    return items.associateBy { item ->
        val prefix =
            when (item.type) {
                "community" -> "C"
                "node" -> "N"
                "text_unit" -> "T"
                else -> "E"
            }
        val count = counters.getOrDefault(prefix, 0) + 1
        counters[prefix] = count
        "$prefix$count"
    }
}

private fun trim(
    text: String,
    maxChars: Int,
): String {
    val clean = text.trim()
    if (maxChars <= 0 || clean.codePointCount(0, clean.length) <= maxChars) return clean
    return clean.substring(0, clean.offsetByCodePoints(0, maxChars)).trimEnd() + "..."
}

private fun snippet(
    text: String,
    question: String,
    maxChars: Int,
): String {
    if (maxChars <= 0) return text.trim()
    val normalized = StringBuilder()
    val starts = mutableListOf<Int>()
    val ends = mutableListOf<Int>()
    var offset = 0
    while (offset < text.length) {
        val end = offset + Character.charCount(text.codePointAt(offset))
        for (part in normalize(text.substring(offset, end))) {
            normalized.append(part)
            starts.add(offset)
            ends.add(end)
        }
        offset = end
    }
    val phrase = normalize(question)
    if (starts.isEmpty() || phrase.isEmpty()) return trim(text, maxChars)
    val tokens =
        filteredWords(question, 3)
            .ifEmpty { words(phrase) }
            .filter { it !in setOf("the", "and", "or") }
            .distinct()
            .sortedByDescending(String::length)
    val priority = setOf("spouse", "husband", "wife")
    val lastRelation =
        if (tokens.any { it in priority }) {
            (priority + "married").maxOf { normalized.lastIndexOf(it) }
        } else {
            -1
        }
    val position =
        sequenceOf(lastRelation, normalized.indexOf(phrase))
            .plus(tokens.asSequence().map { normalized.indexOf(it) })
            .firstOrNull { it >= 0 }
            ?: return trim(text, maxChars)
    val start = (position - maxChars / 3).coerceAtLeast(0)
    val end = start + minOf(maxChars, normalized.length - start)
    return trim(text.substring(starts[start], ends[end - 1]), maxChars)
}

private data class QueryContexts(
    val recall: List<ContextItem>,
    val rerank: List<ContextItem>,
    val textUnits: List<ContextItem>,
)

private fun buildContexts(
    graph: GraphData,
    subgraph: Subgraph,
    seeds: Seeds,
    question: String,
    options: QueryOptions,
): QueryContexts {
    val config = options.context
    val nodes = graph.nodes.filter { it.key in subgraph.nodes }
    val nodeItems =
        nodes
            .map { node ->
                val type = if (node.type == "community") "community" else "node"
                val summary = trim(node.summary, config.maxNodeChars)
                val title = node.title.ifBlank { node.key }
                val content =
                    if (summary.isNotBlank() &&
                        (type != "community" || config.includeCommunitySummary)
                    ) {
                        "$title. $summary"
                    } else {
                        title
                    }
                ContextItem(type, node.key, content, seeds.nodeScores.getValue(node.key).combined)
            }.sortedWith(compareByDescending<ContextItem> { it.originalId in seeds.summaries }.thenByDescending { it.score })
    val edgeItems =
        subgraph.edges
            .groupBy(Edge::baseId)
            .map { (id, edges) ->
                val edge = edges.firstOrNull { it.id == id } ?: edges.first()
                val source =
                    graph.nodeIndex
                        .getValue(edge.source)
                        .title
                        .ifBlank { edge.source }
                val target =
                    graph.nodeIndex
                        .getValue(edge.target)
                        .title
                        .ifBlank { edge.target }
                val desc = trim(edge.description, config.maxEdgeChars)
                val content = "$source -> $target (${edge.type})" + if (desc.isNotBlank()) ": $desc" else ""
                ContextItem("edge", id, content, seeds.edgeScores.getValue(id), edges.map(Edge::id))
            }.sortedByDescending(ContextItem::score)
    val units =
        if (config.globalTextUnits) {
            graph.textUnits.keys.toList()
        } else {
            (nodes.flatMap(Node::textUnitIds) + subgraph.edges.flatMap(Edge::textUnitIds) + seeds.units)
                .distinct()
                .ifEmpty { graph.textUnits.keys.toList() }
        }
    val minLength = (config.textUnitMinTokenLength ?: options.seed.textUnitMinTokenLength).let { if (it == 0) 3 else it }
    val minScore = config.textUnitMinScore ?: options.seed.textUnitMinScore
    val queryWords = filteredWords(question, minLength)
    val queryTokens = queryWords.toSet()
    val hits = units.associateWith { id -> filteredWords(graph.textUnits[id].orEmpty(), minLength).toSet() }
    val scored =
        hits
            .mapValues { (_, tokens) -> overlap(queryTokens, tokens) }
            .filterValues { it > 0.0 && it >= minScore }
            .entries
            .sortedWith(compareByDescending<Map.Entry<String, Double>> { it.value }.thenBy { it.key })
    val textItemsById = mutableMapOf<String, ContextItem>()

    fun textItems(limit: Int): List<ContextItem> {
        if (limit == 0) return emptyList()
        val selected =
            if (limit < 0) {
                scored
            } else {
                val matched = linkedSetOf<Map.Entry<String, Double>>()
                for (token in queryWords.sortedByDescending(String::length)) {
                    if (matched.size >= limit) break
                    scored.firstOrNull { it !in matched && token in hits.getValue(it.key) }?.let(matched::add)
                }
                (matched.toList() + scored.filterNot { it in matched }).take(limit)
            }
        return selected.map { (id, score) ->
            textItemsById.getOrPut(id) {
                ContextItem("text_unit", id, snippet(graph.textUnits.getValue(id), question, config.maxTextUnitChars), score)
            }
        }
    }

    val textLimit = if (config.includeTextUnits) config.textUnitsTopK else 0
    val recall =
        nodeItems.limited(config.retrievedMaxNodes).sortedBy { it.type } +
            edgeItems.limited(config.retrievedMaxEdges) + textItems(config.retrievedMaxTextUnits ?: textLimit)
    val rerankText = textItems(textLimit.coerceAtLeast(0))
    val rerank =
        nodeItems.limited(config.maxPromptNodes).sortedBy { it.type } +
            edgeItems.limited(config.maxPromptEdges) + rerankText
    val prioritized =
        rerank.sortedWith(
            compareBy<ContextItem> {
                when (it.type) {
                    "text_unit" -> 0
                    "edge" -> 2
                    else -> 1
                }
            }.thenByDescending(ContextItem::score),
        )
    val retrieved =
        if (config.retrievedMaxItems > 0) {
            recall
                .sortedByDescending(ContextItem::score)
                .take(config.retrievedMaxItems)
        } else {
            recall
        }
    return QueryContexts(retrieved, prioritized, rerankText)
}
