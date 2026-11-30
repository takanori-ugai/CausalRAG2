package causalrag2

import kotlin.math.pow

data class SeedOptions(
    val topK: Int = 6,
    val mixNodes: Boolean = true,
    val entities: Int = 3,
    val communities: Int = 3,
    val mmrLambda: Double = 0.7,
    val lexicalAlpha: Double = 0.7,
    val edgeTopK: Int = 8,
    val edgeMinScore: Double = 0.0,
    val edgeLexicalAlpha: Double = 0.7,
    val edgeMinTokenLength: Int = 3,
    val textUnitTopK: Int = 6,
    val textUnitMaxNodes: Int = 8,
    val textUnitMinScore: Double = 0.2,
    val textUnitMinTokenLength: Int = 3,
    val summaryTopK: Int = 4,
    val summaryMinScore: Double = 0.35,
)

enum class HopMode { FIXED, GAIN }

data class ExpansionOptions(
    val hopMode: HopMode = HopMode.FIXED,
    val maxHops: Int = 5,
    val gainMinDelta: Double = 0.02,
    val gainMinScore: Double = 0.0,
    val gainPatience: Int = 2,
    val enableCausal: Boolean = true,
    val enableUpward: Boolean = true,
    val enableDownward: Boolean = true,
    val maxFanoutPerNode: Int = 5,
    val maxNodes: Int = 200,
    val hopDecay: Double = 0.7,
    val causalWeight: Double = 1.2,
    val structuralWeight: Double = 1.0,
    val membershipWeight: Double = 1.0,
    val relationshipWeight: Double = 0.8,
) {
    internal fun allows(edge: Edge): Boolean =
        (enableCausal || edge.type != "causal") &&
            (enableUpward || edge.direction != "up") && (enableDownward || edge.direction != "down")

    internal fun weight(edge: Edge): Double =
        when (edge.type) {
            "causal" -> causalWeight
            "structural" -> structuralWeight
            "membership" -> membershipWeight
            "relationship" -> relationshipWeight
            else -> 1.0
        }
}

data class Subgraph(
    val nodes: Set<String>,
    val edges: List<Edge>,
)

fun expandSubgraph(
    seedKeys: List<String>,
    graph: GraphData,
    nodeScores: Map<String, Double>,
    options: ExpansionOptions = ExpansionOptions(),
): Subgraph {
    var frontier = seedKeys.distinct().limited(options.maxNodes)
    val nodes = frontier.toMutableSet()
    var lowGainCount = 0
    for (hop in 1..options.maxHops) {
        if (frontier.isEmpty()) break
        val candidates = mutableMapOf<String, Double>()
        val decay = options.hopDecay.pow(hop)
        for (source in frontier) {
            graph.adjacency[source]
                .orEmpty()
                .asSequence()
                .filter { options.allows(it) && it.target !in nodes }
                .map { it.target to (nodeScores.getOrDefault(it.target, 0.0) * decay * options.weight(it)) }
                .filter { options.gainMinScore <= 0.0 || it.second >= options.gainMinScore }
                .sortedByDescending { it.second }
                .take(options.maxFanoutPerNode.coerceAtLeast(0))
                .forEach { (key, gain) -> candidates.merge(key, gain, ::maxOf) }
        }
        val capacity = if (options.maxNodes > 0) options.maxNodes - nodes.size else candidates.size
        val selected = candidates.entries.sortedByDescending { it.value }.take(capacity)
        if (selected.isEmpty()) break
        frontier = selected.map { it.key }
        nodes.addAll(frontier)
        if (options.hopMode == HopMode.GAIN) {
            lowGainCount = if (selected.map { it.value }.average() < options.gainMinDelta) lowGainCount + 1 else 0
            if (lowGainCount >= options.gainPatience) break
        }
    }
    return Subgraph(nodes, graph.edges.filter { it.source in nodes && it.target in nodes && options.allows(it) })
}

internal data class NodeScore(
    val cosine: Double,
    val lexical: Double,
    val combined: Double,
)

internal data class Seeds(
    val nodes: List<String>,
    val edges: List<String>,
    val units: List<String>,
    val summaries: List<String>,
    val nodeScores: Map<String, NodeScore>,
    val edgeScores: Map<String, Double>,
)

private val stopTokens =
    (
        "definition define what which who whom whose where when why how can could would " +
            "should certain affect effect with about from into that this these those"
    ).split(' ').toSet()

internal fun filteredWords(
    text: String,
    minimum: Int,
): List<String> = words(normalize(text)).filter { it.length >= minimum && it !in stopTokens }

internal fun overlap(
    query: Set<String>,
    text: Iterable<String>,
): Double = if (query.isEmpty()) 0.0 else query.intersect(text.toSet()).size.toDouble() / query.size

internal fun <T> List<T>.limited(limit: Int): List<T> = if (limit > 0) take(limit) else this

internal fun Node.embeddingText(): String = if (summary.isBlank()) title else "$title. $summary"

internal fun chooseSeeds(
    graph: GraphData,
    query: String,
    embedder: EmbeddingModel,
    vectors: Map<String, DoubleArray>,
    seeds: SeedOptions,
    expansion: ExpansionOptions = ExpansionOptions(),
): Seeds {
    val queryVector = embedder.encode(query)
    val normalized = normalize(query)
    val queryWords = words(normalized).toSet()
    val alpha = seeds.lexicalAlpha.coerceIn(0.0, 1.0)
    val nodeScores =
        graph.nodes.associate { node ->
            var lexical = overlap(queryWords, words(normalize("${node.title} ${node.summary}")))
            val title = normalize(node.title)
            if (queryWords.isNotEmpty() && title.isNotEmpty() && title in normalized) lexical += 0.5
            val cosine = cosine(queryVector, vectors.getValue(node.key))
            node.key to NodeScore(cosine, lexical, alpha * cosine + (1.0 - alpha) * lexical)
        }

    fun combined(key: String) = nodeScores.getValue(key).combined

    fun mmr(
        nodes: List<Node>,
        limit: Int,
    ): List<String> {
        val remaining = nodes.mapTo(linkedSetOf(), Node::key)
        val chosen = mutableListOf<String>()
        repeat(minOf(limit.coerceAtLeast(0), remaining.size)) {
            val best =
                remaining.maxBy { key ->
                    if (chosen.isEmpty()) {
                        combined(key)
                    } else {
                        seeds.mmrLambda * combined(key) - (1 - seeds.mmrLambda) *
                            chosen.maxOf { cosine(vectors.getValue(it), vectors.getValue(key)) }
                    }
                }
            remaining.remove(best)
            chosen.add(best)
        }
        return chosen
    }

    val chosen =
        if (seeds.mixNodes) {
            mmr(graph.nodes.filter { it.type == "entity" }, seeds.entities) +
                mmr(graph.nodes.filter { it.type == "community" }, seeds.communities)
        } else {
            mmr(graph.nodes, maxOf(1, seeds.topK))
        }
    val nodeSeeds =
        chosen.ifEmpty {
            nodeScores.entries
                .sortedByDescending { it.value.combined }
                .take(maxOf(1, seeds.topK))
                .map { it.key }
        }
    val summaries =
        graph.nodes
            .filter {
                it.type == "community" && it.summary.isNotBlank() && nodeScores.getValue(it.key).cosine >= seeds.summaryMinScore
            }.sortedWith(compareByDescending<Node> { nodeScores.getValue(it.key).cosine }.thenBy(Node::key))
            .limited(seeds.summaryTopK)
            .map(Node::key)

    val unitQuery = filteredWords(query, seeds.textUnitMinTokenLength).toSet()
    val unitScores =
        graph.textUnits
            .mapValues { (_, text) -> overlap(unitQuery, filteredWords(text, seeds.textUnitMinTokenLength)) }
            .filterValues { it > 0 && it >= seeds.textUnitMinScore }
            .entries
            .sortedWith(compareByDescending<Map.Entry<String, Double>> { it.value }.thenBy { it.key })
            .limited(seeds.textUnitTopK)
            .associate { it.toPair() }
    val unitNodes = mutableMapOf<String, MutableSet<String>>()

    fun associate(
        unit: String,
        node: String,
    ) {
        if (unit.isNotEmpty() && unit in unitScores) unitNodes.getOrPut(unit, ::linkedSetOf).add(node)
    }
    for (node in graph.nodes) for (unit in node.textUnitIds) associate(unit, node.key)
    for (edge in graph.edges) {
        for (unit in edge.textUnitIds) {
            associate(unit, edge.source)
            associate(unit, edge.target)
        }
    }
    val unitSeeds =
        unitScores.keys
            .flatMap { unit -> unitNodes[unit].orEmpty().map { it to unit } }
            .sortedWith(
                compareByDescending<Pair<String, String>> { unitScores.getValue(it.second) }
                    .thenByDescending { combined(it.first) }
                    .thenBy { it.first },
            ).distinctBy { it.first }
            .limited(seeds.textUnitMaxNodes)

    val edgeQuery = filteredWords(query, seeds.edgeMinTokenLength).toSet()
    val edgeAlpha = seeds.edgeLexicalAlpha.coerceIn(0.0, 1.0)
    val representatives =
        graph.edges.groupBy(Edge::baseId).mapValues { (id, edges) ->
            edges.firstOrNull { it.id == id } ?: edges.first()
        }
    val edgeScores =
        representatives.mapValues { (_, edge) ->
            val titleA =
                graph.nodeIndex
                    .getValue(edge.source)
                    .title
                    .ifEmpty { edge.source }
            val titleB =
                graph.nodeIndex
                    .getValue(edge.target)
                    .title
                    .ifEmpty { edge.target }
            val lexical = overlap(edgeQuery, filteredWords("$titleA $titleB ${edge.description}", seeds.edgeMinTokenLength))
            edgeAlpha * (combined(edge.source) + combined(edge.target)) / 2 + (1 - edgeAlpha) * lexical
        }
    val eligible = graph.edges.filter(expansion::allows).groupBy(Edge::baseId)
    val edgeSeeds =
        edgeScores.entries
            .filter { it.value >= seeds.edgeMinScore && it.key in eligible }
            .sortedWith(compareByDescending<Map.Entry<String, Double>> { it.value }.thenBy { it.key })
            .take(seeds.edgeTopK.coerceAtLeast(0))
            .map { it.key }
    val edgeNodes = edgeSeeds.flatMap { key -> representatives.getValue(key).let { listOf(it.source, it.target) } }
    return Seeds(
        (nodeSeeds + summaries + unitSeeds.map { it.first } + edgeNodes).distinct(),
        edgeSeeds,
        unitSeeds.map { it.second }.distinct(),
        summaries,
        nodeScores,
        edgeScores,
    )
}
