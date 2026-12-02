package causalrag2

import nl.cwts.networkanalysis.Clustering
import nl.cwts.networkanalysis.LeidenAlgorithm
import nl.cwts.networkanalysis.Network
import nl.cwts.util.LargeDoubleArray
import nl.cwts.util.LargeIntArray
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.HexFormat
import java.util.Random
import java.util.concurrent.Callable
import java.util.concurrent.ExecutorService
import java.util.concurrent.atomic.AtomicInteger

data class IndexOptions(
    val model: String = DEFAULT_OPENAI_MODEL,
    val chunkSize: Int = 1200,
    val chunkOverlap: Int = 150,
    val entityTypes: String = "concept,entity,event,method,finding,organization,person,location",
    val maxClusterSize: Int = 10,
    val maxLevels: Int = 4,
    val fuzzyThreshold: Double = 0.92,
    val embeddingThreshold: Double = 0.93,
    val llmReports: Boolean = true,
    val buildCausal: Boolean = true,
    val maxWorkers: Int = 8,
    val cache: Boolean = true,
) {
    init {
        require(chunkSize > 0 && chunkOverlap in 0 until chunkSize) { "Chunk overlap must be smaller than the positive chunk size" }
        require(maxClusterSize > 0 && maxLevels >= 0 && maxWorkers > 0)
        require(fuzzyThreshold in 0.0..1.0 && embeddingThreshold in 0.0..1.0)
    }
}

/** Builds a graph from passages, raw text, a text/JSONL path, or a directory of text files. */
fun buildGraph(
    source: Any,
    outRoot: Path,
    options: IndexOptions = IndexOptions(),
    client: LanguageModel = OpenAiLanguageModel(options.model),
    embedding: EmbeddingModel? = MiniLmEmbedding,
    log: (String) -> Unit = ::println,
): Path {
    val documents = readDocuments(source)
    val chunks = documents.flatMap { chunkText(it, options.chunkSize, options.chunkOverlap) }
    require(chunks.isNotEmpty()) { "No usable text found" }
    val units = chunks.mapIndexed { index, text -> index.toString() to text }.toMap()
    log("[index] ${documents.size} document(s) -> ${chunks.size} chunk(s)")
    java.util.concurrent.Executors.newFixedThreadPool(options.maxWorkers).use { pool ->
        val extracted =
            pool.mapUntilFailure(units.entries.toList(), options.maxWorkers) { (id, text) ->
                val input =
                    prompt(
                        "ie_extraction_prompt",
                        "input_text" to text,
                        "entity_types" to options.entityTypes,
                        "tuple_delimiter" to "<|>",
                        "record_delimiter" to "##",
                        "completion_delimiter" to "<|COMPLETE|>",
                    )
                val response =
                    if (options.cache) {
                        cachedExtraction(outRoot, options.model, input, client)
                    } else {
                        client.complete(CompletionRequest(input, temperature = null)).text
                    }
                val extraction = parseExtraction(response, id)
                check(isExtraction(response, extraction.first)) { "Invalid extraction for chunk $id" }
                extraction
            }
        val mentions = extracted.flatMap { it.first }
        val rawRelationships = extracted.flatMap { it.second }
        val (entities, ids) = canonicalize(mentions, options, embedding)
        check(entities.isNotEmpty()) { "Extraction produced no entities" }
        val relationships =
            rawRelationships
                .mapNotNull { (sourceName, targetName, description, unit) ->
                    val source = ids[nameKey(sourceName)] ?: return@mapNotNull null
                    val target = ids[nameKey(targetName)] ?: return@mapNotNull null
                    if (source == target) null else Relationship("", source, target, description, unit)
                }.mapIndexed { index, relation -> relation.copy(id = index.toString()) }
        val communities = hierarchy(entities, relationships, options)
        log("[index] ${entities.size} entities, ${relationships.size} relationships, ${communities.size} communities")
        makeReports(communities, entities, relationships, options, client, pool)
        val gates = if (options.buildCausal) buildGates(communities, client, pool) else emptyMap()
        writeTables(
            outRoot,
            entities.values,
            relationships.map {
                it.copy(source = entities.getValue(it.source).title, target = entities.getValue(it.target).title)
            },
            units,
            communities,
            gates,
        )
        log("[index] $outRoot (${gates.values.sumOf { it.size } / 2} causal gates)")
    }
    return outRoot
}

private fun readDocuments(source: Any): List<String> =
    when (source) {
        is List<*> -> {
            source.map { it.toString() }.filter(String::isNotBlank)
        }

        is Path -> {
            when {
                Files.isDirectory(source) -> {
                    Files.list(source).use { files ->
                        files
                            .filter { Files.isRegularFile(it) && it.toString().endsWith(".txt") }
                            .sorted()
                            .map(::readTextIgnoringInvalidUtf8)
                            .filter(String::isNotBlank)
                            .toList()
                    }
                }

                source.toString().endsWith(".jsonl") -> {
                    Files.newBufferedReader(source).useLines { lines ->
                        lines
                            .mapNotNull { line ->
                                parseJsonObject(line)
                            }.map { row ->
                                listOf("text", "context_text", "abstract")
                                    .firstNotNullOfOrNull { field ->
                                        row
                                            .get(field)
                                            ?.takeUnless {
                                                it.isNull || (it.isBoolean && !it.booleanValue()) ||
                                                    (it.isNumber && it.decimalValue().signum() == 0) ||
                                                    ((it.isArray || it.isObject) && it.isEmpty)
                                            }?.let { value ->
                                                when {
                                                    value.isArray || value.isObject -> value.toString()
                                                    value.isBoolean -> "True"
                                                    else -> row.string(field)
                                                }.takeIf(String::isNotEmpty)
                                            }
                                    }.orEmpty()
                            }.filter(String::isNotBlank)
                            .toList()
                    }
                }

                else -> {
                    listOf(readTextIgnoringInvalidUtf8(source))
                }
            }
        }

        is String -> {
            val path = runCatching { Path.of(source) }.getOrNull()
            if (path != null && source.isNotBlank() && Files.exists(path)) readDocuments(path) else listOf(source)
        }

        else -> {
            error("Expected passages, text, or a filesystem path")
        }
    }

private fun readTextIgnoringInvalidUtf8(path: Path): String =
    Charsets.UTF_8
        .newDecoder()
        .onMalformedInput(java.nio.charset.CodingErrorAction.IGNORE)
        .decode(java.nio.ByteBuffer.wrap(Files.readAllBytes(path)))
        .toString()

private fun String.characterCount(): Int = codePointCount(0, length)

private fun String.takeCharacters(count: Int): String = substring(0, offsetByCodePoints(0, minOf(count, characterCount())))

private fun chunkText(
    text: String,
    size: Int,
    overlap: Int,
): List<String> =
    buildList {
        var current = mutableListOf<String>()
        var length = 0
        for (word in Regex("""(?U)\S+""").findAll(text).map { it.value }) {
            current.add(word)
            length += word.characterCount() + 1
            if (length >= size) {
                add(current.joinToString(" "))
                length = 0
                val tail =
                    current.asReversed().takeWhile {
                        if (length >= overlap) {
                            false
                        } else {
                            length += it.characterCount() + 1
                            true
                        }
                    }
                current = tail.asReversed().toMutableList()
            }
        }
        if (current.isNotEmpty()) add(current.joinToString(" "))
    }

private fun cachedExtraction(
    root: Path,
    model: String,
    input: String,
    client: LanguageModel,
): String {
    val hash = HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest("$model\n$input".toByteArray()))
    val directory = Files.createDirectories(root.resolve("causalrag2_cache/extraction"))
    val path = directory.resolve("$hash.txt")
    if (Files.isRegularFile(path)) {
        val cached =
            try {
                Files.readString(path)
            } catch (_: java.nio.file.NoSuchFileException) {
                ""
            }
        if (isExtraction(cached)) return cached
    }
    val response = client.complete(CompletionRequest(input, temperature = null)).text
    if (!isExtraction(response)) return response
    val temp = Files.createTempFile(directory, "extract-", ".tmp")
    try {
        Files.writeString(temp, response)
        Files.move(temp, path, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
    } finally {
        Files.deleteIfExists(temp)
    }
    return response
}

private fun isExtraction(
    text: String,
    mentions: List<Mention> = parseExtraction(text, "").first,
): Boolean = text.trim() == "<|COMPLETE|>" || mentions.any { nameKey(it.name).isNotEmpty() }

private data class Mention(
    val name: String,
    val description: String,
    val unit: String,
)

private data class RawRelationship(
    val source: String,
    val target: String,
    val description: String,
    val unit: String,
)

private fun parseExtraction(
    text: String,
    unit: String,
): Pair<List<Mention>, List<RawRelationship>> {
    val mentions = mutableListOf<Mention>()
    val relationships = mutableListOf<RawRelationship>()
    for (raw in text.replace("<|COMPLETE|>", "").split("##")) {
        val start = raw.indexOf('(')
        val end = raw.lastIndexOf(')')
        val record = if (start >= 0 && end > start) raw.substring(start + 1, end) else raw
        val fields = record.split("<|>").map { it.trim().trim('"').trim() }
        if (fields.size < 4 || fields[1].isBlank()) continue
        when (fields[0].lowercase()) {
            "entity" -> {
                mentions.add(Mention(fields[1], fields[3], unit))
            }

            "relationship" -> {
                if (fields[2].isNotBlank()) {
                    mentions.add(Mention(fields[1], "", unit))
                    mentions.add(Mention(fields[2], "", unit))
                    relationships.add(RawRelationship(fields[1], fields[2], fields[3].ifBlank { "related" }, unit))
                }
            }
        }
    }
    return mentions to relationships
}

private fun nameKey(name: String) = words(name.lowercase()).joinToString(" ")

private class UnionFind(
    size: Int,
) {
    private val parents = IntArray(size) { it }

    fun root(index: Int): Int {
        var node = index
        while (node != parents[node]) {
            parents[node] = parents[parents[node]]
            node = parents[node]
        }
        return node
    }

    fun merge(
        a: Int,
        b: Int,
    ) {
        parents[root(b)] = root(a)
    }
}

private fun matchingCharacters(
    a: String,
    b: String,
): Int {
    // SequenceMatcher anchors on non-popular characters, then extends each match.
    val positions = b.indices.groupBy { b[it] }.filterValues { b.length < 200 || it.size <= b.length / 100 + 1 }

    data class Region(
        val aStart: Int,
        val aEnd: Int,
        val bStart: Int,
        val bEnd: Int,
    )
    val pending = ArrayDeque(listOf(Region(0, a.length, 0, b.length)))
    var total = 0
    while (pending.isNotEmpty()) {
        val (aStart, aEnd, bStart, bEnd) = pending.removeLast()
        var left = aStart
        var right = bStart
        var best = 0
        var previous = emptyMap<Int, Int>()
        for (i in aStart until aEnd) {
            val current = mutableMapOf<Int, Int>()
            for (j in positions[a[i]].orEmpty()) {
                if (j < bStart) continue
                if (j >= bEnd) break
                val length = previous.getOrDefault(j - 1, 0) + 1
                current[j] = length
                if (length > best) {
                    left = i - length + 1
                    right = j - length + 1
                    best = length
                }
            }
            previous = current
        }
        while (left > aStart && right > bStart && a[left - 1] == b[right - 1]) {
            left--
            right--
            best++
        }
        while (left + best < aEnd && right + best < bEnd && a[left + best] == b[right + best]) best++
        if (best == 0) continue
        total += best
        if (aStart < left && bStart < right) pending.add(Region(aStart, left, bStart, right))
        if (left + best < aEnd && right + best < bEnd) pending.add(Region(left + best, aEnd, right + best, bEnd))
    }
    return total
}

private fun canonicalize(
    mentions: List<Mention>,
    options: IndexOptions,
    embedding: EmbeddingModel?,
): Pair<Map<String, Entity>, Map<String, String>> {
    val groups =
        mentions.groupBy { nameKey(it.name) }.filterKeys(String::isNotEmpty).mapValues { (_, values) ->
            values.first().copy(
                description = values.maxBy { it.description.characterCount() }.description,
            ) to values.map(Mention::unit).distinct()
        }
    val keys = groups.keys.toList()
    val union = UnionFind(keys.size)
    for (bucket in keys.indices.groupBy { keys[it].take(2) }.values) {
        for ((offset, i) in bucket.withIndex()) {
            for (j in bucket.drop(offset + 1)) {
                val a = keys[i]
                val b = keys[j]
                if (kotlin.math.abs(a.length - b.length) <= 8 &&
                    2.0 * matchingCharacters(a, b) / (a.length + b.length) >= options.fuzzyThreshold
                ) {
                    union.merge(i, j)
                }
            }
        }
    }

    fun groupsByRoot() = keys.indices.groupBy(union::root).values

    fun longestName(indices: List<Int>) = indices.map { groups.getValue(keys[it]).first.name }.maxBy { it.characterCount() }
    val surfaceGroups = groupsByRoot().toList()
    var finalGroups = surfaceGroups
    if (options.embeddingThreshold < 1.0 && surfaceGroups.size > 1) {
        val titles = surfaceGroups.map(::longestName)
        val similarity =
            try {
                if (embedding == null) {
                    tfIdfSimilarity(titles)
                } else {
                    val vectors = embedding.encodeAll(titles)
                    require(vectors.size == titles.size && vectors.all { it.size == vectors.first().size })

                    fun compare(
                        i: Int,
                        j: Int,
                    ) = cosine(vectors[i], vectors[j])
                    ::compare
                }
            } catch (e: InterruptedException) {
                Thread.currentThread().interrupt()
                throw e
            } catch (_: Exception) {
                null
            }
        if (similarity != null) {
            val semantic = UnionFind(surfaceGroups.size)
            for (i in titles.indices) {
                for (j in i + 1 until titles.size) {
                    if (similarity(i, j) >= options.embeddingThreshold) semantic.merge(i, j)
                }
            }
            finalGroups =
                surfaceGroups.indices.groupBy(semantic::root).values.map { indices ->
                    indices.flatMap(surfaceGroups::get)
                }
        }
    }
    val ids = mutableMapOf<String, String>()
    val entities =
        finalGroups
            .mapIndexed { index, group ->
                val id = index.toString()
                group.forEach { ids[keys[it]] = id }
                val members = group.map { groups.getValue(keys[it]) }
                Entity(
                    id,
                    longestName(group),
                    members.maxBy { it.first.description.characterCount() }.first.description,
                    members.flatMap { it.second }.distinct(),
                )
            }.associateBy(Entity::id)
    return entities to ids
}

private fun hierarchy(
    entities: Map<String, Entity>,
    relationships: List<Relationship>,
    options: IndexOptions,
): List<Community> {
    val links =
        relationships
            .map { it.source to it.target }
            .distinct()
            .map { (a, b) -> if (a < b) a to b else b to a }
            .groupingBy { it }
            .eachCount()
            .entries
            .groupBy { it.key.first }
    val communities = mutableListOf<Community>()
    var nextId = 0

    fun partition(nodes: List<String>): List<List<String>> {
        val indices = nodes.withIndex().associate { it.value to it.index }
        val edges = nodes.flatMap { node -> links[node].orEmpty().filter { it.key.second in indices } }
        if (edges.isEmpty()) return nodes.map(::listOf)
        val sources = LargeIntArray(edges.map { indices.getValue(it.key.first) }.toIntArray())
        val targets = LargeIntArray(edges.map { indices.getValue(it.key.second) }.toIntArray())
        val weights = LargeDoubleArray(edges.map { it.value.toDouble() }.toDoubleArray())
        val network = Network(nodes.size, true, arrayOf(sources, targets), weights, false, true)
        val clustering = Clustering(nodes.size)
        val resolution = 1.0 / (2.0 * network.totalEdgeWeight)
        LeidenAlgorithm(resolution, 2, 0.01, Random(42)).improveClustering(network, clustering)
        return nodes.indices
            .groupBy { clustering.getCluster(it) }
            .values
            .map { group -> group.map(nodes::get) }
    }

    fun recurse(
        nodes: List<String>,
        depth: Int,
    ): List<Community> {
        val groups = partition(nodes)
        return groups.map { group ->
            val id = nextId++
            val children =
                if (groups.size > 1 && group.size > options.maxClusterSize && depth < options.maxLevels) {
                    recurse(group, depth + 1)
                } else {
                    emptyList()
                }
            val members = if (children.isEmpty()) group else emptyList()
            val units = (members.flatMap { entities.getValue(it).units } + children.flatMap { it.units }).distinct()
            Community(id, depth, members, children.map { it.id }, units).also(communities::add)
        }
    }
    recurse(entities.keys.toList(), 0)
    val deepest = communities.maxOf { it.level }
    communities.forEach { it.level = deepest - it.level }
    return communities
}

private fun makeReports(
    communities: List<Community>,
    entities: Map<String, Entity>,
    relationships: List<Relationship>,
    options: IndexOptions,
    client: LanguageModel,
    pool: ExecutorService,
) {
    val byId = communities.associateBy(Community::id)
    val outgoing = relationships.groupBy(Relationship::source)
    // Fine modules have lower stored levels, so child reports are available to parents.
    for (level in communities.groupBy { it.level }.toSortedMap().values) {
        pool.map(level) { community ->
            val records =
                buildList {
                    for (id in community.entities.take(30)) {
                        val entity = entities.getValue(id)
                        add("- entity: ${entity.title} (${entity.description.takeCharacters(160)})")
                        for (edge in outgoing[id].orEmpty().take(3)) {
                            val description = "${entity.title} -> ${entities.getValue(edge.target).title}: ${edge.description}"
                            add("  - " + description.takeCharacters(200))
                        }
                    }
                    for (id in community.children.take(30)) add("- subtopic: ${byId.getValue(id).title}")
                }
            val report =
                if (options.llmReports) {
                    try {
                        val input =
                            prompt(
                                "community_report_prompt",
                                "records" to records.joinToString("\n").ifBlank { "(empty community)" },
                            )
                        val response = client.complete(CompletionRequest(input, temperature = null)).text
                        jsonObject(response.substringAfter("```", response).substringBefore("```"))
                    } catch (e: InterruptedException) {
                        Thread.currentThread().interrupt()
                        throw e
                    } catch (_: Exception) {
                        null
                    }
                } else {
                    null
                }
            val title = report?.string("title").orEmpty().trim()
            val summary = report?.string("summary").orEmpty().trim()
            val extractive = records.filter { it.startsWith("- ") }.map { it.substringAfter(":").trim() }
            if (title.isNotBlank() || summary.isNotBlank()) {
                community.title = title.ifBlank { "Community ${community.id}" }
                community.summary = summary
            } else {
                community.title =
                    extractive
                        .firstOrNull()
                        .orEmpty()
                        .takeCharacters(60)
                        .substringBefore('(')
                        .trim()
                        .ifBlank { "Community" }
                community.summary = extractive.take(6).joinToString(" ").takeCharacters(480)
            }
        }
    }
}

internal fun buildGates(
    communities: List<Community>,
    client: LanguageModel,
    pool: ExecutorService,
): Map<Int, Set<Int>> {
    val levels =
        communities
            .groupBy(Community::level)
            .toSortedMap(reverseOrder())
            .values
            .toList()
    val byId = communities.associateBy(Community::id)
    val gates = mutableMapOf<Int, MutableSet<Int>>()

    fun verify(pairs: List<Pair<Community, Community>>): List<Pair<Community, Community>> =
        pool
            .map(pairs) { (a, b) ->
                val query =
                    prompt(
                        "causal_gate_prompt",
                        "a_text" to a.summary.ifBlank { a.title },
                        "b_text" to b.summary.ifBlank { b.title },
                    )
                client
                    .complete(CompletionRequest(query, temperature = null))
                    .text
                    .trim()
                    .equals("yes", ignoreCase = true)
            }.zip(pairs)
            .filter { it.first }
            .map { it.second }

    fun connect(
        a: Community,
        b: Community,
    ) {
        gates.getOrPut(a.id, ::mutableSetOf).add(b.id)
        gates.getOrPut(b.id, ::mutableSetOf).add(a.id)
    }

    for ((index, level) in levels.withIndex()) {
        val peers = mutableMapOf<Int, MutableSet<Int>>()
        val pairs = level.flatMapIndexed { i, a -> level.drop(i + 1).map { a to it } }
        for ((a, b) in verify(pairs)) {
            connect(a, b)
            peers.getOrPut(a.id, ::mutableSetOf).add(b.id)
            peers.getOrPut(b.id, ::mutableSetOf).add(a.id)
        }
        val next = levels.getOrNull(index + 1).orEmpty()
        val lookAhead =
            level.flatMap { a ->
                val pruned = (a.children + peers[a.id].orEmpty().flatMap { byId.getValue(it).children }).toSet()
                next.filter { it.id !in pruned }.map { a to it }
            }
        for ((a, b) in verify(lookAhead)) connect(a, b)
    }
    return gates
}

private fun <T, R> ExecutorService.map(
    items: List<T>,
    operation: (T) -> R,
): List<R> = invokeAll(items.map { item -> Callable { operation(item) } }).map { it.get() }

private fun <T, R : Any> ExecutorService.mapUntilFailure(
    items: List<T>,
    maxWorkers: Int,
    operation: (T) -> R,
): List<R> {
    val next = AtomicInteger()
    val results = MutableList<R?>(items.size) { null }
    val workers =
        List(minOf(maxWorkers, items.size)) {
            Callable {
                try {
                    while (true) {
                        val index = next.getAndIncrement()
                        if (index >= items.size) break
                        results[index] = operation(items[index])
                    }
                } catch (failure: Throwable) {
                    // Stop assigning work while allowing other workers to finish their current item.
                    next.set(items.size)
                    throw failure
                }
            }
        }
    invokeAll(workers).forEach { it.get() }
    return results.map { checkNotNull(it) }
}
