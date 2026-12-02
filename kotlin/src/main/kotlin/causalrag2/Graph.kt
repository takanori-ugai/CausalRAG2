package causalrag2

import tools.jackson.databind.node.ObjectNode
import java.nio.file.AccessDeniedException
import java.nio.file.FileAlreadyExistsException
import java.nio.file.FileSystemException
import java.nio.file.Files
import java.nio.file.LinkOption.NOFOLLOW_LINKS
import java.nio.file.Path
import java.nio.file.ReadOnlyFileSystemException
import java.nio.file.StandardCopyOption
import java.sql.DriverManager

data class Node(
    val key: String,
    val title: String,
    val summary: String,
    val level: Int? = null,
    val textUnitIds: List<String> = emptyList(),
) {
    val type: String get() = if (key.startsWith("C:")) "community" else "entity"
}

data class Edge(
    val id: String,
    val source: String,
    val target: String,
    val type: String,
    val description: String,
    val direction: String,
    val textUnitIds: List<String> = emptyList(),
) {
    internal val baseId: String get() = id.removeSuffix(":up").removeSuffix(":rev")
}

class GraphData(
    nodes: List<Node>,
    edges: List<Edge>,
    textUnits: Map<String, String>,
) {
    val nodes = java.util.List.copyOf(nodes.map { it.copy(textUnitIds = java.util.List.copyOf(it.textUnitIds)) })
    val edges = java.util.List.copyOf(edges.map { it.copy(textUnitIds = java.util.List.copyOf(it.textUnitIds)) })
    val textUnits: Map<String, String> = java.util.Collections.unmodifiableMap(LinkedHashMap(textUnits))
    val nodeIndex = java.util.Collections.unmodifiableMap(this.nodes.associateBy(Node::key))
    val adjacency = java.util.Collections.unmodifiableMap(this.edges.groupBy(Edge::source).mapValues { java.util.List.copyOf(it.value) })
}

internal data class Entity(
    val id: String,
    val title: String,
    val description: String,
    val units: List<String>,
)

internal data class Relationship(
    val id: String,
    val source: String,
    val target: String,
    val description: String,
    val unit: String,
)

internal data class Community(
    val id: Int,
    var level: Int,
    val entities: List<String> = emptyList(),
    val children: List<Int> = emptyList(),
    var units: List<String> = emptyList(),
    var title: String = "",
    var summary: String = "",
)

private fun sqlPath(path: Path) = "'${path.toAbsolutePath().toString().replace("'", "''")}'"

private fun readTables(output: Path): Map<String, List<ObjectNode>> =
    DriverManager.getConnection("jdbc:duckdb:").use { connection ->
        val names = listOf("entities", "relationships", "text_units", "communities", "community_reports")
        val tables = names + listOf("community_causal").filter { Files.exists(output.resolve("$it.parquet")) }
        tables.associateWith { name ->
            connection.createStatement().use { statement ->
                statement
                    .executeQuery(
                        "SELECT to_json(row_data) FROM read_parquet(${sqlPath(output.resolve("$name.parquet"))}) row_data",
                    ).use { rows ->
                        buildList { while (rows.next()) add(json.readTree(rows.getString(1)) as ObjectNode) }
                    }
            }
        }
    }

private const val GRAPH_LOCK = ".causalrag2.lock"
private val outputNames = listOf("output_causal", "output")
private val graphIoMonitor = Any()

private fun <T> withGraphLock(
    root: Path,
    readOnly: Boolean = false,
    action: () -> T,
): T =
    synchronized(graphIoMonitor) {
        val lockFile = root.resolve(GRAPH_LOCK)
        val options =
            if (readOnly) {
                try {
                    Files.createFile(lockFile)
                } catch (_: FileAlreadyExistsException) {
                    // Readers and writers use the same lock file from the first load.
                } catch (e: FileSystemException) {
                    if (Files.notExists(lockFile, NOFOLLOW_LINKS)) {
                        if (e is AccessDeniedException || Files.getFileStore(root).isReadOnly) return@synchronized action()
                        throw e
                    }
                    if (!Files.exists(lockFile, NOFOLLOW_LINKS)) throw e
                } catch (e: ReadOnlyFileSystemException) {
                    if (Files.notExists(lockFile, NOFOLLOW_LINKS)) return@synchronized action()
                    throw e
                }
                arrayOf(java.nio.file.StandardOpenOption.READ)
            } else {
                arrayOf(java.nio.file.StandardOpenOption.CREATE, java.nio.file.StandardOpenOption.WRITE)
            }
        java.nio.channels.FileChannel.open(lockFile, *options).use { channel ->
            channel.lock(0, Long.MAX_VALUE, readOnly).use { action() }
        }
    }

fun loadGraph(graphRoot: Path): GraphData {
    val root = graphRoot.toAbsolutePath().normalize()
    val nestedOutputs = outputNames.map(root::resolve)
    val lockRoot =
        if (root.fileName?.toString() in outputNames &&
            !Files.exists(root.resolve(GRAPH_LOCK)) &&
            nestedOutputs.none { Files.isDirectory(it) } &&
            (Files.isRegularFile(root.resolve("communities.parquet")) || Files.notExists(root))
        ) {
            root.parent
        } else {
            root
        }
    check(Files.isDirectory(root) || Files.isDirectory(lockRoot)) { "No graph artifacts found under $graphRoot" }
    return withGraphLock(lockRoot, readOnly = true) { loadGraphSnapshot(root) }
}

private fun loadGraphSnapshot(graphRoot: Path): GraphData {
    val output =
        (outputNames.map(graphRoot::resolve) + listOf(graphRoot))
            .firstOrNull { Files.isRegularFile(it.resolve("communities.parquet")) }
            ?: error("No graph artifacts found under $graphRoot")
    val tables = readTables(output)
    val communities = tables.getValue("communities")
    val reports = tables.getValue("community_reports").associateBy { it.string("community") }
    val entities = tables.getValue("entities")
    val nodes =
        communities.map { row ->
            val id = row.string("community")
            val report = reports[id]
            Node(
                "C:$id",
                report?.string("title").orEmpty().ifBlank { row.string("title").ifBlank { "Community $id" } },
                report?.string("summary").orEmpty().ifBlank { report?.string("full_content").orEmpty() },
                row.string("level").toIntOrNull(),
                row.strings("text_unit_ids"),
            )
        } +
            entities.map { row ->
                Node("E:${row.string("id")}", row.string("title"), row.string("description"), textUnitIds = row.strings("text_unit_ids"))
            }
    val keys = nodes.mapTo(hashSetOf(), Node::key)
    val titles = nodes.filter { it.type == "entity" && it.title.isNotEmpty() }.associate { it.title.trim().lowercase() to it.key }
    val edges = mutableListOf<Edge>()

    fun add(edge: Edge) {
        if (edge.source in keys && edge.target in keys) edges.add(edge)
    }
    val gates = hashSetOf<Pair<String, String>>()
    for (row in tables["community_causal"].orEmpty()) {
        val id = row.string("community")
        for (target in row.strings("causal_children")) {
            gates.add(id to target)
            add(Edge("causal:$id->$target", "C:$id", "C:$target", "causal", "causal gate", "forward"))
        }
    }
    for (row in communities) {
        val id = row.string("community")
        for (child in row.strings("children")) {
            if (id to child in gates) continue
            val edgeId = "struct:$id->$child"
            add(Edge(edgeId, "C:$id", "C:$child", "structural", "community child", "down"))
            add(Edge("$edgeId:up", "C:$child", "C:$id", "structural", "community parent", "up"))
        }
    }
    for (row in communities) {
        val id = row.string("community")
        for (entity in row.strings("entity_ids")) {
            val edgeId = "member:$id->$entity"
            add(Edge(edgeId, "C:$id", "E:$entity", "membership", "community membership", "down"))
            add(Edge("$edgeId:up", "E:$entity", "C:$id", "membership", "community membership", "up"))
        }
    }
    for (row in tables.getValue("relationships")) {
        val source = titles[row.string("source").trim().lowercase()] ?: continue
        val target = titles[row.string("target").trim().lowercase()] ?: continue
        val edge =
            Edge("rel:${row.string("id")}", source, target, "relationship", row.string("description"), "both", row.strings("text_unit_ids"))
        add(edge)
        add(edge.copy(id = "${edge.id}:rev", source = target, target = source))
    }
    return GraphData(nodes, edges, tables.getValue("text_units").associate { it.string("id") to it.string("text") })
}

internal fun writeTables(
    root: Path,
    entities: Collection<Entity>,
    relationships: List<Relationship>,
    units: Map<String, String>,
    communities: List<Community>,
    gates: Map<Int, Set<Int>>,
) {
    Files.createDirectories(root)
    val staging = Files.createTempDirectory(root, ".parquet-")
    try {
        DriverManager.getConnection("jdbc:duckdb:").use { connection ->
            fun table(
                name: String,
                columns: List<Pair<String, String>>,
                rows: Iterable<List<Any>>,
            ) {
                connection.createStatement().use {
                    it.execute(
                        "CREATE TABLE $name (${columns.joinToString { (key, type) ->
                            "$key $type"
                        }})",
                    )
                }
                val placeholders = columns.joinToString { (_, type) -> if (type.endsWith("[]")) "CAST(?::JSON AS $type)" else "?" }
                connection.prepareStatement("INSERT INTO $name VALUES ($placeholders)").use { statement ->
                    for (row in rows) {
                        row.forEachIndexed { index, value ->
                            statement.setObject(index + 1, if (value is Collection<*>) json.writeValueAsString(value) else value)
                        }
                        statement.addBatch()
                    }
                    statement.executeBatch()
                }
                connection.createStatement().use {
                    it.execute("COPY $name TO ${sqlPath(staging.resolve("$name.parquet"))} (FORMAT PARQUET)")
                }
            }
            val unitIds = "text_unit_ids" to "VARCHAR[]"
            val description = "description" to "VARCHAR"
            val id = "id" to "VARCHAR"
            val title = "title" to "VARCHAR"
            val community = "community" to "BIGINT"
            val communityColumns =
                listOf(community, "level" to "BIGINT", title, "children" to "BIGINT[]", "entity_ids" to "VARCHAR[]", unitIds)
            table("entities", listOf(id, title, description, unitIds), entities.map { listOf(it.id, it.title, it.description, it.units) })
            table(
                "relationships",
                listOf(id, "source" to "VARCHAR", "target" to "VARCHAR", description, unitIds),
                relationships.map { listOf(it.id, it.source, it.target, it.description, listOf(it.unit)) },
            )
            table("text_units", listOf(id, "text" to "VARCHAR"), units.map { (key, text) -> listOf(key, text) })
            table(
                "communities",
                communityColumns,
                communities.map { listOf(it.id, it.level, it.title, it.children, it.entities, it.units) },
            )
            table(
                "community_reports",
                listOf(community, title, "summary" to "VARCHAR"),
                communities.map { listOf(it.id, it.title, it.summary) },
            )
            table(
                "community_causal",
                communityColumns + ("causal_children" to "BIGINT[]"),
                communities.map {
                    val causal = gates[it.id].orEmpty().sorted()
                    listOf(it.id, it.level, it.title, (it.children + causal).distinct(), it.entities, it.units, causal)
                },
            )
        }
        val names = listOf("output", "output_causal")
        val base = Files.createDirectory(staging.resolve("output"))
        val causal = Files.createDirectory(staging.resolve("output_causal"))
        Files.list(staging).use { files ->
            files.filter { Files.isRegularFile(it) }.forEach { file ->
                if (file.fileName.toString() != "community_causal.parquet") Files.copy(file, base.resolve(file.fileName))
                Files.move(file, causal.resolve(file.fileName))
            }
        }
        withGraphLock(root) {
            val backups = mutableListOf<Pair<Path, Path>>()
            val published = mutableListOf<Pair<Path, Path>>()
            try {
                for (name in names) {
                    val target = root.resolve(name)
                    val previous = staging.resolve("previous-$name")
                    if (Files.exists(target, NOFOLLOW_LINKS)) {
                        Files.move(target, previous, StandardCopyOption.ATOMIC_MOVE)
                        backups.add(previous to target)
                    }
                    val next = staging.resolve(name)
                    Files.move(next, target, StandardCopyOption.ATOMIC_MOVE)
                    published.add(target to next)
                }
            } catch (e: Exception) {
                for ((from, to) in published.asReversed() + backups.asReversed()) {
                    try {
                        Files.move(from, to, StandardCopyOption.ATOMIC_MOVE)
                    } catch (rollbackError: Exception) {
                        e.addSuppressed(rollbackError)
                    }
                }
                throw e
            }
            backups.forEach { (path, _) ->
                try {
                    Files.walk(path).use { files -> files.sorted(Comparator.reverseOrder()).forEach(Files::delete) }
                } catch (_: java.io.IOException) {
                    // A published graph remains usable even if backup cleanup fails.
                } catch (_: java.io.UncheckedIOException) {
                    // Directory traversal can fail while the stream is consumed.
                }
            }
        }
    } finally {
        // Preserve old generations if recovery itself failed.
        if (listOf("output", "output_causal").none { Files.exists(staging.resolve("previous-$it"), NOFOLLOW_LINKS) }) {
            staging.toFile().deleteRecursively()
        }
    }
}
