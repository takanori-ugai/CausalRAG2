package causalrag2

import java.nio.file.Path
import kotlin.system.exitProcess

private val usage =
    """
    CausalRAG2
      index <source> <graph-root> [--model MODEL] [--chunk-size N] [--chunk-overlap N]
            [--max-cluster-size N] [--max-levels N] [--max-workers N]
            [--extractive-reports] [--no-causal] [--no-cache]
      query <graph-root> <question> [--model MODEL] [--max-hops N] [--precise]
            [--no-causal] [--causal-rerank] [--no-query-meta]
    """.trimIndent()

fun main(args: Array<String>) {
    if (args.isEmpty() || args[0] in setOf("--help", "-h")) {
        println(usage)
        return
    }
    try {
        require(args.size >= 3) { "Expected two positional arguments. Use --help for usage." }
        val flags = parseFlags(args[0], args.drop(3))
        val model = flags["--model"] ?: DEFAULT_OPENAI_MODEL
        when (args[0]) {
            "index" -> {
                buildGraph(
                    args[1],
                    Path.of(args[2]),
                    IndexOptions(
                        model = model,
                        chunkSize = flags["--chunk-size"]?.toInt() ?: 1200,
                        chunkOverlap = flags["--chunk-overlap"]?.toInt() ?: 150,
                        maxClusterSize = flags["--max-cluster-size"]?.toInt() ?: 10,
                        maxLevels = flags["--max-levels"]?.toInt() ?: 4,
                        maxWorkers = flags["--max-workers"]?.toInt() ?: 8,
                        llmReports = "--extractive-reports" !in flags,
                        buildCausal = "--no-causal" !in flags,
                        cache = "--no-cache" !in flags,
                    ),
                )
            }

            "query" -> {
                val options =
                    QueryOptions(
                        expansion = ExpansionOptions(maxHops = flags["--max-hops"]?.toInt() ?: 5, enableCausal = "--no-causal" !in flags),
                        context =
                            ContextOptions(
                                retrievedMode =
                                    if ("--precise" in
                                        flags
                                    ) {
                                        RetrievedContextMode.PRECISE
                                    } else {
                                        RetrievedContextMode.RECALL
                                    },
                            ),
                        generation =
                            GenerationOptions(
                                model = model,
                                rerankMode = if ("--causal-rerank" in flags) RerankMode.CAUSAL else RerankMode.COUNTERFACTUAL,
                                saveQueryMeta = "--no-query-meta" !in flags,
                            ),
                    )
                val result = runSingle(mapOf("question" to args[2]), Path.of(args[1]), options)
                println(json.writeValueAsString(result))
                if ("llm_answer_error" in result.meta) exitProcess(1)
            }

            else -> {
                error("Unknown subcommand ${args[0]}")
            }
        }
    } catch (e: Exception) {
        System.err.println(e.cause?.message ?: e.message)
        exitProcess(1)
    }
}

private fun parseFlags(
    command: String,
    arguments: List<String>,
): Map<String, String> {
    val values =
        when (command) {
            "index" -> setOf("--model", "--chunk-size", "--chunk-overlap", "--max-cluster-size", "--max-levels", "--max-workers")
            "query" -> setOf("--model", "--max-hops")
            else -> error("Unknown subcommand $command")
        }
    val switches =
        if (command == "index") {
            setOf("--extractive-reports", "--no-causal", "--no-cache")
        } else {
            setOf("--precise", "--no-causal", "--causal-rerank", "--no-query-meta")
        }
    return buildMap {
        val args = arguments.iterator()
        while (args.hasNext()) {
            val flag = args.next()
            require(flag in values || flag in switches) { "Unknown option $flag" }
            if (flag in values) {
                require(args.hasNext()) { "Missing value for $flag" }
                val value = args.next()
                require(!value.startsWith("--")) { "Missing value for $flag" }
                put(flag, value)
            } else {
                put(flag, "")
            }
        }
    }
}
