package causalrag2

import org.junit.Assume.assumeFalse
import org.junit.Assume.assumeTrue
import java.nio.file.Files
import java.nio.file.attribute.PosixFilePermissions
import java.util.concurrent.Executors
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class PipelineTest {
    @Test
    fun indexAndQueryOffline() {
        val root = Files.createTempDirectory("causalrag2-test")
        val reportPrompts = java.util.concurrent.ConcurrentLinkedQueue<String>()
        val client =
            LanguageModel { request ->
                Completion(
                    when {
                        "Return exactly one token" in request.prompt -> {
                            "yes"
                        }

                        "entity_description" in request.prompt -> {
                            val text = request.prompt.substringAfterLast("Text:").substringBefore("######")
                            val tokens =
                                Regex("[A-Za-z]{4,}")
                                    .findAll(text.lowercase())
                                    .map { it.value }
                                    .distinct()
                                    .take(8)
                                    .toList()
                            val entities = tokens.map { """("entity"<|>$it<|>concept<|>concept $it)""" }
                            val relations = tokens.zipWithNext { a, b -> """("relationship"<|>$a<|>$b<|>relates to<|>7)""" }
                            (entities + relations).joinToString("##\n") + "\n<|COMPLETE|>"
                        }

                        "\"ct_precise\"" in request.prompt -> {
                            """{"precise":["T1"],"ct_precise":["C1"],"p_answer":"Aspirin."}"""
                        }

                        request.generation -> {
                            assertTrue("Aspirin" in request.prompt)
                            "Aspirin reduces inflammation."
                        }

                        else -> {
                            reportPrompts.add(request.prompt)
                            """{"title":"Topic","summary":"Community summary"}"""
                        }
                    },
                )
            }
        try {
            val documents =
                listOf(
                    "Aspirin reduces inflammation in tissues. Aspirin is a common medication.",
                    "Inflammation causes pain and swelling. Chronic inflammation harms organs.",
                    "Storm surges damage coastal homes and infrastructure.",
                )
            buildGraph(documents, root, IndexOptions(maxClusterSize = 2, maxWorkers = 2, cache = false), client)
            val output = root.resolve("output_causal")
            for (table in listOf("entities", "relationships", "text_units", "communities", "community_reports", "community_causal")) {
                val file = output.resolve("$table.parquet")
                assertTrue(Files.isRegularFile(file))
                assertEquals("PAR1", Files.newInputStream(file).use { String(it.readNBytes(4)) })
            }
            val graph = loadGraph(root)
            assertTrue(graph.edges.any { it.type == "causal" })
            assertTrue(graph.edges.any { it.type == "structural" })
            assertTrue(reportPrompts.any { "- subtopic: Topic" in it })
            assertFalse(loadGraph(root.resolve("output")).edges.any { it.type == "causal" })
            assertEquals(documents, graph.textUnits.values.toList())
            val result =
                runSingle(
                    mapOf("gold_question" to "What reduces inflammation?"),
                    root,
                    QueryOptions(context = ContextOptions(retrievedMode = RetrievedContextMode.PRECISE)),
                    client,
                )
            assertEquals("Aspirin reduces inflammation.", result.answer)
            assertEquals(listOf(documents.first()), result.retrievedContext)
            assertEquals(listOf("T1"), result.meta["causal_precise_ids"])
            assertEquals(listOf("C1"), result.meta["causal_ct_precise_ids"])
            assertTrue(result.usage.estimated)
            val serialized = json.readTree(json.writeValueAsString(result))
            assertEquals(documents.first(), serialized.path("retrieved_context").path(0).asString())
            assertTrue(serialized.path("usage").has("input_tokens"))
            assertTrue(serialized.path("usage").has("output_tokens"))
            assertTrue(serialized.path("usage").has("cached_input_tokens"))
            assertEquals(
                "0",
                serialized
                    .path("meta")
                    .path("short_id_map")
                    .path("T1")
                    .string("original_id"),
            )
            assertTrue(
                serialized
                    .path("meta")
                    .path("short_id_map")
                    .path("E1")
                    .path("edge_ids")
                    .isArray,
            )
        } finally {
            root.toFile().deleteRecursively()
        }
    }

    @Test
    fun topDownGatePrunesChildrenOfConnectedPeers() {
        val modules =
            listOf(
                Community(0, 1, children = listOf(3), title = "parent-alpha"),
                Community(1, 1, children = listOf(4), title = "parent-beta"),
                Community(2, 1, children = listOf(5), title = "parent-gamma"),
                Community(3, 0, title = "child-alpha"),
                Community(4, 0, title = "child-beta"),
                Community(5, 0, title = "child-gamma"),
            )
        val requests = mutableListOf<String>()
        val client =
            LanguageModel { request ->
                requests.add(request.prompt)
                Completion(if ("parent-alpha" in request.prompt && "parent-beta" in request.prompt) "yes" else "no")
            }
        val gates = Executors.newSingleThreadExecutor().use { buildGates(modules, client, it) }
        assertEquals(mapOf(0 to setOf(1), 1 to setOf(0)), gates)
        assertTrue(requests.any { "parent-alpha" in it && "child-gamma" in it })
        assertFalse(requests.any { "parent-alpha" in it && ("child-alpha" in it || "child-beta" in it) })
    }

    @Test
    fun expansionRespectsEdgeDirectionsAndGateSwitch() {
        val graph =
            GraphData(
                listOf(Node("C:0", "A", ""), Node("C:1", "B", ""), Node("E:0", "C", "")),
                listOf(
                    Edge("causal:0->1", "C:0", "C:1", "causal", "", "forward"),
                    Edge("member:0->0", "C:0", "E:0", "membership", "", "down"),
                    Edge("member:0->0:up", "E:0", "C:0", "membership", "", "up"),
                ),
                emptyMap(),
            )
        val options = ExpansionOptions(enableCausal = false, enableUpward = false)
        assertEquals(setOf("E:0"), expandSubgraph(listOf("E:0"), graph, emptyMap(), options).nodes)
        assertEquals(setOf("C:0", "E:0"), expandSubgraph(listOf("C:0"), graph, emptyMap(), options).nodes)
        assertEquals(setOf("C:0", "C:1", "E:0"), expandSubgraph(listOf("C:0"), graph, emptyMap()).nodes)
    }

    @Test
    fun cachedEntityOnlyIndexCanBeRebuiltAndQueried() {
        val root = Files.createTempDirectory("causalrag2-entity-index")
        val source = root.resolve("abstracts.jsonl")
        val options = IndexOptions(llmReports = false, buildCausal = false)
        val extraction =
            LanguageModel {
                Completion("""("entity"<|>Aspirin<|>concept<|>A medication)<|COMPLETE|>""")
            }
        try {
            Files.writeString(source, "{\"abstract\":\"Aspirin reduces inflammation.\"}\n")
            val output = root.resolve("graph")
            buildGraph(source, output, options, extraction)
            buildGraph(source, output, options, LanguageModel { error("Expected a cache hit") })
            assertFalse(loadGraph(output).edges.any { it.type in setOf("relationship", "causal") })
            val result =
                runSingle(
                    mapOf("question" to "What reduces inflammation?"),
                    output,
                    QueryOptions(context = ContextOptions(retrievedMode = RetrievedContextMode.PRECISE)),
                    LanguageModel { request ->
                        if ("reranker" in request.prompt || "\"ct_precise\"" in request.prompt) {
                            Completion("Invalid JSON")
                        } else {
                            Completion("Aspirin.")
                        }
                    },
                )
            assertEquals("Aspirin.", result.answer)
            assertTrue("Aspirin reduces inflammation." in result.retrievedContext)
        } finally {
            root.toFile().deleteRecursively()
        }
    }

    @Test
    fun canonicalNamesKeepTheFirstSurfaceAndLongestDescription() {
        val root = Files.createTempDirectory("causalrag2-canonical-names")
        try {
            val records =
                listOf(
                    """("entity"<|>Café<|>concept<|>Short)""",
                    """("entity"<|>caf!!!<|>concept<|>Longer description)""",
                    """("entity"<|>cafe<|>concept<|>A different normalized form)""",
                    """("relationship"<|>Café<|>cafe<|>related<|>7)""",
                ).joinToString("##")
            buildGraph(
                "Sample text",
                root,
                IndexOptions(llmReports = false, buildCausal = false, cache = false),
                LanguageModel { Completion(records) },
                EmbeddingModel { error("Embedding backend unavailable") },
            )
            val graph = loadGraph(root)
            val entities = graph.nodes.filter { it.type == "entity" }
            assertEquals(listOf("Café", "cafe"), entities.map(Node::title))
            assertEquals("Longer description", entities.first().summary)
            assertTrue(graph.edges.any { it.type == "relationship" })
        } finally {
            root.toFile().deleteRecursively()
        }
    }

    @Test
    fun rerankBudgetRemovesLowestScoreAndKeepsSummarySeeds() {
        val graph =
            GraphData(
                listOf(
                    Node("C:0", "Runoff", "Flooding", level = 0, textUnitIds = listOf("0")),
                    Node("E:0", "Runoff flooding", ""),
                ),
                emptyList(),
                mapOf("0" to "Runoff reaches the river."),
            )
        val client =
            LanguageModel { request ->
                if (request.system == "You are a careful analyst.") {
                    Completion("""{"precise":["answer uses N1"]}""")
                } else {
                    Completion("Runoff flooding.")
                }
            }
        val pipeline = CausalRAG2Pipeline(graph, client)
        val question = "Runoff flooding"
        val baseline = pipeline.run(question)
        val prompt = baseline.meta.getValue("causal_llm_prompt") as String
        val limit = estimateTokens(prompt.replace("T1: Runoff reaches the river.\n", ""))
        val result =
            pipeline.run(
                question,
                QueryOptions(
                    context = ContextOptions(retrievedMode = RetrievedContextMode.PRECISE),
                    generation = GenerationOptions(rerankPromptMaxTokens = limit),
                ),
            )
        val trimmed = result.meta.getValue("causal_llm_prompt") as String
        assertFalse("T1:" in trimmed)
        assertTrue("C1:" in trimmed && "N1:" in trimmed)
        assertTrue(estimateTokens(trimmed) <= limit)
        assertEquals(listOf("Runoff flooding"), result.retrievedContext)
    }

    @Test
    fun miniLmMatchesPythonSequenceLength() {
        val withinLimit = "rain ".repeat(200)
        val full = "rain ".repeat(254)
        val vectors =
            MiniLmEmbedding.encodeAll(
                listOf(withinLimit + "flooding", withinLimit + "aspirin", full + "flooding", full + "aspirin"),
            )
        assertFalse(vectors[0].contentEquals(vectors[1]))
        assertTrue(vectors[2].contentEquals(vectors[3]))
    }

    @Test
    fun defaultMiniLmMergesAndRetrievesSemanticallySimilarEntities() {
        val root = Files.createTempDirectory("causalrag2-minilm")
        try {
            val records =
                listOf(
                    """("entity"<|>Aspirin reduces inflammation.<|>finding<|>)""",
                    """("entity"<|>Aspirin lowers inflammation.<|>finding<|>)""",
                    """("entity"<|>The storm flooded the roads.<|>finding<|>)""",
                ).joinToString("##")
            buildGraph(
                "Sample text",
                root,
                IndexOptions(fuzzyThreshold = 1.0, llmReports = false, buildCausal = false, cache = false),
                LanguageModel { Completion(records) },
            )
            val graph = loadGraph(root)
            assertEquals(2, graph.nodes.count { it.type == "entity" })

            val options =
                QueryOptions(
                    seed =
                        SeedOptions(
                            entities = 1,
                            communities = 0,
                            summaryMinScore = 2.0,
                            edgeTopK = 0,
                            lexicalAlpha = 1.0,
                        ),
                )
            val result =
                runSingle(
                    mapOf("question" to "Aspirin lowers inflammation."),
                    root,
                    options,
                    LanguageModel { Completion("{}") },
                )
            assertEquals(listOf("E:0"), result.meta["seed_nodes"])
            val baseline = MiniLmEmbedding.encode("Aspirin lowers inflammation.")
            val emptyInputs = listOf("", "\u0000", "\u0301", "\uE000", " \u0301\uE000 ")
            val batch = MiniLmEmbedding.encodeAll(emptyInputs + "Aspirin lowers inflammation.")
            assertEquals(384, baseline.size)
            emptyInputs.forEachIndexed { index, input ->
                assertTrue(DoubleArray(384).contentEquals(batch[index]))
                assertTrue(batch[index].contentEquals(MiniLmEmbedding.encode(input)))
            }
            assertTrue(cosine(baseline, batch.last()) > 0.99999)
        } finally {
            root.toFile().deleteRecursively()
        }
    }

    @Test
    fun disabledCausalEdgesCannotSeedTheirEndpoints() {
        val nodes = mutableListOf(Node("C:0", "rain", ""), Node("C:1", "flood", ""))
        val edge = Edge("causal:0->1", "C:0", "C:1", "causal", "gate", "forward", listOf("unit"))
        val graph = GraphData(nodes, listOf(edge), mapOf("unit" to "rain"))
        nodes.clear()
        val embedding = HashingEmbedding()
        val vectors = graph.nodes.associate { it.key to embedding.encode(it.title) }
        val seed = SeedOptions(entities = 0, communities = 1, summaryTopK = 0)
        val enabled = chooseSeeds(graph, "rain", embedding, vectors, seed)
        val disabled = chooseSeeds(graph, "rain", embedding, vectors, seed, ExpansionOptions(enableCausal = false))
        assertEquals(listOf("C:0", "C:1"), enabled.nodes)
        assertEquals(listOf("C:0"), disabled.nodes)
        assertTrue(disabled.edges.isEmpty())
        assertTrue(disabled.units.isEmpty())
        assertEquals(1.0, cosine(doubleArrayOf(1e200), doubleArrayOf(1e200)))
    }

    @Test
    fun upwardEdgeSeedsUseTheAllowedDescription() {
        val nodes = listOf(Node("C:0", "sky", ""), Node("C:1", "earth", ""))
        val down = Edge("struct:0->1", "C:0", "C:1", "structural", "community child", "down")
        val up = Edge("struct:0->1:up", "C:1", "C:0", "structural", "community parent", "up")
        val graph = GraphData(nodes, listOf(down, up), emptyMap())
        val embedding = HashingEmbedding()
        val vectors = nodes.associate { it.key to embedding.encode(it.title) }
        val seed = SeedOptions(edgeLexicalAlpha = 0.0, edgeMinScore = 0.5)
        val result = chooseSeeds(graph, "parent", embedding, vectors, seed, ExpansionOptions(enableDownward = false))
        assertEquals(listOf(down.id), result.edges)
    }

    @Test
    fun unusableResponseDoesNotPoisonExtractionCache() {
        val directory = Files.createTempDirectory("causalrag2-cache-recovery")
        val root = directory.resolve("output")
        try {
            val options = IndexOptions(llmReports = false, buildCausal = false)
            kotlin.test.assertFails {
                buildGraph("Aspirin reduces inflammation.", root, options, LanguageModel { Completion("Request declined.") })
            }
            val lock = root.resolve(".causalrag2.lock")
            kotlin.test.assertFailsWith<IllegalStateException> { loadGraph(root) }
            assertTrue(Files.isRegularFile(lock))
            buildGraph(
                "Aspirin reduces inflammation.",
                root,
                options,
                LanguageModel {
                    Completion("""("entity"<|>Aspirin<|>concept<|>A medication)<|COMPLETE|>""")
                },
            )
            Files.delete(lock)
            assertTrue(loadGraph(root).nodes.any { it.title == "Aspirin" })
            assertTrue(Files.isRegularFile(lock))
            assertTrue(loadGraph(root.resolve("output")).nodes.any { it.title == "Aspirin" })
            assertFalse(Files.exists(directory.resolve(".causalrag2.lock")))
            val mixedOptions = options.copy(chunkSize = 30, chunkOverlap = 0)
            val mixedClient =
                LanguageModel { request ->
                    if ("Ibuprofen" in request.prompt) {
                        Completion("""("entity"<|>Ibuprofen<|>concept<|>A medication)<|COMPLETE|>""")
                    } else {
                        Completion("Request declined.")
                    }
                }
            kotlin.test.assertFails {
                buildGraph("Ibuprofen relieves pain. Extraction should fail here.", root, mixedOptions, mixedClient)
            }
            assertEquals(listOf("Aspirin"), loadGraph(root).nodes.filter { it.type == "entity" }.map(Node::title))
        } finally {
            directory.toFile().deleteRecursively()
        }
    }

    @Test
    fun loadsGraphFromDirectoryThatCannotCreateLockFile() {
        val root = Files.createTempDirectory("causalrag2-read-only-graph")
        try {
            assumeTrue(Files.getFileStore(root).supportsFileAttributeView("posix"))
            buildGraph(
                "Aspirin reduces inflammation.",
                root,
                IndexOptions(llmReports = false, buildCausal = false, cache = false),
                LanguageModel { Completion("""("entity"<|>Aspirin<|>concept<|>A medication)<|COMPLETE|>""") },
                embedding = null,
            )
            val lock = root.resolve(".causalrag2.lock")
            Files.delete(lock)
            val permissions = Files.getPosixFilePermissions(root)
            try {
                Files.setPosixFilePermissions(root, PosixFilePermissions.fromString("r-x------"))
                assumeFalse(Files.isWritable(root))
                assertTrue(loadGraph(root).nodes.any { it.title == "Aspirin" })
                assertTrue(loadGraph(root.resolve("output")).nodes.any { it.title == "Aspirin" })
                assertFalse(Files.exists(lock))
            } finally {
                Files.setPosixFilePermissions(root, permissions)
            }
        } finally {
            root.toFile().deleteRecursively()
        }
    }

    @Test
    fun extractionFailureSkipsRemainingChunks() {
        val root = Files.createTempDirectory("causalrag2-extraction-failure")
        try {
            var requests = 0
            val failure =
                kotlin.test.assertFailsWith<java.util.concurrent.ExecutionException> {
                    buildGraph(
                        listOf("First document", "Second document", "Third document"),
                        root,
                        IndexOptions(llmReports = false, buildCausal = false, maxWorkers = 1, cache = false),
                        LanguageModel {
                            requests++
                            Completion("Request declined.")
                        },
                        embedding = null,
                    )
                }
            assertEquals("Invalid extraction for chunk 0", failure.cause?.message)
            assertEquals(1, requests)
        } finally {
            root.toFile().deleteRecursively()
        }
    }

    @Test
    fun pipelineDoesNotSendPromptsThatCannotFit() {
        val graph = GraphData(listOf(Node("C:0", "rain", "rain")), emptyList(), emptyMap())
        val client = LanguageModel { throw AssertionError("Oversized prompt was sent") }
        val result =
            CausalRAG2Pipeline(graph, client, HashingEmbedding()).run(
                "rain",
                QueryOptions(
                    generation = GenerationOptions(rerankPromptMaxTokens = 1, answerPromptMaxTokens = 1),
                ),
            )
        assertTrue("llm_define_error" in result.meta)
        assertTrue("llm_answer_error" in result.meta)
    }
}
