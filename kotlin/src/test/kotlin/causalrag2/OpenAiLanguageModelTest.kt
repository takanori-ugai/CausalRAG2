package causalrag2

import com.sun.net.httpserver.HttpServer
import tools.jackson.databind.node.ObjectNode
import java.net.InetSocketAddress
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class OpenAiLanguageModelTest {
    @Test
    fun sendsRequestsThroughLangChain4jAndFallsBackToChatCompletions() {
        val requests = LinkedBlockingQueue<Pair<String, ObjectNode>>()
        val responsesAvailable = AtomicBoolean(true)
        val refusal = AtomicBoolean(false)
        val responseOverride =
            java.util.concurrent.atomic
                .AtomicReference<String?>()
        val failureStatus =
            java.util.concurrent.atomic
                .AtomicInteger(404)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/v1/") { exchange ->
            exchange.use {
                val endpoint = exchange.requestURI.path
                val request = exchange.requestBody.bufferedReader().use { json.readTree(it) as ObjectNode }
                requests.add(endpoint to request)
                val available = endpoint != "/v1/responses" || responsesAvailable.get()
                val response =
                    when {
                        !available -> {
                            """{"error":{"message":"Unsupported endpoint"}}"""
                        }

                        endpoint == "/v1/responses" && responseOverride.get() != null -> {
                            checkNotNull(responseOverride.get())
                        }

                        endpoint == "/v1/responses" && refusal.get() -> {
                            """
                            {"id":"resp_test","model":"gpt-6-luna","status":"completed",
                             "output":[{"type":"message","role":"assistant",
                                        "content":[{"type":"refusal","refusal":"Request declined."}]}]}
                            """.trimIndent()
                        }

                        endpoint == "/v1/responses" -> {
                            """
                            {"id":"resp_test","object":"response","model":"gpt-6-luna","status":"completed",
                             "output":[{"id":"msg_test","type":"message","role":"assistant","status":"completed",
                                        "content":[{"type":"output_text","text":"response result","annotations":[]}]}],
                             "usage":{"input_tokens":8,"output_tokens":3,"total_tokens":11,
                                      "input_tokens_details":{"cached_tokens":2}}}
                            """.trimIndent()
                        }

                        else -> {
                            """
                            {"id":"chat_test","object":"chat.completion","model":"gpt-6-luna",
                             "choices":[{"index":0,"message":{"role":"assistant","content":"chat result"},"finish_reason":"stop"}],
                             "usage":{"prompt_tokens":7,"completion_tokens":4,"total_tokens":11,
                                      "prompt_tokens_details":{"cached_tokens":1}}}
                            """.trimIndent()
                        }
                    }.toByteArray()
                exchange.responseHeaders.set("Content-Type", "application/json")
                exchange.sendResponseHeaders(if (available) 200 else failureStatus.get(), response.size.toLong())
                exchange.responseBody.write(response)
            }
        }
        server.start()
        try {
            val model = OpenAiLanguageModel(apiKey = "fixture-key", baseUrl = "http://127.0.0.1:${server.address.port}/v1")
            val request = CompletionRequest("Question", "System instructions", maxOutputTokens = 64, generation = true)
            assertEquals(Completion("response result", TokenUsage(8, 3, 2)), model.complete(request))
            val (responsesPath, generation) = requests.remove()
            assertEquals("/v1/responses", responsesPath)
            assertEquals(64, generation.get("max_output_tokens").intValue())
            assertEquals("gpt-6-luna", generation.string("model"))
            assertFalse(generation.has("temperature"))
            assertTrue("Question" in generation.toString() && "System instructions" in generation.toString())

            refusal.set(true)
            assertEquals("Request declined.", model.complete(request).text)
            assertEquals("/v1/responses", requests.remove().first)
            assertTrue(requests.isEmpty())

            responseOverride.set(
                """{"id":"resp_test","status":"incomplete","incomplete_details":{"reason":"content_filter"},"output":[]}""",
            )
            assertFailsWith<dev.langchain4j.exception.ContentFilteredException> { model.complete(request) }
            assertEquals("/v1/responses", requests.remove().first)
            assertTrue(requests.isEmpty())

            responseOverride.set("""{"id":"resp_test","status":"failed","error":{"message":"Provider failed"},"output":[]}""")
            val failure = assertFailsWith<IllegalStateException> { model.complete(request) }
            assertEquals("Provider failed", failure.message)
            assertEquals("/v1/responses", requests.remove().first)
            assertTrue(requests.isEmpty())

            responsesAvailable.set(false)
            assertEquals(Completion("chat result", TokenUsage(7, 4, 1)), model.complete(request))
            assertEquals("/v1/responses", requests.remove().first)
            val (chatPath, fallback) = requests.remove()
            assertEquals("/v1/chat/completions", chatPath)
            assertEquals(64, fallback.get("max_completion_tokens").intValue())
            assertFalse(fallback.has("temperature"))
            assertEquals(
                listOf("system", "user"),
                fallback
                    .path("messages")
                    .asSequence()
                    .map { it.string("role") }
                    .toList(),
            )

            failureStatus.set(500)
            kotlin.test.assertFails { model.complete(request) }
            assertEquals("/v1/responses", requests.remove().first)
            assertTrue(requests.isEmpty())

            assertEquals("chat result", model.complete(CompletionRequest("Extract", temperature = 1.0)).text)
            val (indexPath, extraction) = requests.remove()
            assertEquals("/v1/chat/completions", indexPath)
            assertEquals(1.0, extraction.get("temperature").doubleValue())
            assertEquals("gpt-6-luna", extraction.string("model"))
            assertFalse(extraction.has("max_completion_tokens"))
            assertTrue(requests.isEmpty())
        } finally {
            server.stop(0)
        }
    }
}
