package causalrag2

import com.fasterxml.jackson.annotation.JsonProperty
import com.google.gson.Gson
import com.knuddels.jtokkit.Encodings
import com.knuddels.jtokkit.api.EncodingType
import dev.langchain4j.data.message.ChatMessage
import dev.langchain4j.data.message.SystemMessage
import dev.langchain4j.data.message.UserMessage
import dev.langchain4j.exception.ContentFilteredException
import dev.langchain4j.exception.HttpException
import dev.langchain4j.http.client.jdk.JdkHttpClient
import dev.langchain4j.model.chat.request.ChatRequest
import dev.langchain4j.model.chat.response.ChatResponse
import dev.langchain4j.model.openai.OpenAiChatModel
import dev.langchain4j.model.openai.OpenAiChatRequestParameters
import dev.langchain4j.model.openai.OpenAiResponsesChatModel
import dev.langchain4j.model.openai.OpenAiResponsesChatRequestParameters
import dev.langchain4j.model.openai.OpenAiResponsesChatResponseMetadata
import dev.langchain4j.model.openai.OpenAiTokenUsage
import dev.langchain4j.model.output.FinishReason
import java.nio.file.Files
import java.nio.file.Path
import java.time.Duration
import java.util.concurrent.ConcurrentHashMap

internal const val DEFAULT_OPENAI_MODEL = "gpt-6-luna"

data class Completion(
    val text: String,
    val usage: TokenUsage? = null,
)

data class TokenUsage(
    @get:JsonProperty("input_tokens") val inputTokens: Int = 0,
    @get:JsonProperty("output_tokens") val outputTokens: Int = 0,
    @get:JsonProperty("cached_input_tokens") val cachedInputTokens: Int = 0,
    val estimated: Boolean = false,
) {
    operator fun plus(other: TokenUsage) =
        TokenUsage(
            inputTokens + other.inputTokens,
            outputTokens + other.outputTokens,
            cachedInputTokens + other.cachedInputTokens,
            estimated || other.estimated,
        )
}

/** Implementations used for indexing can be called concurrently. */
fun interface LanguageModel {
    fun complete(request: CompletionRequest): Completion
}

data class CompletionRequest(
    val prompt: String,
    val system: String = "",
    val maxOutputTokens: Int? = null,
    val temperature: Double? = 0.0,
    val generation: Boolean = false,
)

private val templates = ConcurrentHashMap<String, String>()
private val templateField = Regex("""\{\{|}}|\{([a-z_]+)}""")

internal fun prompt(
    name: String,
    vararg values: Pair<String, Any>,
): String {
    val template =
        templates.computeIfAbsent(name) {
            checkNotNull(CompletionRequest::class.java.getResource("/causalrag2/$name.txt")) {
                "Missing prompt template $name"
            }.readText()
        }
    val fields = values.toMap()
    return templateField.replace(template) { match ->
        when (match.value) {
            "{{" -> "{"
            "}}" -> "}"
            else -> fields.getValue(match.groupValues[1]).toString()
        }
    }
}

private val promptEncoding by lazy {
    Encodings.newLazyEncodingRegistry().getEncoding(EncodingType.CL100K_BASE)
}

internal fun estimateTokens(text: String): Int = promptEncoding.countTokensOrdinary(text)

class OpenAiLanguageModel(
    private val model: String = DEFAULT_OPENAI_MODEL,
    private val apiKey: String? = environment("OPENAI_API_KEY"),
    private val baseUrl: String = environment("OPENAI_BASE_URL") ?: "https://api.openai.com/v1",
) : LanguageModel {
    private val chatModel by lazy { createChatModel(Duration.ofMinutes(5), 0) }
    private val indexingModel by lazy { createChatModel(Duration.ofSeconds(60), 4) }

    private fun createChatModel(
        timeout: Duration,
        retries: Int,
    ): OpenAiChatModel =
        OpenAiChatModel
            .builder()
            .baseUrl(baseUrl)
            .apiKey(configuredKey())
            .modelName(model)
            .timeout(timeout)
            .maxRetries(retries)
            .build()

    private val responsesModel by lazy {
        OpenAiResponsesChatModel
            .builder()
            .baseUrl(baseUrl)
            .apiKey(configuredKey())
            .modelName(model)
            .httpClientBuilder(
                JdkHttpClient
                    .builder()
                    .connectTimeout(Duration.ofSeconds(30))
                    .readTimeout(Duration.ofMinutes(5)),
            ).build()
    }

    override fun complete(request: CompletionRequest): Completion {
        val defaultTemperatureOnly = model.startsWith("gpt-5") || model.startsWith("gpt-6")
        val temperature = request.temperature?.takeIf { !defaultTemperatureOnly || it == 1.0 }
        val messages =
            buildList<ChatMessage> {
                if (request.system.isNotBlank()) add(SystemMessage.from(request.system))
                add(UserMessage.from(request.prompt))
            }
        if (request.generation) {
            val parameters =
                OpenAiResponsesChatRequestParameters
                    .builder()
                    .temperature(temperature)
                    .maxOutputTokens(request.maxOutputTokens)
                    .build()
            try {
                val result =
                    responsesModel
                        .chat(
                            ChatRequest
                                .builder()
                                .messages(messages)
                                .parameters(parameters)
                                .build(),
                        )
                return result.toCompletion()
            } catch (e: Exception) {
                if (!e.isUnsupportedResponsesEndpoint()) throw e
            }
        }
        val parameters =
            OpenAiChatRequestParameters
                .builder()
                .temperature(temperature)
                .maxCompletionTokens(request.maxOutputTokens)
                .build()
        return try {
            val client = if (request.generation) chatModel else indexingModel
            client
                .chat(
                    ChatRequest
                        .builder()
                        .messages(messages)
                        .parameters(parameters)
                        .build(),
                ).toCompletion()
        } catch (e: ContentFilteredException) {
            Completion(e.message.orEmpty().trim())
        }
    }

    private fun Exception.isUnsupportedResponsesEndpoint(): Boolean {
        val http =
            generateSequence<Throwable>(this) { it.cause }.filterIsInstance<HttpException>().firstOrNull()
                ?: return false
        if (http.statusCode() in setOf(405, 501)) return true
        if (http.statusCode() != 404) return false
        val message = http.message.orEmpty()
        val error = jsonObject(message).path("error")
        val description = error.string("message").ifBlank { message }.lowercase()
        return error.string("code") != "model_not_found" &&
            ("endpoint" in description || "route" in description || "cannot post /" in description)
    }

    private fun configuredKey(): String =
        requireNotNull(apiKey?.takeIf { it.isNotBlank() }) { "Set OPENAI_API_KEY or supply a LanguageModel." }

    private fun ChatResponse.toCompletion(): Completion {
        if (finishReason() == FinishReason.CONTENT_FILTER) throw ContentFilteredException("Response filtered by the provider.")
        val response =
            (metadata() as? OpenAiResponsesChatResponseMetadata)?.rawHttpResponse()?.body()?.let(::jsonObject)
        check(response?.string("status") != "failed") {
            response
                ?.path("error")
                ?.string("message")
                .orEmpty()
                .ifBlank { "Responses request failed." }
        }
        val usage =
            tokenUsage()?.let {
                TokenUsage(
                    inputTokens = it.inputTokenCount() ?: 0,
                    outputTokens = it.outputTokenCount() ?: 0,
                    cachedInputTokens = (it as? OpenAiTokenUsage)?.inputTokensDetails()?.cachedTokens() ?: 0,
                )
            }
        val text =
            aiMessage()?.text().orEmpty().ifBlank {
                // LangChain4j's Responses adapter only maps output_text into AiMessage.
                response
                    ?.let { response ->
                        response
                            .path("output")
                            .flatMap { it.path("content") }
                            .joinToString("") { it.string("refusal") }
                            .ifBlank { response.string("output_text") }
                    }.orEmpty()
            }
        return Completion(text.trim(), usage)
    }
}

private fun environment(key: String): String? {
    System.getenv(key)?.takeIf { it.isNotBlank() }?.let { return it }
    for (path in listOf(Path.of(".env"), Path.of("../.env"))) {
        if (!Files.isRegularFile(path)) continue
        Files
            .readAllLines(path)
            .firstOrNull {
                it
                    .removePrefix("\uFEFF")
                    .trim()
                    .removePrefix("export ")
                    .substringBefore('=')
                    .trim() == key
            }?.substringAfter('=')
            ?.trim()
            ?.trim('"', '\'')
            ?.takeIf { it.isNotBlank() }
            ?.let { return it }
    }
    return null
}
