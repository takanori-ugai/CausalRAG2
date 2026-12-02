package causalrag2

import dev.langchain4j.data.embedding.Embedding
import dev.langchain4j.data.segment.TextSegment
import dev.langchain4j.model.embedding.onnx.AbstractInProcessEmbeddingModel
import dev.langchain4j.model.embedding.onnx.OnnxBertBiEncoder
import dev.langchain4j.model.embedding.onnx.PoolingMode
import tools.jackson.databind.node.ObjectNode
import java.math.BigInteger
import java.security.MessageDigest
import java.text.Normalizer
import kotlin.math.ln
import kotlin.math.sqrt

fun interface EmbeddingModel {
    fun encode(text: String): DoubleArray

    fun encodeAll(texts: List<String>): List<DoubleArray> = texts.map(::encode)
}

/** Shared local, non-quantized all-MiniLM-L6-v2 model. */
object MiniLmEmbedding : EmbeddingModel {
    private const val DIMENSION = 384
    private const val MAX_SEQUENCE_LENGTH = 256
    private val model by lazy { MiniLmModel() }

    private class MiniLmModel : AbstractInProcessEmbeddingModel(null) {
        private val encoder: OnnxBertBiEncoder

        init {
            val resources = MiniLmEmbedding::class.java.classLoader
            val tokenizer =
                checkNotNull(resources.getResourceAsStream("all-minilm-l6-v2-tokenizer.json"))
                    .bufferedReader()
                    .use { json.readTree(it) as ObjectNode }
            // Match sentence-transformers' total sequence length, including [CLS] and [SEP].
            (tokenizer.get("truncation") as ObjectNode).put("max_length", MAX_SEQUENCE_LENGTH)
            val weights = checkNotNull(resources.getResourceAsStream("all-minilm-l6-v2.onnx"))
            encoder =
                weights.use {
                    OnnxBertBiEncoder(it, tokenizer.toString().byteInputStream(), PoolingMode.MEAN)
                }
        }

        override fun model(): OnnxBertBiEncoder = encoder

        override fun knownDimension(): Int = DIMENSION
    }

    override fun encode(text: String): DoubleArray =
        if (hasContent(text)) model.embed(text).content().toDoubles() else DoubleArray(DIMENSION)

    override fun encodeAll(texts: List<String>): List<DoubleArray> {
        val hasContent = texts.map(::hasContent)
        val segments = texts.filterIndexed { index, _ -> hasContent[index] }.map(TextSegment::from)
        if (segments.isEmpty()) return texts.map { DoubleArray(DIMENSION) }
        val encoded = model.embedAll(segments).content().iterator()
        return hasContent.map { if (it) encoded.next().toDoubles() else DoubleArray(DIMENSION) }
    }

    // MiniLM's BertNormalizer cleans control characters and strips non-spacing accents after decomposition.
    private fun hasContent(text: String): Boolean =
        Normalizer.normalize(text, Normalizer.Form.NFD).codePoints().anyMatch {
            !Character.isWhitespace(it) && !Character.isSpaceChar(it) && it != 0xFFFD &&
                Character.getType(it) !in discardedCharacterTypes
        }

    private val discardedCharacterTypes =
        setOf(
            Character.CONTROL.toInt(),
            Character.FORMAT.toInt(),
            Character.PRIVATE_USE.toInt(),
            Character.SURROGATE.toInt(),
            Character.NON_SPACING_MARK.toInt(),
        )

    private fun Embedding.toDoubles(): DoubleArray {
        val values = vector()
        return DoubleArray(values.size) { values[it].toDouble() }
    }
}

class HashingEmbedding(
    private val dimension: Int = 384,
) : EmbeddingModel {
    init {
        require(dimension > 0)
    }

    override fun encode(text: String): DoubleArray {
        val digest = MessageDigest.getInstance("MD5")
        val modulus = BigInteger.valueOf(dimension.toLong())
        return DoubleArray(dimension).also { vector ->
            for (token in words(text.lowercase())) {
                val index = BigInteger(1, digest.digest(token.toByteArray())).mod(modulus).toInt()
                vector[index]++
            }
        }
    }
}

internal fun cosine(
    a: DoubleArray,
    b: DoubleArray,
): Double {
    require(a.size == b.size) { "Embedding vectors have inconsistent dimensions" }
    val scaleA = a.maxOfOrNull { kotlin.math.abs(it) } ?: 0.0
    val scaleB = b.maxOfOrNull { kotlin.math.abs(it) } ?: 0.0
    if (scaleA == 0.0 || scaleB == 0.0) return 0.0
    var dot = 0.0
    var left = 0.0
    var right = 0.0
    for (i in a.indices) {
        val x = a[i] / scaleA
        val y = b[i] / scaleB
        dot += x * y
        left += x * x
        right += y * y
    }
    return if (left == 0.0 || right == 0.0) 0.0 else dot / sqrt(left * right)
}

private val wordPattern = Regex("[a-z0-9]+")

internal fun words(text: String): List<String> = wordPattern.findAll(text).map { it.value }.toList()

internal fun normalize(text: String): String = Normalizer.normalize(text, Normalizer.Form.NFKD).filter { it.code < 128 }.lowercase()

/** Sparse equivalent of the indexer's lightweight TF-IDF fallback. */
internal fun tfIdfSimilarity(titles: List<String>): (Int, Int) -> Double {
    val stopWords = setOf("the", "a", "an", "is", "are", "of", "to", "in")
    val counts =
        titles.map { title ->
            title
                .lowercase()
                .split(Regex("""(?U)\s+"""))
                .filter { it.isNotBlank() && it !in stopWords }
                .groupingBy { it }
                .eachCount()
        }
    val frequencies = counts.flatMap { it.keys }.groupingBy { it }.eachCount()
    val idf = frequencies.mapValues { (_, count) -> ln((titles.size + 1.0) / (count + 1.0)) + 1.0 }
    val vectors =
        counts.map { countsByToken ->
            val weights = countsByToken.mapValues { (token, count) -> count * idf.getValue(token) }
            val norm = sqrt(weights.values.sumOf { it * it })
            weights.mapValues { (_, weight) -> weight / norm }
        }
    return { i, j -> vectors[i].entries.sumOf { (token, weight) -> weight * vectors[j].getOrDefault(token, 0.0) } }
}
