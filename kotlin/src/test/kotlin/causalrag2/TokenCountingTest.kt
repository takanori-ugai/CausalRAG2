package causalrag2

import kotlin.test.Test
import kotlin.test.assertEquals

class TokenCountingTest {
    @Test
    fun countsTextWithCl100kBase() {
        // Expected counts from Python tiktoken's cl100k_base.encode_ordinary.
        val fixtures =
            mapOf(
                "" to 0,
                "CausalRAG2 retrieves evidence." to 8,
                "日本語で因果関係を検索します。" to 17,
                "T1: Café ☕ → runoff\nN1: 水🌊" to 18,
                "hello <|endoftext|> world" to 8,
            )
        for ((text, expected) in fixtures) {
            assertEquals(expected, estimateTokens(text), text)
        }
    }
}
