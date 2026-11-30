package causalrag2

import com.fasterxml.jackson.annotation.JsonInclude
import tools.jackson.core.JacksonException
import tools.jackson.databind.JsonNode
import tools.jackson.databind.node.ObjectNode
import tools.jackson.module.kotlin.jsonMapper
import tools.jackson.module.kotlin.kotlinModule

internal val json =
    jsonMapper {
        addModule(kotlinModule())
        changeDefaultPropertyInclusion {
            it
                .withValueInclusion(JsonInclude.Include.NON_NULL)
                .withContentInclusion(JsonInclude.Include.NON_NULL)
        }
    }

internal fun parseJsonObject(text: String): ObjectNode? =
    try {
        json.readTree(text) as? ObjectNode
    } catch (_: JacksonException) {
        null
    }

internal fun jsonObject(text: String): ObjectNode {
    val start = text.indexOf('{')
    val end = text.lastIndexOf('}')
    return if (start >= 0 && end >= start) {
        parseJsonObject(text.substring(start, end + 1)) ?: json.createObjectNode()
    } else {
        json.createObjectNode()
    }
}

private fun JsonNode.isPrimitive() = isString || isNumber || isBoolean

internal fun JsonNode.string(key: String): String = get(key)?.takeIf { it.isPrimitive() }?.asString().orEmpty()

internal fun ObjectNode.strings(key: String): List<String> =
    get(key)
        ?.let { node ->
            when {
                node.isArray -> node.filter { it.isPrimitive() }.map { it.asString() }
                node.isPrimitive() -> listOf(node.asString())
                else -> emptyList()
            }
        }.orEmpty()
