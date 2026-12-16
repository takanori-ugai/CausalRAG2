plugins {
    kotlin("jvm") version "2.5.0"
    id("org.jlleitschuh.gradle.ktlint") version "15.0.1"
    application
    jacoco
}

group = "com.causalrag2"
version = "0.1.0"

repositories { mavenCentral() }

dependencies {
    implementation("tools.jackson.module:jackson-module-kotlin:3.3.0")
    implementation("com.knuddels:jtokkit:1.1.0")
    implementation("dev.langchain4j:langchain4j-open-ai:1.25.0")
    implementation("dev.langchain4j:langchain4j-embeddings-all-minilm-l6-v2:1.25.0-beta35")
    implementation("dev.langchain4j:langchain4j-http-client-jdk:1.24.1")
    implementation("org.duckdb:duckdb_jdbc:2.0.1.0")
    implementation("nl.cwts:networkanalysis:1.3.0")
    testImplementation(kotlin("test-junit"))
}

kotlin { jvmToolchain(21) }
application { mainClass.set("causalrag2.CliKt") }

ktlint {
    version.set("2.0.0")
}

tasks.jacocoTestReport {
    dependsOn(tasks.test)
    reports {
        xml.required.set(true)
    }
}
