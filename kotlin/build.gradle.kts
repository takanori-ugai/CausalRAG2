plugins {
    kotlin("jvm") version "2.4.21"
    id("org.jlleitschuh.gradle.ktlint") version "14.2.0"
    application
    jacoco
}

group = "com.causalrag2"
version = "0.1.0"

repositories { mavenCentral() }

dependencies {
    implementation("tools.jackson.module:jackson-module-kotlin:3.3.0")
    implementation("com.knuddels:jtokkit:1.1.0")
    implementation("dev.langchain4j:langchain4j-open-ai:1.23.0")
    implementation("dev.langchain4j:langchain4j-embeddings-all-minilm-l6-v2:1.24.1-beta34")
    implementation("dev.langchain4j:langchain4j-http-client-jdk:1.23.0")
    implementation("org.duckdb:duckdb_jdbc:1.4.0.0")
    implementation("nl.cwts:networkanalysis:1.3.0")
    testImplementation(kotlin("test-junit"))
}

kotlin { jvmToolchain(21) }
application { mainClass.set("causalrag2.CliKt") }

ktlint {
    version.set("1.8.0")
}

tasks.jacocoTestReport {
    dependsOn(tasks.test)
    reports {
        xml.required.set(true)
    }
}
