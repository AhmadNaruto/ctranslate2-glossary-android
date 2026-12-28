#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace ctranslate2 {

  // Represents a single terminology constraint for constrained decoding.
  // Token IDs are pre-tokenized by the caller (e.g., JNI/Kotlin side) using
  // the model's Vocabulary so CTranslate2 core does not duplicate tokenization.
  struct GlossaryEntry {
    std::string source_term;
    std::vector<size_t> target_term;
    std::vector<std::vector<size_t>> variants;
    bool case_sensitive = true;
  };

  // Parsed glossary configuration loaded from JSON.
  struct GlossaryConfig {
    std::vector<std::vector<GlossaryEntry>> entries;
    float bias = 10.0f;
    bool strict = false;
    size_t trie_threshold = 100;
  };

  // Parses a glossary JSON payload into GlossaryConfig.
  // Fails gracefully on malformed JSON by returning an empty GlossaryConfig.
  GlossaryConfig load_glossary_from_json(const std::string& json_str) noexcept;

}
