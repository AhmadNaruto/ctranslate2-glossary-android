#include "ctranslate2/glossary.h"

#include <nlohmann/json.hpp>

namespace ctranslate2 {

  namespace {

    bool parse_token_sequence(const nlohmann::json& arr, std::vector<size_t>& out) {
      if (!arr.is_array())
        return false;
      out.clear();
      out.reserve(arr.size());
      for (const auto& item : arr) {
        if (!item.is_number_integer())
          return false;
        const auto val = item.get<int64_t>();
        if (val < 0)
          return false;
        out.push_back(static_cast<size_t>(val));
      }
      return !out.empty();
    }

    bool parse_entry(const nlohmann::json& obj, GlossaryEntry& entry) {
      if (!obj.is_object())
        return false;

      if (obj.contains("source_term") && obj["source_term"].is_string())
        entry.source_term = obj["source_term"].get<std::string>();

      if (obj.contains("case_sensitive") && obj["case_sensitive"].is_boolean())
        entry.case_sensitive = obj["case_sensitive"].get<bool>();

      if (obj.contains("target_term")) {
        parse_token_sequence(obj["target_term"], entry.target_term);
      } else if (obj.contains("target_ids")) {
        parse_token_sequence(obj["target_ids"], entry.target_term);
      }

      if (obj.contains("variants") && obj["variants"].is_array()) {
        for (const auto& var_json : obj["variants"]) {
          std::vector<size_t> seq;
          if (parse_token_sequence(var_json, seq))
            entry.variants.emplace_back(std::move(seq));
        }
      }

      return !entry.target_term.empty() || !entry.variants.empty();
    }

    void parse_entry_list(const nlohmann::json& arr, std::vector<GlossaryEntry>& out) {
      if (!arr.is_array())
        return;
      out.reserve(arr.size());
      for (const auto& item : arr) {
        GlossaryEntry entry;
        if (parse_entry(item, entry))
          out.emplace_back(std::move(entry));
      }
    }

    void parse_batch_or_single_entries(const nlohmann::json& arr,
                                       std::vector<std::vector<GlossaryEntry>>& out) {
      if (!arr.is_array() || arr.empty())
        return;

      if (arr.front().is_array()) {
        out.resize(arr.size());
        for (size_t i = 0; i < arr.size(); ++i)
          parse_entry_list(arr[i], out[i]);
      } else {
        std::vector<GlossaryEntry> single;
        parse_entry_list(arr, single);
        if (!single.empty())
          out.emplace_back(std::move(single));
      }
    }

  }  // namespace

  GlossaryConfig load_glossary_from_json(const std::string& json_str) noexcept {
    GlossaryConfig config;
    if (json_str.empty())
      return config;

    try {
      const auto root = nlohmann::json::parse(json_str, nullptr, /*allow_exceptions=*/false);
      if (root.is_discarded())
        return config;

      if (root.is_array()) {
        parse_batch_or_single_entries(root, config.entries);
        return config;
      }

      if (!root.is_object())
        return config;

      if (root.contains("bias") && root["bias"].is_number())
        config.bias = root["bias"].get<float>();

      if (root.contains("strict") && root["strict"].is_boolean())
        config.strict = root["strict"].get<bool>();

      if (root.contains("trie_threshold") && root["trie_threshold"].is_number_unsigned())
        config.trie_threshold = root["trie_threshold"].get<size_t>();

      if (root.contains("sentences") && root["sentences"].is_array()) {
        parse_batch_or_single_entries(root["sentences"], config.entries);
      } else if (root.contains("entries") && root["entries"].is_array()) {
        parse_batch_or_single_entries(root["entries"], config.entries);
      } else if (root.contains("glossary") && root["glossary"].is_array()) {
        parse_batch_or_single_entries(root["glossary"], config.entries);
      }
    } catch (...) {
      return GlossaryConfig{};
    }

    return config;
  }

}
