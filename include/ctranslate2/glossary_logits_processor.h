#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "ctranslate2/decoding_utils.h"
#include "ctranslate2/glossary.h"

namespace ctranslate2 {

  // Stateless LogitsProcessor enforcing terminology constraints during greedy and beam search.
  // Recomputes satisfaction and partial-match state from `sequences` on every step, making it
  // resilient to beam reordering and safe across concurrent calls.
  class GlossaryLogitsProcessor : public LogitsProcessor {
  public:
    GlossaryLogitsProcessor(const std::vector<std::vector<GlossaryEntry>>& glossary,
                            float bias = 10.0f,
                            bool strict = false,
                            dim_t max_length = 256,
                            bool return_prefix = true,
                            size_t trie_threshold = 100);

    void apply(dim_t step,
               StorageView& logits,
               DisableTokens& disable_tokens,
               const StorageView& sequences,
               const std::vector<dim_t>& batch_offset,
               const std::vector<std::vector<size_t>>* prefix) override;

    bool empty() const noexcept {
      return !_has_entries;
    }

  private:
    struct EntryMeta {
      size_t min_len = 0;
    };

    struct VariantMeta {
      size_t entry_idx = 0;
      size_t token_offset = 0;
      size_t token_len = 0;
    };

    struct TrieEdge {
      int32_t token_id = 0;
      uint32_t child_node = 0;
    };

    struct TrieNode {
      uint32_t edge_begin = 0;
      uint32_t edge_end = 0;
      uint32_t term_begin = 0;
      uint32_t term_end = 0;
      uint32_t subtree_begin = 0;
      uint32_t subtree_end = 0;
    };

    struct SentenceGlossary {
      std::vector<EntryMeta> entries;
      std::vector<VariantMeta> variants;
      std::vector<int32_t> flat_tokens;
      bool use_trie = false;
      std::vector<TrieNode> trie_nodes;
      std::vector<TrieEdge> trie_edges;
      std::vector<uint32_t> trie_terminal_entries;
      std::vector<uint32_t> trie_subtree_entries;
    };

    static void build_trie(SentenceGlossary& sent);

    std::vector<SentenceGlossary> _sentences;
    const float _bias;
    const bool _strict;
    const dim_t _max_length;
    const bool _return_prefix;
    const size_t _trie_threshold;
    bool _has_entries = false;
  };

}
