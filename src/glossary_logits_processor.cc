#include "ctranslate2/glossary_logits_processor.h"

#include <algorithm>
#include <limits>
#include <utility>

#include "dispatch.h"

namespace ctranslate2 {

  namespace {

    constexpr float kMaskedThreshold = -1e30f;

    struct BuildNode {
      std::vector<std::pair<int32_t, uint32_t>> edges;
      std::vector<uint32_t> terminal_entries;
      std::vector<uint32_t> subtree_entries;
    };

    struct ScratchWorkspace {
      std::vector<uint8_t> satisfied;
      std::vector<int32_t> forced_tokens;
      std::vector<int32_t> bias_tokens;
      std::vector<uint32_t> matched_nodes;
    };

    ScratchWorkspace& get_workspace() {
      thread_local ScratchWorkspace ws;
      return ws;
    }

    float read_logit_as_float(const StorageView& logits, dim_t row, dim_t col) {
      switch (logits.dtype()) {
      case DataType::FLOAT32:
        return logits.data<float>()[row * logits.dim(1) + col];
      case DataType::FLOAT16:
        return static_cast<float>(logits.data<float16_t>()[row * logits.dim(1) + col]);
      case DataType::BFLOAT16:
        return static_cast<float>(logits.data<bfloat16_t>()[row * logits.dim(1) + col]);
      default:
        return 0.0f;
      }
    }

    void add_logit_bias(StorageView& logits, dim_t row, dim_t col, float bias) {
      const dim_t idx = row * logits.dim(1) + col;
      switch (logits.dtype()) {
      case DataType::FLOAT32:
        logits.data<float>()[idx] += bias;
        break;
      case DataType::FLOAT16: {
        auto* ptr = logits.data<float16_t>();
        ptr[idx] = static_cast<float16_t>(static_cast<float>(ptr[idx]) + bias);
        break;
      }
      case DataType::BFLOAT16: {
        auto* ptr = logits.data<bfloat16_t>();
        ptr[idx] = static_cast<bfloat16_t>(static_cast<float>(ptr[idx]) + bias);
        break;
      }
      default:
        break;
      }
    }

    void sort_and_unique(std::vector<int32_t>& vec) {
      std::sort(vec.begin(), vec.end());
      vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
    }

    void force_tokens(DisableTokens& disable_tokens,
                      const StorageView& logits,
                      dim_t row,
                      dim_t vocab_size,
                      std::vector<int32_t>& candidates) {
      // Filter to valid, unmasked tokens; if none are viable, release forcing gracefully.
      size_t write_idx = 0;
      for (size_t i = 0; i < candidates.size(); ++i) {
        const int32_t tok = candidates[i];
        if (tok >= 0 && static_cast<dim_t>(tok) < vocab_size
            && read_logit_as_float(logits, row, tok) > kMaskedThreshold) {
          candidates[write_idx++] = tok;
        }
      }
      candidates.resize(write_idx);
      if (candidates.empty())
        return;

      sort_and_unique(candidates);

      dim_t prev = 0;
      for (const int32_t keep : candidates) {
        for (dim_t t = prev; t < keep; ++t)
          disable_tokens.add(row, t);
        prev = static_cast<dim_t>(keep) + 1;
      }
      for (dim_t t = prev; t < vocab_size; ++t)
        disable_tokens.add(row, t);
    }

  }  // namespace

  void GlossaryLogitsProcessor::build_trie(SentenceGlossary& sent) {
    std::vector<BuildNode> nodes(1);

    for (const auto& var : sent.variants) {
      uint32_t cur = 0;
      const int32_t* toks = sent.flat_tokens.data() + var.token_offset;
      for (size_t i = 0; i < var.token_len; ++i) {
        const int32_t tok = toks[i];
        uint32_t next = 0;
        bool found = false;
        for (const auto& edge : nodes[cur].edges) {
          if (edge.first == tok) {
            next = edge.second;
            found = true;
            break;
          }
        }
        if (!found) {
          next = static_cast<uint32_t>(nodes.size());
          nodes[cur].edges.emplace_back(tok, next);
          nodes.emplace_back();
        }
        nodes[next].subtree_entries.push_back(static_cast<uint32_t>(var.entry_idx));
        cur = next;
      }
      nodes[cur].terminal_entries.push_back(static_cast<uint32_t>(var.entry_idx));
    }

    sent.trie_nodes.resize(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i) {
      auto& src = nodes[i];
      auto& dst = sent.trie_nodes[i];

      std::sort(src.edges.begin(), src.edges.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
      dst.edge_begin = static_cast<uint32_t>(sent.trie_edges.size());
      for (const auto& e : src.edges)
        sent.trie_edges.push_back(TrieEdge{e.first, e.second});
      dst.edge_end = static_cast<uint32_t>(sent.trie_edges.size());

      std::sort(src.terminal_entries.begin(), src.terminal_entries.end());
      src.terminal_entries.erase(
        std::unique(src.terminal_entries.begin(), src.terminal_entries.end()),
        src.terminal_entries.end());
      dst.term_begin = static_cast<uint32_t>(sent.trie_terminal_entries.size());
      sent.trie_terminal_entries.insert(sent.trie_terminal_entries.end(),
                                        src.terminal_entries.begin(),
                                        src.terminal_entries.end());
      dst.term_end = static_cast<uint32_t>(sent.trie_terminal_entries.size());

      std::sort(src.subtree_entries.begin(), src.subtree_entries.end());
      src.subtree_entries.erase(
        std::unique(src.subtree_entries.begin(), src.subtree_entries.end()),
        src.subtree_entries.end());
      dst.subtree_begin = static_cast<uint32_t>(sent.trie_subtree_entries.size());
      sent.trie_subtree_entries.insert(sent.trie_subtree_entries.end(),
                                       src.subtree_entries.begin(),
                                       src.subtree_entries.end());
      dst.subtree_end = static_cast<uint32_t>(sent.trie_subtree_entries.size());
    }
  }

  GlossaryLogitsProcessor::GlossaryLogitsProcessor(
      const std::vector<std::vector<GlossaryEntry>>& glossary,
      float bias,
      bool strict,
      dim_t max_length,
      bool return_prefix,
      size_t trie_threshold)
    : _bias(bias)
    , _strict(strict)
    , _max_length(max_length)
    , _return_prefix(return_prefix)
    , _trie_threshold(trie_threshold)
  {
    _sentences.resize(glossary.size());
    std::vector<std::vector<int32_t>> entry_variants;

    for (size_t b = 0; b < glossary.size(); ++b) {
      SentenceGlossary& sent = _sentences[b];
      const auto& raw_entries = glossary[b];
      sent.entries.reserve(raw_entries.size());

      for (const auto& raw : raw_entries) {
        entry_variants.clear();

        auto append_seq = [&](const std::vector<size_t>& seq) {
          if (seq.empty())
            return;
          std::vector<int32_t> converted;
          converted.reserve(seq.size());
          for (const size_t id : seq) {
            if (id > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
              return;
            converted.push_back(static_cast<int32_t>(id));
          }
          if (std::find(entry_variants.begin(), entry_variants.end(), converted) == entry_variants.end())
            entry_variants.emplace_back(std::move(converted));
        };

        append_seq(raw.target_term);
        for (const auto& v : raw.variants)
          append_seq(v);

        if (entry_variants.empty())
          continue;

        const size_t entry_idx = sent.entries.size();
        size_t min_len = std::numeric_limits<size_t>::max();
        for (const auto& v : entry_variants) {
          min_len = std::min(min_len, v.size());
          const size_t offset = sent.flat_tokens.size();
          sent.flat_tokens.insert(sent.flat_tokens.end(), v.begin(), v.end());
          sent.variants.push_back(VariantMeta{entry_idx, offset, v.size()});
        }
        sent.entries.push_back(EntryMeta{min_len});
        _has_entries = true;
      }

      if (sent.variants.size() > _trie_threshold) {
        sent.use_trie = true;
        build_trie(sent);
      }
    }
  }

  void GlossaryLogitsProcessor::apply(dim_t step,
                                      StorageView& logits,
                                      DisableTokens& disable_tokens,
                                      const StorageView& sequences,
                                      const std::vector<dim_t>& batch_offset,
                                      const std::vector<std::vector<size_t>>* prefix) {
    try {
      if (!_has_entries || logits.device() != Device::CPU || batch_offset.empty())
        return;

      const dim_t num_rows = logits.dim(0);
      const dim_t vocab_size = logits.dim(1);
      if (num_rows <= 0 || vocab_size <= 0)
        return;

      const bool has_sequences = static_cast<bool>(sequences)
        && sequences.device() == Device::CPU
        && sequences.dtype() == DataType::INT32
        && sequences.dim(0) == num_rows;
      const dim_t seq_len = has_sequences
        ? (sequences.rank() >= 2 ? sequences.dim(1) : 1)
        : 0;

      ScratchWorkspace& ws = get_workspace();

      for (dim_t row = 0; row < num_rows; ++row) {
        const dim_t batch_id = get_batch_index(num_rows, row, batch_offset);
        if (batch_id < 0 || static_cast<size_t>(batch_id) >= _sentences.size())
          continue;

        const SentenceGlossary& sent = _sentences[static_cast<size_t>(batch_id)];
        if (sent.entries.empty())
          continue;

        const dim_t sample_begin = get_sample_begin(num_rows, row, batch_offset, prefix);
        if (step < sample_begin)
          continue;

        const int32_t* history = nullptr;
        size_t history_len = 0;
        if (has_sequences && seq_len > sample_begin) {
          const int32_t* row_ptr = (sequences.rank() >= 2)
            ? sequences.index<int32_t>({row, 0})
            : sequences.data<int32_t>() + row;
          history = row_ptr + sample_begin;
          history_len = static_cast<size_t>(seq_len - sample_begin);
        }

        ws.satisfied.assign(sent.entries.size(), 0);
        ws.forced_tokens.clear();
        ws.bias_tokens.clear();
        ws.matched_nodes.clear();

        // 1. Check satisfied entries and partial suffix matches.
        if (history_len > 0) {
          if (sent.use_trie) {
            for (size_t p = 0; p < history_len; ++p) {
              uint32_t node = 0;
              size_t q = p;
              while (q < history_len) {
                const TrieNode& tn = sent.trie_nodes[node];
                const auto begin = sent.trie_edges.begin() + tn.edge_begin;
                const auto end = sent.trie_edges.begin() + tn.edge_end;
                const int32_t tok = history[q];
                const auto it = std::lower_bound(
                  begin, end, tok,
                  [](const TrieEdge& e, int32_t val) { return e.token_id < val; });
                if (it == end || it->token_id != tok)
                  break;
                node = it->child_node;
                ++q;
                const TrieNode& next_tn = sent.trie_nodes[node];
                for (uint32_t ti = next_tn.term_begin; ti < next_tn.term_end; ++ti)
                  ws.satisfied[sent.trie_terminal_entries[ti]] = 1;
              }
              if (q == history_len && node != 0)
                ws.matched_nodes.push_back(node);
            }

            for (const uint32_t node : ws.matched_nodes) {
              const TrieNode& tn = sent.trie_nodes[node];
              for (uint32_t ei = tn.edge_begin; ei < tn.edge_end; ++ei) {
                const TrieEdge& edge = sent.trie_edges[ei];
                const TrieNode& child = sent.trie_nodes[edge.child_node];
                bool has_unsatisfied = false;
                for (uint32_t si = child.subtree_begin; si < child.subtree_end; ++si) {
                  if (!ws.satisfied[sent.trie_subtree_entries[si]]) {
                    has_unsatisfied = true;
                    break;
                  }
                }
                if (has_unsatisfied)
                  ws.forced_tokens.push_back(edge.token_id);
              }
            }
          } else {
            for (const auto& var : sent.variants) {
              if (ws.satisfied[var.entry_idx] || history_len < var.token_len)
                continue;
              const int32_t* vtok = sent.flat_tokens.data() + var.token_offset;
              if (std::search(history, history + history_len, vtok, vtok + var.token_len)
                  != history + history_len) {
                ws.satisfied[var.entry_idx] = 1;
              }
            }

            for (const auto& var : sent.variants) {
              if (ws.satisfied[var.entry_idx] || var.token_len < 2)
                continue;
              const int32_t* vtok = sent.flat_tokens.data() + var.token_offset;
              const size_t max_k = std::min(history_len, var.token_len - 1);
              for (size_t k = max_k; k >= 1; --k) {
                if (std::equal(history + history_len - k, history + history_len, vtok)) {
                  ws.forced_tokens.push_back(vtok[k]);
                  break;
                }
              }
            }
          }
        }

        // Force continuation of any active multi-token prefix match.
        if (!ws.forced_tokens.empty()) {
          force_tokens(disable_tokens, logits, row, vocab_size, ws.forced_tokens);
          continue;
        }

        // 2. Check if all glossary entries are already satisfied.
        size_t remaining_length = 0;
        size_t smallest_unsatisfied = std::numeric_limits<size_t>::max();
        for (size_t ei = 0; ei < sent.entries.size(); ++ei) {
          if (!ws.satisfied[ei]) {
            remaining_length += sent.entries[ei].min_len;
            smallest_unsatisfied = std::min(smallest_unsatisfied, sent.entries[ei].min_len);
          }
        }
        if (remaining_length == 0)
          continue;

        // 3. Strict deadline forcing before max_length is exhausted.
        const dim_t effective_max_step = _max_length + (_return_prefix ? 0 : sample_begin);
        if (_strict && effective_max_step > step) {
          const dim_t remaining_steps = effective_max_step - step;
          if (remaining_steps <= static_cast<dim_t>(remaining_length)
              && smallest_unsatisfied <= static_cast<size_t>(remaining_steps)) {
            for (const auto& var : sent.variants) {
              if (!ws.satisfied[var.entry_idx]
                  && var.token_len <= static_cast<size_t>(remaining_steps)) {
                ws.forced_tokens.push_back(sent.flat_tokens[var.token_offset]);
              }
            }
            if (!ws.forced_tokens.empty()) {
              force_tokens(disable_tokens, logits, row, vocab_size, ws.forced_tokens);
              continue;
            }
          }
        }

        // 4. Soft logit biasing on the first token of each unsatisfied variant.
        if (_bias != 0.0f) {
          if (sent.use_trie && !sent.trie_nodes.empty()) {
            const TrieNode& root = sent.trie_nodes[0];
            for (uint32_t ei = root.edge_begin; ei < root.edge_end; ++ei) {
              const TrieEdge& edge = sent.trie_edges[ei];
              const TrieNode& child = sent.trie_nodes[edge.child_node];
              for (uint32_t si = child.subtree_begin; si < child.subtree_end; ++si) {
                if (!ws.satisfied[sent.trie_subtree_entries[si]]) {
                  ws.bias_tokens.push_back(edge.token_id);
                  break;
                }
              }
            }
          } else {
            for (const auto& var : sent.variants) {
              if (!ws.satisfied[var.entry_idx])
                ws.bias_tokens.push_back(sent.flat_tokens[var.token_offset]);
            }
            sort_and_unique(ws.bias_tokens);
          }

          for (const int32_t tok : ws.bias_tokens) {
            if (tok >= 0 && static_cast<dim_t>(tok) < vocab_size)
              add_logit_bias(logits, row, static_cast<dim_t>(tok), _bias);
          }
        }
      }
    } catch (...) {
      // Never allow an uncaught exception to escape LogitsProcessor::apply().
    }
  }

}
