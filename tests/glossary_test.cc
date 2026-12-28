#include <ctranslate2/decoding_utils.h>
#include <ctranslate2/glossary.h>
#include <ctranslate2/glossary_logits_processor.h>

#include "test_utils.h"

namespace {

  std::vector<size_t> disabled_tokens_for_row(StorageView& logits,
                                              DisableTokens& disable_tokens,
                                              dim_t row) {
    disable_tokens.apply();
    std::vector<size_t> disabled;
    const dim_t vocab_size = logits.dim(1);
    for (dim_t t = 0; t < vocab_size; ++t) {
      if (logits.at<float>({row, t}) < -1e30f)
        disabled.push_back(static_cast<size_t>(t));
    }
    return disabled;
  }

}  // namespace

TEST(GlossaryTest, JsonLoaderValidAndMalformed) {
  const std::string json = R"({
    "bias": 12.5,
    "strict": true,
    "trie_threshold": 50,
    "entries": [
      {
        "source_term": "New York",
        "target_term": [10, 20],
        "variants": [[10, 20], [10, 20, 30]],
        "case_sensitive": false
      }
    ]
  })";

  const GlossaryConfig cfg = load_glossary_from_json(json);
  EXPECT_FLOAT_EQ(cfg.bias, 12.5f);
  EXPECT_TRUE(cfg.strict);
  EXPECT_EQ(cfg.trie_threshold, 50u);
  ASSERT_EQ(cfg.entries.size(), 1u);
  ASSERT_EQ(cfg.entries[0].size(), 1u);
  EXPECT_EQ(cfg.entries[0][0].source_term, "New York");
  assert_vector_eq(cfg.entries[0][0].target_term, std::vector<size_t>{10, 20});
  ASSERT_EQ(cfg.entries[0][0].variants.size(), 2u);
  EXPECT_FALSE(cfg.entries[0][0].case_sensitive);

  // Malformed JSON must fail gracefully without throwing.
  const GlossaryConfig bad = load_glossary_from_json("{invalid json");
  EXPECT_TRUE(bad.entries.empty());
  const GlossaryConfig empty = load_glossary_from_json("");
  EXPECT_TRUE(empty.entries.empty());
}

TEST(GlossaryTest, BiasAndSuffixForcingAndSatisfaction) {
  GlossaryEntry entry;
  entry.source_term = "New York";
  entry.target_term = {4, 5};
  entry.variants = {{4, 5}, {4, 5, 6}};
  entry.case_sensitive = true;

  GlossaryLogitsProcessor proc({{entry}}, /*bias=*/10.0f, /*strict=*/false, /*max_length=*/16);
  const std::vector<dim_t> batch_offset{0};

  // Step 0: no history -> soft bias +10.0f on token 4 (deduplicated across variants).
  {
    StorageView logits({1, 10}, 0.0f, Device::CPU);
    DisableTokens disable_tokens(logits);
    StorageView sequences(DataType::INT32, Device::CPU);
    proc.apply(0, logits, disable_tokens, sequences, batch_offset, nullptr);
    disable_tokens.apply();
    EXPECT_FLOAT_EQ(logits.at<float>({0, 4}), 10.0f);
    EXPECT_FLOAT_EQ(logits.at<float>({0, 5}), 0.0f);
  }

  // Step 1: history ends with [4] -> forces token 5 by disabling all other tokens.
  {
    StorageView logits({1, 10}, 0.0f, Device::CPU);
    DisableTokens disable_tokens(logits);
    StorageView sequences({1, 1}, std::vector<int32_t>{4}, Device::CPU);
    proc.apply(1, logits, disable_tokens, sequences, batch_offset, nullptr);
    const auto disabled = disabled_tokens_for_row(logits, disable_tokens, 0);
    ASSERT_EQ(disabled.size(), 9u);
    EXPECT_FLOAT_EQ(logits.at<float>({0, 5}), 0.0f);
  }

  // Step 2: history [4, 5] satisfies entry -> does NOT force [6] and adds no bias.
  {
    StorageView logits({1, 10}, 0.0f, Device::CPU);
    DisableTokens disable_tokens(logits);
    StorageView sequences({1, 2}, std::vector<int32_t>{4, 5}, Device::CPU);
    proc.apply(2, logits, disable_tokens, sequences, batch_offset, nullptr);
    const auto disabled = disabled_tokens_for_row(logits, disable_tokens, 0);
    EXPECT_TRUE(disabled.empty());
    EXPECT_FLOAT_EQ(logits.at<float>({0, 4}), 0.0f);
    EXPECT_FLOAT_EQ(logits.at<float>({0, 6}), 0.0f);
  }
}

TEST(GlossaryTest, BeamSearchAndTargetPrefixOffset) {
  GlossaryEntry entry;
  entry.source_term = "Novela";
  entry.target_term = {7, 8};
  entry.case_sensitive = true;

  GlossaryLogitsProcessor proc({{entry}}, /*bias=*/10.0f, /*strict=*/false, /*max_length=*/16);
  const std::vector<dim_t> batch_offset{0};
  const std::vector<std::vector<size_t>> prefix{{2}};  // e.g. target language tag (sample_begin = 1)

  // Step 0 < sample_begin(1): prefix step must not be modified.
  {
    StorageView logits({1, 12}, 0.0f, Device::CPU);
    DisableTokens disable_tokens(logits);
    StorageView sequences(DataType::INT32, Device::CPU);
    proc.apply(0, logits, disable_tokens, sequences, batch_offset, &prefix);
    disable_tokens.apply();
    EXPECT_FLOAT_EQ(logits.at<float>({0, 7}), 0.0f);
  }

  // Step 2 with beam_size=2: beam 0 generated [2, 7] (partial match -> force 8),
  // beam 1 generated [2, 3] (no match -> bias 7).
  {
    StorageView logits({2, 12}, 0.0f, Device::CPU);
    DisableTokens disable_tokens(logits);
    StorageView sequences({2, 2}, std::vector<int32_t>{2, 7, 2, 3}, Device::CPU);
    proc.apply(2, logits, disable_tokens, sequences, batch_offset, &prefix);
    disable_tokens.apply();
    EXPECT_FLOAT_EQ(logits.at<float>({0, 8}), 0.0f);
    EXPECT_LT(logits.at<float>({0, 7}), -1e30f);
    EXPECT_FLOAT_EQ(logits.at<float>({1, 7}), 10.0f);
    EXPECT_FLOAT_EQ(logits.at<float>({1, 8}), 0.0f);
  }
}

TEST(GlossaryTest, StrictDeadlineForcingAndGracefulRelease) {
  GlossaryEntry entry;
  entry.source_term = "Term";
  entry.target_term = {5, 6};

  const dim_t max_length = 4;
  GlossaryLogitsProcessor proc({{entry}}, /*bias=*/10.0f, /*strict=*/true, max_length);
  const std::vector<dim_t> batch_offset{0};

  // At step=2 (remaining_steps=2 == min_len=2): deadline forcing forces token 5.
  {
    StorageView logits({1, 10}, 0.0f, Device::CPU);
    DisableTokens disable_tokens(logits);
    StorageView sequences({1, 2}, std::vector<int32_t>{1, 2}, Device::CPU);
    proc.apply(2, logits, disable_tokens, sequences, batch_offset, nullptr);
    const auto disabled = disabled_tokens_for_row(logits, disable_tokens, 0);
    ASSERT_EQ(disabled.size(), 9u);
    EXPECT_FLOAT_EQ(logits.at<float>({0, 5}), 0.0f);
  }

  // At step=3 (remaining_steps=1 < min_len=2): impossible to finish -> release gracefully.
  {
    StorageView logits({1, 10}, 0.0f, Device::CPU);
    DisableTokens disable_tokens(logits);
    StorageView sequences({1, 3}, std::vector<int32_t>{1, 2, 3}, Device::CPU);
    proc.apply(3, logits, disable_tokens, sequences, batch_offset, nullptr);
    const auto disabled = disabled_tokens_for_row(logits, disable_tokens, 0);
    EXPECT_TRUE(disabled.empty());
  }

  // Out-of-bounds token ID in glossary must fail gracefully without crashing.
  GlossaryEntry bad_entry;
  bad_entry.target_term = {99999, 100000};
  GlossaryLogitsProcessor bad_proc({{bad_entry}}, 10.0f, true, 4);
  StorageView logits({1, 10}, 0.0f, Device::CPU);
  DisableTokens disable_tokens(logits);
  StorageView sequences({1, 2}, std::vector<int32_t>{1, 2}, Device::CPU);
  bad_proc.apply(2, logits, disable_tokens, sequences, batch_offset, nullptr);
  EXPECT_TRUE(disabled_tokens_for_row(logits, disable_tokens, 0).empty());
}

TEST(GlossaryTest, PrefixTrieForLargeGlossary) {
  std::vector<GlossaryEntry> entries;
  entries.reserve(150);
  for (size_t i = 0; i < 150; ++i) {
    GlossaryEntry e;
    e.source_term = "t" + std::to_string(i);
    e.target_term = {100 + i, 300 + i};
    entries.push_back(std::move(e));
  }

  GlossaryLogitsProcessor proc({entries}, /*bias=*/10.0f, /*strict=*/false, /*max_length=*/32, true, /*trie_threshold=*/100);
  const std::vector<dim_t> batch_offset{0};

  // History ends with 105 -> trie matches edge 105 and forces 305.
  StorageView logits({1, 500}, 0.0f, Device::CPU);
  DisableTokens disable_tokens(logits);
  StorageView sequences({1, 2}, std::vector<int32_t>{1, 105}, Device::CPU);
  proc.apply(2, logits, disable_tokens, sequences, batch_offset, nullptr);
  const auto disabled = disabled_tokens_for_row(logits, disable_tokens, 0);
  ASSERT_EQ(disabled.size(), 499u);
  EXPECT_FLOAT_EQ(logits.at<float>({0, 305}), 0.0f);
}
