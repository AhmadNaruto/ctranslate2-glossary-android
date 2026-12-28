#include <chrono>
#include <iostream>
#include <vector>

#include "ctranslate2/decoding_utils.h"
#include "ctranslate2/glossary.h"
#include "ctranslate2/glossary_logits_processor.h"
#include "ctranslate2/storage_view.h"

using namespace ctranslate2;

namespace {

  double run_bench(size_t num_terms, dim_t batch_size, dim_t beam_size, dim_t vocab_size, dim_t steps) {
    std::vector<std::vector<GlossaryEntry>> glossary(static_cast<size_t>(batch_size));
    for (dim_t b = 0; b < batch_size; ++b) {
      glossary[b].reserve(num_terms);
      for (size_t i = 0; i < num_terms; ++i) {
        GlossaryEntry e;
        e.source_term = "term_" + std::to_string(i);
        const size_t base = 100 + (i * 5) % static_cast<size_t>(vocab_size - 10);
        e.target_term = {base, base + 1, base + 2};
        e.variants = {{base, base + 1, base + 2}, {base, base + 1, base + 3}};
        e.case_sensitive = true;
        glossary[b].push_back(std::move(e));
      }
    }

    GlossaryLogitsProcessor proc(glossary, /*bias=*/10.0f, /*strict=*/true, /*max_length=*/steps);

    const dim_t rows = batch_size * beam_size;
    StorageView logits({rows, vocab_size}, 0.0f, Device::CPU);
    StorageView sequences({rows, 1}, DataType::INT32, Device::CPU);
    std::vector<dim_t> batch_offset(static_cast<size_t>(batch_size));
    for (dim_t b = 0; b < batch_size; ++b)
      batch_offset[b] = b;

    const auto t0 = std::chrono::steady_clock::now();
    for (dim_t step = 1; step < steps; ++step) {
      sequences.resize({rows, step});
      for (dim_t r = 0; r < rows; ++r)
        sequences.at<int32_t>({r, step - 1}) = static_cast<int32_t>((step * 17 + r) % 90);

      DisableTokens disable_tokens(logits);
      proc.apply(step, logits, disable_tokens, sequences, batch_offset, nullptr);
      disable_tokens.apply();
    }
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
  }

}  // namespace

int main() {
  constexpr dim_t kBatch = 1;
  constexpr dim_t kBeam = 4;
  constexpr dim_t kVocab = 12000;
  constexpr dim_t kSteps = 64;

  for (size_t terms : {0, 1, 10, 20, 100, 200}) {
    const double ms = run_bench(terms, kBatch, kBeam, kVocab, kSteps);
    std::cout << "terms=" << terms << " beam=" << kBeam
              << " steps=" << kSteps << " total_ms=" << ms
              << " per_step_us=" << (ms * 1000.0 / (kSteps - 1)) << "\n";
  }
  return 0;
}
