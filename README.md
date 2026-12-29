# ctranslate2-glossary-android

A customized build of [OpenNMT/CTranslate2](https://github.com/OpenNMT/CTranslate2) (`v4.8.4`) featuring a stateless `GlossaryLogitsProcessor` for constrained decoding and an Android `arm64-v8a` JNI bridge (`libwmct2.so`) with bundled SentencePiece tokenization.

---

## Features

- **Stateless `GlossaryLogitsProcessor`** ([glossary_logits_processor.h](include/ctranslate2/glossary_logits_processor.h), [glossary_logits_processor.cc](src/glossary_logits_processor.cc))
  - Recomputes term satisfaction and partial-match state directly from `sequences` on every decoding step, making it resilient to beam search reordering and safe across concurrent calls.
  - Supports **logit biasing**, **multi-token suffix forcing**, **alternative target variants**, and **target-prefix offset** handling.
  - Supports **`strict` deadline forcing** with graceful release when remaining decoding budget cannot accommodate unsatisfied entries.
  - Automatically switches from linear scanning to a flat CSR **prefix trie** when the number of glossary entries meets `trie_threshold` (default: `100`).
- **JSON Glossary Loader & Translator Overloads** ([glossary.h](include/ctranslate2/glossary.h), [glossary.cc](src/glossary.cc), [translator.h](include/ctranslate2/translator.h))
  - Fault-tolerant `load_glossary_from_json` parser (returns an empty `GlossaryConfig` on malformed input).
  - Per-batch `glossary` overloads on `Translator::translate_batch` and `Translator::translate_batch_async`, plus `TranslationOptions::glossary_bias` and `TranslationOptions::glossary_strict`.
- **Android `arm64-v8a` JNI Bridge (`libwmct2.so`)** ([native/ctranslate2-jni/](native/ctranslate2-jni/README.md))
  - CPU-only build using Google's `ruy` for INT8/float GEMM (no BLAS, no OpenMP) and static `SentencePiece` (`v0.2.2`) + `Abseil` (`20260526.0`).
  - Targeted for `arm64-v8a` (`-march=armv8.2-a+dotprod+fp16 -mtune=cortex-a76`), Android API 24+, 16 KB page-size alignment (`-Wl,-z,max-page-size=16384`), and `c++_static`.
  - Exports `JNI_OnLoad` and `Ct2Native` bridge methods including `nativeTranslateWithGlossary`.

---

## Repository Additions

| Path | Description |
| --- | --- |
| [include/ctranslate2/glossary.h](include/ctranslate2/glossary.h) | `GlossaryEntry`, `GlossaryConfig`, and `load_glossary_from_json` declarations |
| [src/glossary.cc](src/glossary.cc) | Fault-tolerant `nlohmann::json` glossary payload parser |
| [include/ctranslate2/glossary_logits_processor.h](include/ctranslate2/glossary_logits_processor.h) | Stateless `GlossaryLogitsProcessor` interface and trie structures |
| [src/glossary_logits_processor.cc](src/glossary_logits_processor.cc) | Constrained decoding, suffix forcing, deadline logic, and CSR prefix trie |
| [include/ctranslate2/decoding.h](include/ctranslate2/decoding.h) | `GlossaryOptions` integrated into `DecodingOptions` |
| [src/decoding.cc](src/decoding.cc) | Instantiates `GlossaryLogitsProcessor` and remaps token IDs on cut output layers |
| [include/ctranslate2/translation.h](include/ctranslate2/translation.h) | `glossary_bias` and `glossary_strict` fields on `TranslationOptions` |
| [include/ctranslate2/translator.h](include/ctranslate2/translator.h) | Per-batch `glossary` overloads on `Translator::translate_batch` / `translate_batch_async` |
| [native/ctranslate2-jni/](native/ctranslate2-jni/) | JNI wrapper (`ct2_jni.cpp`), CMake config, `build.sh`, `jni.map`, `stub.c`, and details |
| [tests/glossary_test.cc](tests/glossary_test.cc) | GoogleTest unit tests (`GlossaryTest.*`) |
| [tests/benchmark_glossary.cc](tests/benchmark_glossary.cc) | Microbenchmark (`benchmark_glossary`) |
| [.github/workflows/ci.yml](.github/workflows/ci.yml) | GitHub Actions CI for Linux tests/benchmark and Android `arm64-v8a` JNI build |

---

## Glossary JSON Schema

`load_glossary_from_json` accepts either an object with options or a raw JSON array of entries (single list or per-sentence batch list):

```json
{
  "bias": 10.0,
  "strict": false,
  "trie_threshold": 100,
  "entries": [
    {
      "source_term": "keyboard",
      "target_term": [1234, 5678],
      "variants": [
        [1234, 5679]
      ],
      "case_sensitive": true
    }
  ]
}
```

- **Top-level keys**: `bias` (float, default `10.0`), `strict` (bool, default `false`), `trie_threshold` (unsigned int, default `100`), and one of `sentences`, `entries`, or `glossary` (an array of entry objects for all sentences, or an array of arrays aligned per sentence in the batch).
- **Entry fields**: `target_term` (or `target_ids`) as an integer token-ID array, optional `variants` (array of token-ID arrays), optional `source_term` (string), and optional `case_sensitive` (bool, default `true`).

---

## Building & Testing (Linux CPU)

### Prerequisites

- CMake (`>= 3.18`), Ninja, and a C++17 compiler
- Git submodules for CPU + GoogleTest:

```bash
git submodule update --init --depth 1 \
  third_party/ruy \
  third_party/spdlog \
  third_party/cpu_features \
  third_party/googletest
git -C third_party/ruy submodule update --init --depth 1 third_party/cpuinfo
```

### Build and Run Tests & Benchmark

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF \
  -DWITH_MKL=OFF \
  -DWITH_DNNL=OFF \
  -DWITH_OPENBLAS=OFF \
  -DWITH_RUY=ON \
  -DWITH_CUDA=OFF \
  -DOPENMP_RUNTIME=NONE \
  -DBUILD_CLI=OFF \
  -DBUILD_TESTS=ON

cmake --build build --target ctranslate2_test benchmark_glossary -j"$(nproc)"

./build/tests/ctranslate2_test ./tests/data --gtest_filter="GlossaryTest.*:DecodingTest.*"
./build/tests/benchmark_glossary
```

---

## Building Android JNI (`libwmct2.so`)

For full details on JNI contracts, ABI choices, and SentencePiece/Abseil dependencies, see [native/ctranslate2-jni/README.md](native/ctranslate2-jni/README.md).

### Quick Build (CI / Standalone `arm64-v8a`)

```bash
git submodule update --init --depth 1 third_party/ruy third_party/spdlog
git -C third_party/ruy submodule update --init --depth 1 third_party/cpuinfo

git clone --quiet --depth 1 --branch v0.2.2 \
  https://github.com/google/sentencepiece.git "${TMPDIR:-/tmp}/sentencepiece"
git clone --quiet --depth 1 --branch 20260526.0 \
  https://github.com/abseil/abseil-cpp.git "${TMPDIR:-/tmp}/sentencepiece/third_party/abseil-cpp"

cmake -S native/ctranslate2-jni -B build-android -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-24 \
  -DANDROID_STL=c++_static \
  -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCT2_SRC="$PWD" \
  -DSPM_SRC="${TMPDIR:-/tmp}/sentencepiece"

cmake --build build-android --target wmct2 -j"$(nproc)"
```

### JNI Entry Points (`my.noveldokusha.ct2.Ct2Native`)

- `nativeLoad(String modelDir, int threads): long`
- `nativeFree(long handle): void`
- `nativeEncodeGlossaryTerms(long handle, String[] terms): int[][]`
- `nativeTranslate(long handle, byte[][] texts, String sourceTag, String targetTag, int beam): byte[][]`
- `nativeTranslateWithGlossary(long handle, byte[][] texts, String sourceTag, String targetTag, int beam, String glossaryJson): byte[][]`
- `nativeTranslatePrefixed(long handle, byte[][] texts, String prefix, int beam): byte[][]`

### NoveLA `en -> id` & `zh -> id` Optimizations

- **Indonesian-specific output cut (`ind_Latn`)**: restricts output vocabulary to ASCII Latin, Latin-1 accents, full-width ASCII, and neutral punctuation/numbers/spaces (excluding unrelated extended Latin blocks).
- **Output-layer cut caching (`Engine::active_cuts`)**: reuses the active `Decoder::update_output_layer` projection across paragraphs when `allowed` is unchanged, avoiding repeated ~145 MB weight copies and `ruy` repacks.
- **Clean CJK → Indonesian decoding**: omits raw Chinese Hanzi `source_ids` from `allowed` when `target == "ind_Latn"` (`zho_Hans` / `zho_Hant` → `ind_Latn`), preventing untranslated Hanzi leakage and maximizing output-layer cache hits.
- **CJK-aware length budget & loop guard**: raises `kMaxDecoding` to `512`, uses `3×` source length budget for CJK sources (`2×` otherwise), and applies `repetition_penalty = 1.05f`.

---

## CI Verification Results

Measured in GitHub Actions ([Run #2](https://github.com/AhmadNaruto/ctranslate2-glossary-android/actions/runs/52412160218) on commit `0a36199`, `ubuntu-24.04`):

- **`linux-test-and-bench`**:
  - `GlossaryTest.*:DecodingTest.*`: **6/6 PASSED**
    - `DecodingTest.DisableTokens`
    - `GlossaryTest.JsonLoaderValidAndMalformed`
    - `GlossaryTest.BiasAndSuffixForcingAndSatisfaction`
    - `GlossaryTest.BeamSearchAndTargetPrefixOffset`
    - `GlossaryTest.StrictDeadlineForcingAndGracefulRelease`
    - `GlossaryTest.PrefixTrieForLargeGlossary`
  - `benchmark_glossary` (`beam=4`, `steps=64`, `vocab=12000`):
    - `terms=0`: `0.022364 ms` (`0.355 µs/step`)
    - `terms=1`: `0.040652 ms` (`0.645 µs/step`)
    - `terms=10`: `0.540595 ms` (`8.581 µs/step`)
    - `terms=20`: `1.06724 ms` (`16.940 µs/step`)
    - `terms=100`: `1.39671 ms` (`22.170 µs/step`)
    - `terms=200`: `1.87204 ms` (`29.715 µs/step`)
- **`android-arm64-jni`**:
  - Built stripped `libwmct2.so` (`arm64-v8a`, ~`2.8M`), verified `ELF64` / `AArch64` headers via `llvm-readelf` and exported `Java_my_noveldokusha_ct2_Ct2Native_*` symbols via `llvm-nm -D`.
  - Downloadable artifact: `libwmct2-arm64-v8a` on the CI run page.

---

## Upstream & License

Based on [OpenNMT/CTranslate2](https://github.com/OpenNMT/CTranslate2) (`v4.8.4`), licensed under the [MIT License](LICENSE). See [native/ctranslate2-jni/README.md](native/ctranslate2-jni/README.md) for third-party dependency provenance (`ruy`, `spdlog`, `sentencepiece`, `abseil-cpp`).
