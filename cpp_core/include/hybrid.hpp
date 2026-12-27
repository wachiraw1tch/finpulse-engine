#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "bm25.hpp"
#include "hnsw.hpp"

namespace finpulse {

struct HybridResult {
    int doc_id = 0;
    double rrf_score = 0.0;
    double bm25_score = 0.0;
    double vector_score = 0.0;
    int bm25_rank = 0;    // 1-based rank, 0 if not in BM25 candidates
    int vector_rank = 0;  // 1-based rank, 0 if not in HNSW candidates
};

class HybridIndex {
public:
    explicit HybridIndex(size_t dim,
                         double bm25_k1 = 1.5,
                         double bm25_b = 0.75,
                         size_t hnsw_m = 16,
                         size_t ef_construction = 200,
                         size_t ef_search = 50,
                         uint32_t seed = 42)
        : bm25_(bm25_k1, bm25_b),
          hnsw_(dim, hnsw_m, ef_construction, ef_search, seed) {}

    void add_document(int doc_id,
                      const std::string& text,
                      const float* vec,
                      size_t len) {
        // Validate & insert vector first so invalid vectors never leave BM25 out of sync
        hnsw_.add_document(doc_id, vec, len);
        bm25_.add_document(doc_id, text);
    }

    void add_document(int doc_id,
                      const std::string& text,
                      const std::vector<float>& vec) {
        add_document(doc_id, text, vec.data(), vec.size());
    }

    std::vector<HybridResult> search(const std::string& query_text,
                                     const float* query_vec,
                                     size_t len,
                                     int top_k = 10,
                                     int candidate_k = 50,
                                     int ef_search = 0,
                                     double rrf_k = 60.0,
                                     double bm25_weight = 1.0,
                                     double vector_weight = 1.0) const {
        if (len != hnsw_.dim()) {
            throw std::invalid_argument("Query vector dimension mismatch");
        }
        if (rrf_k <= 0.0) {
            throw std::invalid_argument("rrf_k must be > 0");
        }
        if (bm25_weight < 0.0 || vector_weight < 0.0) {
            throw std::invalid_argument("weights must be >= 0");
        }
        if (top_k <= 0 || hnsw_.size() == 0) {
            return {};
        }

        const int fetch_k = std::max(top_k, candidate_k);

        std::vector<SearchResult> bm25_results;
        if (bm25_weight > 0.0) {
            bm25_results = bm25_.search(query_text, fetch_k);
        }

        std::vector<SearchResult> vec_results;
        if (vector_weight > 0.0) {
            vec_results = hnsw_.search(query_vec, len, fetch_k, ef_search);
        }

        struct Acc {
            double rrf_score = 0.0;
            double bm25_score = 0.0;
            double vector_score = 0.0;
            int bm25_rank = 0;
            int vector_rank = 0;
        };

        std::unordered_map<int, Acc> fused;
        fused.reserve(bm25_results.size() + vec_results.size());

        for (size_t i = 0; i < bm25_results.size(); ++i) {
            const auto& r = bm25_results[i];
            const int rank = static_cast<int>(i + 1);
            auto& entry = fused[r.doc_id];
            entry.bm25_score = r.score;
            entry.bm25_rank = rank;
            entry.rrf_score += bm25_weight / (rrf_k + static_cast<double>(rank));
        }

        for (size_t i = 0; i < vec_results.size(); ++i) {
            const auto& r = vec_results[i];
            const int rank = static_cast<int>(i + 1);
            auto& entry = fused[r.doc_id];
            entry.vector_score = r.score;
            entry.vector_rank = rank;
            entry.rrf_score += vector_weight / (rrf_k + static_cast<double>(rank));
        }

        std::vector<HybridResult> results;
        results.reserve(fused.size());
        for (const auto& [doc_id, entry] : fused) {
            results.push_back(HybridResult{
                doc_id,
                entry.rrf_score,
                entry.bm25_score,
                entry.vector_score,
                entry.bm25_rank,
                entry.vector_rank
            });
        }

        const size_t k = std::min(static_cast<size_t>(top_k), results.size());
        std::partial_sort(
            results.begin(),
            results.begin() + static_cast<std::ptrdiff_t>(k),
            results.end(),
            [](const HybridResult& a, const HybridResult& b) {
                if (a.rrf_score != b.rrf_score) {
                    return a.rrf_score > b.rrf_score;
                }
                if (a.bm25_score != b.bm25_score) {
                    return a.bm25_score > b.bm25_score;
                }
                return a.doc_id < b.doc_id;
            }
        );

        results.resize(k);
        return results;
    }

    std::vector<SearchResult> search_bm25(const std::string& query_text, int top_k = 10) const {
        return bm25_.search(query_text, top_k);
    }

    std::vector<SearchResult> search_vector(const float* query_vec,
                                            size_t len,
                                            int top_k = 10,
                                            int ef_search = 0) const {
        return hnsw_.search(query_vec, len, top_k, ef_search);
    }

    size_t size() const noexcept { return hnsw_.size(); }
    size_t dim() const noexcept { return hnsw_.dim(); }
    size_t vocab_size() const noexcept { return bm25_.vocab_size(); }
    int max_level() const noexcept { return hnsw_.max_level(); }

private:
    BM25Index bm25_;
    HNSWIndex hnsw_;
};

}  // namespace finpulse
