#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "bm25.hpp"

namespace finpulse {

class HNSWIndex {
public:
    explicit HNSWIndex(size_t dim,
                       size_t m = 16,
                       size_t ef_construction = 200,
                       size_t ef_search = 50,
                       uint32_t seed = 42)
        : dim_(dim),
          m_max_(m),
          m_max0_(m * 2),
          ef_construction_(ef_construction),
          ef_search_(ef_search),
          rng_(seed),
          uniform_(0.0, 1.0) {
        if (dim_ == 0) {
            throw std::invalid_argument("dim must be > 0");
        }
        if (m_max_ < 2) {
            throw std::invalid_argument("m must be >= 2");
        }
        if (ef_construction_ == 0 || ef_search_ == 0) {
            throw std::invalid_argument("ef_construction and ef_search must be > 0");
        }
        level_mult_ = 1.0 / std::log(static_cast<double>(m_max_));
    }

    void add_document(int doc_id, const float* data, size_t len) {
        if (len != dim_) {
            throw std::invalid_argument("Vector dimension mismatch");
        }
        if (external_to_internal_.find(doc_id) != external_to_internal_.end()) {
            throw std::invalid_argument("Duplicate doc_id: " + std::to_string(doc_id));
        }

        // Validate and L2-normalize before mutating index state
        std::vector<float> normalized(dim_);
        normalize_into(data, normalized.data());

        const uint32_t internal_id = static_cast<uint32_t>(internal_to_external_.size());
        const int node_level = sample_level();

        vectors_.insert(vectors_.end(), normalized.begin(), normalized.end());
        external_to_internal_[doc_id] = internal_id;
        internal_to_external_.push_back(doc_id);
        neighbors_.emplace_back(static_cast<size_t>(node_level) + 1);

        if (internal_id == 0) {
            entry_point_ = 0;
            max_level_ = node_level;
            return;
        }

        const float* query_ptr = vec_ptr(internal_id);
        uint32_t curr_obj = entry_point_;
        float curr_dist = cosine_distance(query_ptr, vec_ptr(curr_obj));

        // Phase 1: greedy descent on upper layers above node_level
        for (int lc = max_level_; lc > node_level; --lc) {
            auto [next_obj, next_dist] = search_layer_greedy(query_ptr, curr_obj, curr_dist, lc);
            curr_obj = next_obj;
            curr_dist = next_dist;
        }

        // Phase 2: beam search and bidirectional link creation
        const int top_connect = std::min(max_level_, node_level);
        for (int lc = top_connect; lc >= 0; --lc) {
            std::vector<DistNode> candidates = search_layer(query_ptr, curr_obj, ef_construction_, lc);
            if (!candidates.empty()) {
                curr_obj = candidates.front().second;
            }

            const size_t layer_max_m = (lc == 0) ? m_max0_ : m_max_;
            std::vector<uint32_t> selected = select_neighbors_heuristic(candidates, layer_max_m);
            neighbors_[internal_id][static_cast<size_t>(lc)] = selected;

            for (uint32_t nb : selected) {
                auto& nb_list = neighbors_[nb][static_cast<size_t>(lc)];
                nb_list.push_back(internal_id);
                if (nb_list.size() > layer_max_m) {
                    std::vector<DistNode> nb_cands;
                    nb_cands.reserve(nb_list.size());
                    const float* nb_vec = vec_ptr(nb);
                    for (uint32_t other : nb_list) {
                        nb_cands.emplace_back(cosine_distance(nb_vec, vec_ptr(other)), other);
                    }
                    std::sort(nb_cands.begin(), nb_cands.end());
                    nb_list = select_neighbors_heuristic(nb_cands, layer_max_m);
                }
            }
        }

        if (node_level > max_level_) {
            max_level_ = node_level;
            entry_point_ = internal_id;
        }
    }

    void add_document(int doc_id, const std::vector<float>& vec) {
        add_document(doc_id, vec.data(), vec.size());
    }

    std::vector<SearchResult> search(const float* data,
                                     size_t len,
                                     int top_k = 10,
                                     int ef_search = 0) const {
        if (len != dim_) {
            throw std::invalid_argument("Query vector dimension mismatch");
        }
        if (top_k <= 0 || internal_to_external_.empty()) {
            return {};
        }

        std::vector<float> query(dim_);
        normalize_into(data, query.data());

        uint32_t curr_obj = entry_point_;
        float curr_dist = cosine_distance(query.data(), vec_ptr(curr_obj));

        for (int lc = max_level_; lc > 0; --lc) {
            auto [next_obj, next_dist] = search_layer_greedy(query.data(), curr_obj, curr_dist, lc);
            curr_obj = next_obj;
            curr_dist = next_dist;
        }

        const size_t k = static_cast<size_t>(top_k);
        const size_t ef = std::max(ef_search > 0 ? static_cast<size_t>(ef_search) : ef_search_, k);
        std::vector<DistNode> closest = search_layer(query.data(), curr_obj, ef, 0);

        const size_t result_count = std::min(k, closest.size());
        std::vector<SearchResult> results;
        results.reserve(result_count);
        for (size_t i = 0; i < result_count; ++i) {
            const float sim = 1.0f - closest[i].first;
            results.push_back(SearchResult{
                internal_to_external_[closest[i].second],
                static_cast<double>(sim)
            });
        }
        return results;
    }

    std::vector<SearchResult> search(const std::vector<float>& query,
                                     int top_k = 10,
                                     int ef_search = 0) const {
        return search(query.data(), query.size(), top_k, ef_search);
    }

    size_t size() const noexcept { return internal_to_external_.size(); }
    size_t dim() const noexcept { return dim_; }
    int max_level() const noexcept { return max_level_; }

private:
    using DistNode = std::pair<float, uint32_t>;

    struct VisitedSet {
        std::vector<uint32_t> tags;
        uint32_t cur_tag = 1;

        void prepare(size_t n) {
            if (tags.size() < n) {
                tags.resize(n, 0);
            }
            ++cur_tag;
            if (cur_tag == 0) {
                std::fill(tags.begin(), tags.end(), 0);
                cur_tag = 1;
            }
        }

        bool visited(uint32_t id) const noexcept { return tags[id] == cur_tag; }
        void mark(uint32_t id) noexcept { tags[id] = cur_tag; }
    };

    void normalize_into(const float* src, float* dst) const {
        double norm_sq = 0.0;
        for (size_t i = 0; i < dim_; ++i) {
            norm_sq += static_cast<double>(src[i]) * static_cast<double>(src[i]);
        }
        if (!(norm_sq > 0.0) || !std::isfinite(norm_sq)) {
            throw std::invalid_argument("Vector must be finite with non-zero norm");
        }
        const float inv_norm = static_cast<float>(1.0 / std::sqrt(norm_sq));
        for (size_t i = 0; i < dim_; ++i) {
            dst[i] = src[i] * inv_norm;
        }
    }

    const float* vec_ptr(uint32_t internal_id) const noexcept {
        return vectors_.data() + static_cast<size_t>(internal_id) * dim_;
    }

    float cosine_distance(const float* a, const float* b) const noexcept {
        float dot = 0.0f;
        for (size_t i = 0; i < dim_; ++i) {
            dot += a[i] * b[i];
        }
        return std::max(0.0f, 1.0f - dot);
    }

    int sample_level() {
        double u = uniform_(rng_);
        if (u < 1e-12) {
            u = 1e-12;
        }
        return static_cast<int>(-std::log(u) * level_mult_);
    }

    std::pair<uint32_t, float> search_layer_greedy(const float* query,
                                                   uint32_t entry,
                                                   float entry_dist,
                                                   int layer) const noexcept {
        uint32_t curr = entry;
        float curr_dist = entry_dist;
        bool improved = true;

        while (improved) {
            improved = false;
            const auto& adj = neighbors_[curr][static_cast<size_t>(layer)];
            for (uint32_t nb : adj) {
                const float d = cosine_distance(query, vec_ptr(nb));
                if (d < curr_dist) {
                    curr_dist = d;
                    curr = nb;
                    improved = true;
                }
            }
        }
        return {curr, curr_dist};
    }

    // Returns candidates sorted ascending by distance (closest first)
    std::vector<DistNode> search_layer(const float* query,
                                       uint32_t entry,
                                       size_t ef,
                                       int layer) const {
        thread_local VisitedSet visited;
        visited.prepare(internal_to_external_.size());
        visited.mark(entry);

        const float entry_dist = cosine_distance(query, vec_ptr(entry));
        std::priority_queue<DistNode, std::vector<DistNode>, std::greater<DistNode>> candidates;
        std::priority_queue<DistNode> results;

        candidates.emplace(entry_dist, entry);
        results.emplace(entry_dist, entry);

        const size_t l = static_cast<size_t>(layer);
        while (!candidates.empty()) {
            const DistNode curr = candidates.top();
            candidates.pop();

            if (curr.first > results.top().first && results.size() >= ef) {
                break;
            }

            const auto& adj = neighbors_[curr.second][l];
            for (uint32_t nb : adj) {
                if (visited.visited(nb)) {
                    continue;
                }
                visited.mark(nb);

                const float d = cosine_distance(query, vec_ptr(nb));
                if (results.size() < ef || d < results.top().first) {
                    candidates.emplace(d, nb);
                    results.emplace(d, nb);
                    if (results.size() > ef) {
                        results.pop();
                    }
                }
            }
        }

        std::vector<DistNode> out;
        out.reserve(results.size());
        while (!results.empty()) {
            out.push_back(results.top());
            results.pop();
        }
        std::reverse(out.begin(), out.end());
        return out;
    }

    // Algorithm 4 (keepPrunedConnections = true): promotes angular diversity
    std::vector<uint32_t> select_neighbors_heuristic(const std::vector<DistNode>& candidates,
                                                     size_t max_m) const {
        std::vector<uint32_t> selected;
        selected.reserve(max_m);
        std::vector<uint32_t> discarded;

        for (const auto& [dist_to_base, cand_id] : candidates) {
            if (selected.size() >= max_m) {
                break;
            }
            const float* cand_vec = vec_ptr(cand_id);
            bool good = true;
            for (uint32_t sel_id : selected) {
                if (cosine_distance(cand_vec, vec_ptr(sel_id)) < dist_to_base) {
                    good = false;
                    break;
                }
            }
            if (good) {
                selected.push_back(cand_id);
            } else {
                discarded.push_back(cand_id);
            }
        }

        for (uint32_t d_id : discarded) {
            if (selected.size() >= max_m) {
                break;
            }
            selected.push_back(d_id);
        }
        return selected;
    }

    size_t dim_;
    size_t m_max_;
    size_t m_max0_;
    size_t ef_construction_;
    size_t ef_search_;
    double level_mult_ = 0.0;

    std::mt19937 rng_;
    std::uniform_real_distribution<double> uniform_;

    int max_level_ = -1;
    uint32_t entry_point_ = 0;

    std::vector<float> vectors_;
    std::unordered_map<int, uint32_t> external_to_internal_;
    std::vector<int> internal_to_external_;
    std::vector<std::vector<std::vector<uint32_t>>> neighbors_;
};

}  // namespace finpulse
