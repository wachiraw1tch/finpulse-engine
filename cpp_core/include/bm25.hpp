#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace finpulse {

struct SearchResult {
    int doc_id;
    double score;
};

class BM25Index {
public:
    explicit BM25Index(double k1 = 1.5, double b = 0.75) : k1_(k1), b_(b) {
        if (k1 < 0.0 || b < 0.0 || b > 1.0) {
            throw std::invalid_argument("Invalid BM25 params: require k1 >= 0 and 0 <= b <= 1");
        }
    }

    static std::vector<std::string> tokenize(const std::string& text) {
        std::vector<std::string> tokens;
        std::string current;
        current.reserve(32);

        for (unsigned char ch : text) {
            if (std::isalnum(ch)) {
                current.push_back(static_cast<char>(std::tolower(ch)));
            } else if (!current.empty()) {
                tokens.push_back(std::move(current));
                current.clear();
            }
        }
        if (!current.empty()) {
            tokens.push_back(std::move(current));
        }
        return tokens;
    }

    void add_document(int doc_id, const std::string& text) {
        if (external_to_internal_.find(doc_id) != external_to_internal_.end()) {
            throw std::invalid_argument("Duplicate doc_id: " + std::to_string(doc_id));
        }

        const auto tokens = tokenize(text);
        const uint32_t internal_id = static_cast<uint32_t>(internal_to_external_.size());
        const uint32_t doc_len = static_cast<uint32_t>(tokens.size());

        external_to_internal_[doc_id] = internal_id;
        internal_to_external_.push_back(doc_id);
        doc_lengths_.push_back(doc_len);
        total_doc_length_ += doc_len;

        std::unordered_map<std::string, uint32_t> term_freqs;
        term_freqs.reserve(tokens.size());
        for (const auto& token : tokens) {
            ++term_freqs[token];
        }

        for (const auto& [term, tf] : term_freqs) {
            inverted_index_[term].push_back(Posting{internal_id, tf});
        }
    }

    std::vector<SearchResult> search(const std::string& query, int top_k = 10) const {
        if (top_k <= 0 || internal_to_external_.empty()) {
            return {};
        }

        const auto query_tokens = tokenize(query);
        if (query_tokens.empty()) {
            return {};
        }

        const double num_docs = static_cast<double>(internal_to_external_.size());
        const double avgdl = static_cast<double>(total_doc_length_) / num_docs;
        if (avgdl == 0.0) {
            return {};
        }

        std::unordered_map<uint32_t, double> scores;

        for (const auto& term : query_tokens) {
            const auto it = inverted_index_.find(term);
            if (it == inverted_index_.end()) {
                continue;
            }

            const auto& postings = it->second;
            const double df = static_cast<double>(postings.size());
            const double idf = std::log(1.0 + (num_docs - df + 0.5) / (df + 0.5));

            for (const auto& posting : postings) {
                const double tf = static_cast<double>(posting.tf);
                const double dl = static_cast<double>(doc_lengths_[posting.internal_id]);
                const double denom = tf + k1_ * (1.0 - b_ + b_ * (dl / avgdl));
                scores[posting.internal_id] += idf * ((tf * (k1_ + 1.0)) / denom);
            }
        }

        std::vector<SearchResult> results;
        results.reserve(scores.size());
        for (const auto& [internal_id, score] : scores) {
            results.push_back(SearchResult{internal_to_external_[internal_id], score});
        }

        const size_t k = std::min(static_cast<size_t>(top_k), results.size());
        std::partial_sort(
            results.begin(),
            results.begin() + static_cast<std::ptrdiff_t>(k),
            results.end(),
            [](const SearchResult& a, const SearchResult& b) {
                if (a.score != b.score) {
                    return a.score > b.score;
                }
                return a.doc_id < b.doc_id;
            }
        );

        results.resize(k);
        return results;
    }

    size_t size() const noexcept { return internal_to_external_.size(); }
    size_t vocab_size() const noexcept { return inverted_index_.size(); }

private:
    struct Posting {
        uint32_t internal_id;
        uint32_t tf;
    };

    double k1_;
    double b_;
    uint64_t total_doc_length_ = 0;

    std::unordered_map<int, uint32_t> external_to_internal_;
    std::vector<int> internal_to_external_;
    std::vector<uint32_t> doc_lengths_;
    std::unordered_map<std::string, std::vector<Posting>> inverted_index_;
};

}  // namespace finpulse
