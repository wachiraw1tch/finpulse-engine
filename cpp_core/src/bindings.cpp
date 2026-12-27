#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string>

#include "bm25.hpp"
#include "hnsw.hpp"
#include "hybrid.hpp"

namespace py = pybind11;
using finpulse::BM25Index;
using finpulse::HNSWIndex;
using finpulse::HybridIndex;
using finpulse::HybridResult;
using finpulse::SearchResult;

PYBIND11_MODULE(finpulse_core, m) {
    m.doc() = "FinPulse C++20 Hybrid Search Engine (BM25 + HNSW + RRF)";

    py::class_<SearchResult>(m, "SearchResult")
        .def_readonly("doc_id", &SearchResult::doc_id)
        .def_readonly("score", &SearchResult::score)
        .def("__repr__", [](const SearchResult& r) {
            return "SearchResult(doc_id=" + std::to_string(r.doc_id) +
                   ", score=" + std::to_string(r.score) + ")";
        });

    py::class_<HybridResult>(m, "HybridResult")
        .def_readonly("doc_id", &HybridResult::doc_id)
        .def_readonly("rrf_score", &HybridResult::rrf_score)
        .def_readonly("bm25_score", &HybridResult::bm25_score)
        .def_readonly("vector_score", &HybridResult::vector_score)
        .def_readonly("bm25_rank", &HybridResult::bm25_rank)
        .def_readonly("vector_rank", &HybridResult::vector_rank)
        .def("__repr__", [](const HybridResult& r) {
            return "HybridResult(doc_id=" + std::to_string(r.doc_id) +
                   ", rrf=" + std::to_string(r.rrf_score) +
                   ", bm25_rank=" + std::to_string(r.bm25_rank) +
                   ", vec_rank=" + std::to_string(r.vector_rank) + ")";
        });

    py::class_<BM25Index>(m, "BM25Index")
        .def(py::init<double, double>(), py::arg("k1") = 1.5, py::arg("b") = 0.75)
        .def("add_document", &BM25Index::add_document,
             py::arg("doc_id"), py::arg("text"))
        .def("search", &BM25Index::search,
             py::arg("query"), py::arg("top_k") = 10,
             py::call_guard<py::gil_scoped_release>())
        .def("size", &BM25Index::size)
        .def("vocab_size", &BM25Index::vocab_size)
        .def_static("tokenize", &BM25Index::tokenize, py::arg("text"));

    py::class_<HNSWIndex>(m, "HNSWIndex")
        .def(py::init<size_t, size_t, size_t, size_t, uint32_t>(),
             py::arg("dim"),
             py::arg("m") = 16,
             py::arg("ef_construction") = 200,
             py::arg("ef_search") = 50,
             py::arg("seed") = 42)
        .def("add_document", [](HNSWIndex& self, int doc_id,
                                py::array_t<float, py::array::c_style | py::array::forcecast> vec) {
            py::buffer_info info = vec.request();
            if (info.ndim != 1) {
                throw std::invalid_argument("Vector must be 1-dimensional");
            }
            self.add_document(doc_id, static_cast<const float*>(info.ptr),
                              static_cast<size_t>(info.shape[0]));
        }, py::arg("doc_id"), py::arg("vector"))
        .def("search", [](const HNSWIndex& self,
                          py::array_t<float, py::array::c_style | py::array::forcecast> query,
                          int top_k,
                          int ef_search) {
            py::buffer_info info = query.request();
            if (info.ndim != 1) {
                throw std::invalid_argument("Query vector must be 1-dimensional");
            }
            const float* ptr = static_cast<const float*>(info.ptr);
            const size_t n = static_cast<size_t>(info.shape[0]);
            py::gil_scoped_release release;
            return self.search(ptr, n, top_k, ef_search);
        }, py::arg("query"), py::arg("top_k") = 10, py::arg("ef_search") = 0)
        .def("size", &HNSWIndex::size)
        .def("dim", &HNSWIndex::dim)
        .def("max_level", &HNSWIndex::max_level);

    py::class_<HybridIndex>(m, "HybridIndex")
        .def(py::init<size_t, double, double, size_t, size_t, size_t, uint32_t>(),
             py::arg("dim"),
             py::arg("bm25_k1") = 1.5,
             py::arg("bm25_b") = 0.75,
             py::arg("hnsw_m") = 16,
             py::arg("ef_construction") = 200,
             py::arg("ef_search") = 50,
             py::arg("seed") = 42)
        .def("add_document", [](HybridIndex& self, int doc_id,
                                const std::string& text,
                                py::array_t<float, py::array::c_style | py::array::forcecast> vec) {
            py::buffer_info info = vec.request();
            if (info.ndim != 1) {
                throw std::invalid_argument("Vector must be 1-dimensional");
            }
            self.add_document(doc_id, text, static_cast<const float*>(info.ptr),
                              static_cast<size_t>(info.shape[0]));
        }, py::arg("doc_id"), py::arg("text"), py::arg("vector"))
        .def("search", [](const HybridIndex& self,
                          const std::string& query_text,
                          py::array_t<float, py::array::c_style | py::array::forcecast> query_vec,
                          int top_k,
                          int candidate_k,
                          int ef_search,
                          double rrf_k,
                          double bm25_weight,
                          double vector_weight) {
            py::buffer_info info = query_vec.request();
            if (info.ndim != 1) {
                throw std::invalid_argument("Query vector must be 1-dimensional");
            }
            const float* ptr = static_cast<const float*>(info.ptr);
            const size_t n = static_cast<size_t>(info.shape[0]);
            py::gil_scoped_release release;
            return self.search(query_text, ptr, n, top_k, candidate_k,
                               ef_search, rrf_k, bm25_weight, vector_weight);
        },
             py::arg("query_text"),
             py::arg("query_vector"),
             py::arg("top_k") = 10,
             py::arg("candidate_k") = 50,
             py::arg("ef_search") = 0,
             py::arg("rrf_k") = 60.0,
             py::arg("bm25_weight") = 1.0,
             py::arg("vector_weight") = 1.0)
        .def("search_bm25", &HybridIndex::search_bm25,
             py::arg("query_text"), py::arg("top_k") = 10,
             py::call_guard<py::gil_scoped_release>())
        .def("search_vector", [](const HybridIndex& self,
                                 py::array_t<float, py::array::c_style | py::array::forcecast> query_vec,
                                 int top_k,
                                 int ef_search) {
            py::buffer_info info = query_vec.request();
            if (info.ndim != 1) {
                throw std::invalid_argument("Query vector must be 1-dimensional");
            }
            const float* ptr = static_cast<const float*>(info.ptr);
            const size_t n = static_cast<size_t>(info.shape[0]);
            py::gil_scoped_release release;
            return self.search_vector(ptr, n, top_k, ef_search);
        }, py::arg("query_vector"), py::arg("top_k") = 10, py::arg("ef_search") = 0)
        .def("size", &HybridIndex::size)
        .def("dim", &HybridIndex::dim)
        .def("vocab_size", &HybridIndex::vocab_size)
        .def("max_level", &HybridIndex::max_level);
}
