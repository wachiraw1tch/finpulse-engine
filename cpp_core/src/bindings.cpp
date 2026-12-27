#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "bm25.hpp"

namespace py = pybind11;
using finpulse::BM25Index;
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
}
