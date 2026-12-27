cmake_minimum_required(VERSION 3.18)
project(finpulse_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(VENV_PYTHON "${CMAKE_SOURCE_DIR}/../.venv/Scripts/python.exe")
if(EXISTS "${VENV_PYTHON}")
    set(Python_EXECUTABLE "${VENV_PYTHON}")
    execute_process(
        COMMAND "${VENV_PYTHON}" -m pybind11 --cmakedir
        OUTPUT_VARIABLE pybind11_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
endif()

set(PYBIND11_FINDPYTHON ON)
find_package(Python COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(finpulse_core src/bindings.cpp)
target_include_directories(finpulse_core PRIVATE "${CMAKE_SOURCE_DIR}/include")

set_target_properties(finpulse_core PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/.."
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_SOURCE_DIR}/.."
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/.."
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_SOURCE_DIR}/.."
)

if(MSVC)
    target_compile_options(finpulse_core PRIVATE /O2 /W4)
else()
    target_compile_options(finpulse_core PRIVATE -O3 -Wall -Wextra)
endif()
