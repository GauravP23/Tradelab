cmake_minimum_required(VERSION 3.15)
project(tradelab_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_tradelab_cpp metrics.cpp)
target_compile_options(_tradelab_cpp PRIVATE -O3 -Wall -Wextra)
set_target_properties(
    _tradelab_cpp
    PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../tradelab"
)
