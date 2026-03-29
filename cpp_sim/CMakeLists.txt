cmake_minimum_required(VERSION 3.16)
project(gal_sim_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(gal_sim
    src/main.cpp
    src/sim_core.cpp
)

target_include_directories(gal_sim PRIVATE src)

# o3
target_compile_options(gal_sim PRIVATE -O3)