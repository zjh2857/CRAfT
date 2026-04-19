cmake_minimum_required(VERSION 3.12)
project(SealBenchmark)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(SEAL REQUIRED) #       SEAL     
find_package(OpenMP REQUIRED) 

add_executable(benchmark_seal bfvsin.cpp)
target_link_libraries(benchmark_seal SEAL::seal     OpenMP::OpenMP_CXX )
