
cmake_minimum_required(VERSION 3.22)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

project(HaChiMi)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED TRUE)


find_package(SEAL REQUIRED)
find_package(Threads REQUIRED) 
find_package(OpenMP REQUIRED) 


# set(Torch_DIR "$ENV{HOME}/libtorch/share/cmake/Torch/")
# find_package(Torch REQUIRED)


add_library(P2PCore SHARED
    src/utils.cpp
    src/network.cpp
    src/server.cpp
    src/seeder.cpp
    src/leecher.cpp
)

target_include_directories(P2PCore PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    # "$ENV{HOME}/libtorch/include" # Torch include
)

target_link_libraries(P2PCore PUBLIC 
    SEAL::seal 
    Threads::Threads
    OpenMP::OpenMP_CXX 
    # ${TORCH_LIBRARIES}
)


add_executable(p2p src/main.cpp)

target_link_libraries(p2p PRIVATE P2PCore)

set_target_properties(p2p PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")