# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.20)
project(mxl-gpu VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

option(MXL_GPU_BUILD_TESTS "Build the protocol tests" ON)
option(MXL_GPU_BUILD_AGENT "Build mxl-gpu-agent and the test tools (needs libmxl)" ON)

include(GNUInstallDirs)
find_package(Threads REQUIRED)

# libmxl-gpu: no link dependency on libmxl or libcuda (both loaded at run time).
add_library(mxl-gpu SHARED src/reader.cpp src/writer.cpp src/hostdemand.cpp src/cuda.cpp)
target_include_directories(mxl-gpu
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/cuda/include)
target_compile_options(mxl-gpu PRIVATE -Wall -Wextra -Wno-missing-field-initializers -fvisibility=hidden)
target_link_libraries(mxl-gpu PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
set_target_properties(mxl-gpu PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
add_library(mxl-gpu::mxl-gpu ALIAS mxl-gpu)

install(TARGETS mxl-gpu EXPORT mxl-gpu-targets LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/mxl-gpu DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT mxl-gpu-targets NAMESPACE mxl-gpu:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/mxl-gpu)
include(CMakePackageConfigHelpers)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/mxl-gpu-config.cmake "include(\${CMAKE_CURRENT_LIST_DIR}/mxl-gpu-targets.cmake)\n")
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/mxl-gpu-config-version.cmake COMPATIBILITY SameMinorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/mxl-gpu-config.cmake ${CMAKE_CURRENT_BINARY_DIR}/mxl-gpu-config-version.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/mxl-gpu)

if(MXL_GPU_BUILD_TESTS)
    enable_testing()
    add_executable(protocol-tests tests/protocol.cpp)
    target_link_libraries(protocol-tests PRIVATE mxl-gpu Threads::Threads)
    add_test(NAME protocol COMMAND protocol-tests)
endif()

if(MXL_GPU_BUILD_AGENT)
    find_package(mxl CONFIG QUIET)
    if(mxl_FOUND)
        add_executable(mxl-gpu-agent agent/main.cpp)
        target_include_directories(mxl-gpu-agent PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/cuda/include src)
        target_link_libraries(mxl-gpu-agent PRIVATE mxl-gpu mxl::mxl Threads::Threads ${CMAKE_DL_LIBS})
        target_compile_definitions(mxl-gpu-agent PRIVATE MXL_GPU_AGENT_VERSION="${PROJECT_VERSION}")
        add_executable(mxl-gpu-test tools/test_main.cpp)
        target_include_directories(mxl-gpu-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/cuda/include src)
        target_link_libraries(mxl-gpu-test PRIVATE mxl-gpu mxl::mxl Threads::Threads ${CMAKE_DL_LIBS})
        install(TARGETS mxl-gpu-agent mxl-gpu-test RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    else()
        message(STATUS "mxl-gpu: libmxl not found, building the library only (no agent, no test tools)")
    endif()
endif()
