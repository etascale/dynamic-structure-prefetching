cmake_minimum_required(VERSION 3.10)
project(DynamicStructurePrefetchingPass)

# support C++14 features used by LLVM 10.0.0
set(CMAKE_CXX_STANDARD 20)

find_package(LLVM REQUIRED CONFIG)

option(DSP_ENABLE_SPDLOG "Enable spdlog-based logging when available" ON)
if(DSP_ENABLE_SPDLOG)
	find_package(spdlog QUIET)
	if(spdlog_FOUND)
		message(STATUS "Found spdlog: logging is enabled")
	else()
		message(STATUS "spdlog not found: building with logging disabled")
	endif()
else()
	message(STATUS "spdlog support disabled: building with logging disabled")
endif()

add_definitions(${LLVM_DEFINITIONS})
include_directories(${LLVM_INCLUDE_DIRS})
link_directories(${LLVM_LIBRARY_DIRS})

add_subdirectory(src)
