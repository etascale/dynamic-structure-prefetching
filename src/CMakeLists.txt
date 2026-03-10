# Compiler pass library
add_library(DynamicStructurePrefetchingPass MODULE
    dynamicStructurePrefetchingPass.cpp
)

# Use C++11 to compile our pass (i.e., supply -std=c++11).
target_compile_features(DynamicStructurePrefetchingPass PRIVATE cxx_range_for cxx_auto_type)

# LLVM is (typically) built with no C++ RTTI. We need to match that;
# otherwise, we'll get linker errors about missing RTTI data.
set_target_properties(DynamicStructurePrefetchingPass PROPERTIES
    COMPILE_FLAGS "-fno-rtti"
)

# Get proper shared-library behavior (where symbols are not necessarily
# resolved when the shared library is linked) on OS X.
if(APPLE)
    set_target_properties(DynamicStructurePrefetchingPass PROPERTIES
        LINK_FLAGS "-undefined dynamic_lookup"
    )
endif(APPLE)

if(spdlog_FOUND)
    target_link_libraries(DynamicStructurePrefetchingPass PRIVATE spdlog::spdlog)
    target_compile_definitions(DynamicStructurePrefetchingPass PRIVATE DSP_HAS_SPDLOG=1)
else()
    target_compile_definitions(DynamicStructurePrefetchingPass PRIVATE DSP_HAS_SPDLOG=0)
endif()

install(TARGETS DynamicStructurePrefetchingPass
    LIBRARY DESTINATION lib
)
