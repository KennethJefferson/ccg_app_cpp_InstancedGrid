cmake_minimum_required(VERSION 3.20)

project(VulkanInstancedGridDemo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Vulkan REQUIRED)
find_package(glfw3 REQUIRED)
find_package(glm REQUIRED)

add_executable(VulkanInstancedGridDemo
    src/main.cpp
)

target_include_directories(VulkanInstancedGridDemo PRIVATE src)
target_link_libraries(VulkanInstancedGridDemo PRIVATE Vulkan::Vulkan glfw glm::glm)

target_compile_definitions(VulkanInstancedGridDemo PRIVATE
    GLFW_INCLUDE_NONE
    GLM_FORCE_RADIANS
    GLM_FORCE_DEPTH_ZERO_TO_ONE
    SHADER_DIR="${CMAKE_BINARY_DIR}/shaders/"
)

find_program(GLSLC_EXECUTABLE glslc HINTS "$ENV{VULKAN_SDK}/Bin")

if (NOT GLSLC_EXECUTABLE)
    message(FATAL_ERROR "glslc not found. Install the Vulkan SDK and ensure glslc is on PATH.")
endif()

set(SHADER_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders")
set(SHADER_OUTPUT_DIR "${CMAKE_BINARY_DIR}/shaders")

file(MAKE_DIRECTORY "${SHADER_OUTPUT_DIR}")

set(SHADERS
    instanced.vert
    instanced.frag
)

set(SPIRV_OUTPUTS)

foreach(SHADER ${SHADERS})
    set(INPUT "${SHADER_SOURCE_DIR}/${SHADER}")
    set(OUTPUT "${SHADER_OUTPUT_DIR}/${SHADER}.spv")

    add_custom_command(
        OUTPUT "${OUTPUT}"
        COMMAND "${GLSLC_EXECUTABLE}" "${INPUT}" -o "${OUTPUT}"
        DEPENDS "${INPUT}"
        COMMENT "Compiling ${SHADER}"
        VERBATIM
    )

    list(APPEND SPIRV_OUTPUTS "${OUTPUT}")
endforeach()

add_custom_target(compile_shaders DEPENDS ${SPIRV_OUTPUTS})
add_dependencies(VulkanInstancedGridDemo compile_shaders)