#include "renderer.hpp"

#include <iostream>
#include <stdexcept>

int main() {
    try {
        Renderer renderer{1280, 720, "Vulkan Instanced Grid"};
        renderer.run();
    } catch (const std::exception& error) {
        std::cerr << "Fatal error: " << error.what() << '\n';
        return 1;
    }

    return 0;
}