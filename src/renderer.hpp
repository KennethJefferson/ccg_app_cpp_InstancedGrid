#pragma once

#include "cube_data.hpp"

#include <vulkan/vulkan.hpp>

#include <GLFW/glfw3.h>

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

struct UniformBufferObject {
    glm::mat4 view;
    glm::mat4 proj;
};

class OrbitCamera {
public:
    void update(float deltaTime) {
        azimuth += deltaTime * 0.5f;
    }

    [[nodiscard]] glm::mat4 view() const {
        const glm::vec3 eye = target + glm::vec3{
            radius * std::cos(azimuth) * std::cos(elevation),
            radius * std::sin(elevation),
            radius * std::sin(azimuth) * std::cos(elevation),
        };

        return glm::lookAt(eye, target, glm::vec3{0.0f, 1.0f, 0.0f});
    }

private:
    glm::vec3 target{0.0f, 0.0f, 0.0f};
    float radius = 15.0f;
    float azimuth = 0.0f;
    float elevation = 0.5f;
};

class Renderer {
public:
    Renderer(uint32_t width, uint32_t height, const char* title)
        : windowWidth(width), windowHeight(height) {
        initWindow(title);
        initVulkan();
    }

    ~Renderer() {
        cleanup();
    }

    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    void run() {
        auto previousTime = std::chrono::high_resolution_clock::now();

        while (!glfwWindowShouldClose(window)) {
            glfwPollEvents();

            const auto now = std::chrono::high_resolution_clock::now();
            const float deltaTime = std::chrono::duration<float>(now - previousTime).count();
            previousTime = now;

            camera.update(deltaTime);
            drawFrame();
        }

        device.waitIdle();
    }

private:
    static constexpr int MaxFramesInFlight = 2;

    struct QueueFamilyIndices {
        std::optional<uint32_t> graphicsFamily;
        std::optional<uint32_t> presentFamily;

        [[nodiscard]] bool complete() const {
            return graphicsFamily.has_value() && presentFamily.has_value();
        }
    };

    struct SwapChainSupport {
        vk::SurfaceCapabilitiesKHR capabilities;
        std::vector<vk::SurfaceFormatKHR> formats;
        std::vector<vk::PresentModeKHR> presentModes;
    };

    struct Buffer {
        vk::Buffer buffer{};
        vk::DeviceMemory memory{};
    };

    uint32_t windowWidth = 0;
    uint32_t windowHeight = 0;
    GLFWwindow* window = nullptr;
    bool framebufferResized = false;

    vk::Instance instance{};
    vk::SurfaceKHR surface{};
    vk::PhysicalDevice physicalDevice{};
    vk::Device device{};
    vk::Queue graphicsQueue{};
    vk::Queue presentQueue{};

    vk::SwapchainKHR swapChain{};
    std::vector<vk::Image> swapChainImages;
    std::vector<vk::ImageView> swapChainImageViews;
    std::vector<vk::Framebuffer> swapChainFramebuffers;
    vk::Format swapChainImageFormat{};
    vk::Extent2D swapChainExtent{};

    vk::RenderPass renderPass{};
    vk::DescriptorSetLayout descriptorSetLayout{};
    vk::PipelineLayout pipelineLayout{};
    vk::Pipeline graphicsPipeline{};

    vk::CommandPool commandPool{};
    std::vector<vk::CommandBuffer> commandBuffers;

    Buffer vertexBuffer{};
    Buffer indexBuffer{};
    Buffer instanceBuffer{};
    std::vector<Buffer> uniformBuffers;

    vk::DescriptorPool descriptorPool{};
    std::vector<vk::DescriptorSet> descriptorSets;

    std::vector<vk::Semaphore> imageAvailableSemaphores;
    std::vector<vk::Semaphore> renderFinishedSemaphores;
    std::vector<vk::Fence> inFlightFences;
    uint32_t currentFrame = 0;

    std::vector<InstanceData> instances = generateInstances();
    OrbitCamera camera{};

    const std::vector<const char*> deviceExtensions{VK_KHR_SWAPCHAIN_EXTENSION_NAME};

    static void framebufferResizeCallback(GLFWwindow* glfwWindow, int, int) {
        auto* renderer = static_cast<Renderer*>(glfwGetWindowUserPointer(glfwWindow));
        renderer->framebufferResized = true;
    }

    void initWindow(const char* title) {
        if (!glfwInit()) {
            throw std::runtime_error("Failed to initialize GLFW");
        }

        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        window = glfwCreateWindow(static_cast<int>(windowWidth), static_cast<int>(windowHeight), title, nullptr, nullptr);

        if (!window) {
            throw std::runtime_error("Failed to create GLFW window");
        }

        glfwSetWindowUserPointer(window, this);
        glfwSetFramebufferSizeCallback(window, framebufferResizeCallback);
    }

    void initVulkan() {
        createInstance();
        createSurface();
        pickPhysicalDevice();
        createLogicalDevice();
        createSwapChain();
        createImageViews();
        createRenderPass();
        createDescriptorSetLayout();
        createGraphicsPipeline();
        createFramebuffers();
        createCommandPool();
        createVertexBuffer();
        createIndexBuffer();
        createInstanceBuffer();
        createUniformBuffers();
        createDescriptorPool();
        createDescriptorSets();
        createCommandBuffers();
        createSyncObjects();
    }

    void createInstance() {
        vk::ApplicationInfo appInfo{
            "Vulkan Instanced Grid",
            VK_MAKE_VERSION(1, 0, 0),
            "No Engine",
            VK_MAKE_VERSION(1, 0, 0),
            VK_API_VERSION_1_2,
        };

        uint32_t glfwExtensionCount = 0;
        const char** glfwExtensions = glfwGetRequiredInstanceExtensions(&glfwExtensionCount);

        vk::InstanceCreateInfo createInfo{
            {},
            &appInfo,
            0,
            nullptr,
            glfwExtensionCount,
            glfwExtensions,
        };

        instance = vk::createInstance(createInfo);
    }

    void createSurface() {
        VkSurfaceKHR rawSurface = VK_NULL_HANDLE;

        if (glfwCreateWindowSurface(instance, window, nullptr, &rawSurface) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create window surface");
        }

        surface = rawSurface;
    }

    void pickPhysicalDevice() {
        for (const auto& candidate : instance.enumeratePhysicalDevices()) {
            if (isDeviceSuitable(candidate)) {
                physicalDevice = candidate;
                return;
            }
        }

        throw std::runtime_error("No suitable Vulkan physical device found");
    }

    [[nodiscard]] bool isDeviceSuitable(vk::PhysicalDevice candidate) const {
        const QueueFamilyIndices indices = findQueueFamilies(candidate);
        const bool extensionsSupported = checkDeviceExtensionSupport(candidate);

        bool swapChainAdequate = false;
        if (extensionsSupported) {
            const SwapChainSupport support = querySwapChainSupport(candidate);
            swapChainAdequate = !support.formats.empty() && !support.presentModes.empty();
        }

        return indices.complete() && extensionsSupported && swapChainAdequate;
    }

    [[nodiscard]] bool checkDeviceExtensionSupport(vk::PhysicalDevice candidate) const {
        const auto availableExtensions = candidate.enumerateDeviceExtensionProperties();
        std::set<std::string> requiredExtensions(deviceExtensions.begin(), deviceExtensions.end());

        for (const auto& extension : availableExtensions) {
            requiredExtensions.erase(extension.extensionName);
        }

        return requiredExtensions.empty();
    }

    [[nodiscard]] QueueFamilyIndices findQueueFamilies(vk::PhysicalDevice candidate) const {
        QueueFamilyIndices indices;
        const auto queueFamilies = candidate.getQueueFamilyProperties();

        for (uint32_t i = 0; i < queueFamilies.size(); ++i) {
            if (queueFamilies[i].queueFlags & vk::QueueFlagBits::eGraphics) {
                indices.graphicsFamily = i;
            }

            if (candidate.getSurfaceSupportKHR(i, surface)) {
                indices.presentFamily = i;
            }

            if (indices.complete()) {
                break;
            }
        }

        return indices;
    }

    void createLogicalDevice() {
        const QueueFamilyIndices indices = findQueueFamilies(physicalDevice);
        const std::set<uint32_t> uniqueQueueFamilies{indices.graphicsFamily.value(), indices.presentFamily.value()};

        float queuePriority = 1.0f;
        std::vector<vk::DeviceQueueCreateInfo> queueCreateInfos;

        for (uint32_t queueFamily : uniqueQueueFamilies) {
            queueCreateInfos.push_back({{}, queueFamily, 1, &queuePriority});
        }

        vk::PhysicalDeviceFeatures deviceFeatures{};

        vk::DeviceCreateInfo createInfo{
            {},
            static_cast<uint32_t>(queueCreateInfos.size()),
            queueCreateInfos.data(),
            0,
            nullptr,
            static_cast<uint32_t>(deviceExtensions.size()),
            deviceExtensions.data(),
            &deviceFeatures,
        };

        device = physicalDevice.createDevice(createInfo);
        graphicsQueue = device.getQueue(indices.graphicsFamily.value(), 0);
        presentQueue = device.getQueue(indices.presentFamily.value(), 0);
    }

    [[nodiscard]] SwapChainSupport querySwapChainSupport(vk::PhysicalDevice candidate) const {
        return {
            candidate.getSurfaceCapabilitiesKHR(surface),
            candidate.getSurfaceFormatsKHR(surface),
            candidate.getSurfacePresentModesKHR(surface),
        };
    }

    static vk::SurfaceFormatKHR chooseSwapSurfaceFormat(const std::vector<vk::SurfaceFormatKHR>& formats) {
        for (const auto& format : formats) {
            if (format.format == vk::Format::eB8G8R8A8Srgb && format.colorSpace == vk::ColorSpaceKHR::eSrgbNonlinear) {
                return format;
            }
        }

        return formats.front();
    }

    static vk::PresentModeKHR chooseSwapPresentMode(const std::vector<vk::PresentModeKHR>& presentModes) {
        for (const auto& mode : presentModes) {
            if (mode == vk::PresentModeKHR::eMailbox) {
                return mode;
            }
        }

        return vk::PresentModeKHR::eFifo;
    }

    [[nodiscard]] vk::Extent2D chooseSwapExtent(const vk::SurfaceCapabilitiesKHR& capabilities) const {
        if (capabilities.currentExtent.width != std::numeric_limits<uint32_t>::max()) {
            return capabilities.currentExtent;
        }

        int width = 0;
        int height = 0;
        glfwGetFramebufferSize(window, &width, &height);

        return {
            std::clamp(static_cast<uint32_t>(width), capabilities.minImageExtent.width, capabilities.maxImageExtent.width),
            std::clamp(static_cast<uint32_t>(height), capabilities.minImageExtent.height, capabilities.maxImageExtent.height),
        };
    }

    void createSwapChain() {
        const SwapChainSupport support = querySwapChainSupport(physicalDevice);
        const vk::SurfaceFormatKHR surfaceFormat = chooseSwapSurfaceFormat(support.formats);
        const vk::PresentModeKHR presentMode = chooseSwapPresentMode(support.presentModes);
        const vk::Extent2D extent = chooseSwapExtent(support.capabilities);

        uint32_t imageCount = support.capabilities.minImageCount + 1;
        if (support.capabilities.maxImageCount > 0 && imageCount > support.capabilities.maxImageCount) {
            imageCount = support.capabilities.maxImageCount;
        }

        const QueueFamilyIndices indices = findQueueFamilies(physicalDevice);
        const std::array<uint32_t, 2> queueFamilyIndices{indices.graphicsFamily.value(), indices.presentFamily.value()};
        const bool separateQueues = indices.graphicsFamily != indices.presentFamily;

        vk::SwapchainCreateInfoKHR createInfo{
            {},
            surface,
            imageCount,
            surfaceFormat.format,
            surfaceFormat.colorSpace,
            extent,
            1,
            vk::ImageUsageFlagBits::eColorAttachment,
            separateQueues ? vk::SharingMode::eConcurrent : vk::SharingMode::eExclusive,
            separateQueues ? 2u : 0u,
            separateQueues ? queueFamilyIndices.data() : nullptr,
            support.capabilities.currentTransform,
            vk::CompositeAlphaFlagBitsKHR::eOpaque,
            presentMode,
            VK_TRUE,
            nullptr,
        };

        swapChain = device.createSwapchainKHR(createInfo);
        swapChainImages = device.getSwapchainImagesKHR(swapChain);
        swapChainImageFormat = surfaceFormat.format;
        swapChainExtent = extent;
    }

    void createImageViews() {
        swapChainImageViews.resize(swapChainImages.size());

        for (size_t i = 0; i < swapChainImages.size(); ++i) {
            vk::ImageViewCreateInfo createInfo{
                {},
                swapChainImages[i],
                vk::ImageViewType::e2D,
                swapChainImageFormat,
                {},
                {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
            };

            swapChainImageViews[i] = device.createImageView(createInfo);
        }
    }

    void createRenderPass() {
        vk::AttachmentDescription colorAttachment{
            {},
            swapChainImageFormat,
            vk::SampleCountFlagBits::e1,
            vk::AttachmentLoadOp::eClear,
            vk::AttachmentStoreOp::eStore,
            vk::AttachmentLoadOp::eDontCare,
            vk::AttachmentStoreOp::eDontCare,
            vk::ImageLayout::eUndefined,
            vk::ImageLayout::ePresentSrcKHR,
        };

        vk::AttachmentReference colorAttachmentRef{0, vk::ImageLayout::eColorAttachmentOptimal};

        vk::SubpassDescription subpass{
            {},
            vk::PipelineBindPoint::eGraphics,
            0,
            nullptr,
            1,
            &colorAttachmentRef,
        };

        vk::SubpassDependency dependency{
            VK_SUBPASS_EXTERNAL,
            0,
            vk::PipelineStageFlagBits::eColorAttachmentOutput,
            vk::PipelineStageFlagBits::eColorAttachmentOutput,
            {},
            vk::AccessFlagBits::eColorAttachmentWrite,
        };

        vk::RenderPassCreateInfo renderPassInfo{{}, 1, &colorAttachment, 1, &subpass, 1, &dependency};
        renderPass = device.createRenderPass(renderPassInfo);
    }

    void createDescriptorSetLayout() {
        vk::DescriptorSetLayoutBinding uboLayoutBinding{
            0,
            vk::DescriptorType::eUniformBuffer,
            1,
            vk::ShaderStageFlagBits::eVertex,
        };

        vk::DescriptorSetLayoutCreateInfo layoutInfo{{}, 1, &uboLayoutBinding};
        descriptorSetLayout = device.createDescriptorSetLayout(layoutInfo);
    }

    static std::vector<char> readFile(const std::string& filename) {
        std::ifstream file(filename, std::ios::ate | std::ios::binary);

        if (!file.is_open()) {
            throw std::runtime_error("Failed to open file: " + filename);
        }

        const size_t fileSize = static_cast<size_t>(file.tellg());
        std::vector<char> buffer(fileSize);

        file.seekg(0);
        file.read(buffer.data(), static_cast<std::streamsize>(fileSize));

        return buffer;
    }

    vk::ShaderModule createShaderModule(const std::vector<char>& code) {
        vk::ShaderModuleCreateInfo createInfo{{}, code.size(), reinterpret_cast<const uint32_t*>(code.data())};
        return device.createShaderModule(createInfo);
    }

    void createGraphicsPipeline() {
        const auto vertShaderCode = readFile(std::string(SHADER_DIR) + "instanced.vert.spv");
        const auto fragShaderCode = readFile(std::string(SHADER_DIR) + "instanced.frag.spv");

        const vk::ShaderModule vertShaderModule = createShaderModule(vertShaderCode);
        const vk::ShaderModule fragShaderModule = createShaderModule(fragShaderCode);

        vk::PipelineShaderStageCreateInfo vertShaderStageInfo{{}, vk::ShaderStageFlagBits::eVertex, vertShaderModule, "main"};
        vk::PipelineShaderStageCreateInfo fragShaderStageInfo{{}, vk::ShaderStageFlagBits::eFragment, fragShaderModule, "main"};
        const std::array shaderStages{vertShaderStageInfo, fragShaderStageInfo};

        const std::array<vk::VertexInputBindingDescription, 2> bindingDescriptions{{
            {0, sizeof(Vertex), vk::VertexInputRate::eVertex},
            {1, sizeof(InstanceData), vk::VertexInputRate::eInstance},
        }};

        const std::array<vk::VertexInputAttributeDescription, 5> attributeDescriptions{{
            {0, 0, vk::Format::eR32G32B32Sfloat, offsetof(Vertex, pos)},
            {1, 0, vk::Format::eR32G32B32Sfloat, offsetof(Vertex, normal)},
            {2, 0, vk::Format::eR32G32Sfloat, offsetof(Vertex, uv)},
            {3, 1, vk::Format::eR32G32B32Sfloat, offsetof(InstanceData, offset)},
            {4, 1, vk::Format::eR32G32B32Sfloat, offsetof(InstanceData, color)},
        }};

        vk::PipelineVertexInputStateCreateInfo vertexInputInfo{
            {},
            static_cast<uint32_t>(bindingDescriptions.size()),
            bindingDescriptions.data(),
            static_cast<uint32_t>(attributeDescriptions.size()),
            attributeDescriptions.data(),
        };

        vk::PipelineInputAssemblyStateCreateInfo inputAssembly{{}, vk::PrimitiveTopology::eTriangleList, VK_FALSE};

        vk::Viewport viewport{0.0f, 0.0f, static_cast<float>(swapChainExtent.width), static_cast<float>(swapChainExtent.height), 0.0f, 1.0f};
        vk::Rect2D scissor{{0, 0}, swapChainExtent};
        vk::PipelineViewportStateCreateInfo viewportState{{}, 1, &viewport, 1, &scissor};

        vk::PipelineRasterizationStateCreateInfo rasterizer{
            {},
            VK_FALSE,
            VK_FALSE,
            vk::PolygonMode::eFill,
            vk::CullModeFlagBits::eBack,
            vk::FrontFace::eCounterClockwise,
            VK_FALSE,
            0.0f,
            0.0f,
            0.0f,
            1.0f,
        };

        vk::PipelineMultisampleStateCreateInfo multisampling{{}, vk::SampleCountFlagBits::e1, VK_FALSE};

        vk::PipelineColorBlendAttachmentState colorBlendAttachment{
            VK_FALSE,
            vk::BlendFactor::eOne,
            vk::BlendFactor::eZero,
            vk::BlendOp::eAdd,
            vk::BlendFactor::eOne,
            vk::BlendFactor::eZero,
            vk::BlendOp::eAdd,
            vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG | vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA,
        };

        vk::PipelineColorBlendStateCreateInfo colorBlending{{}, VK_FALSE, vk::LogicOp::eCopy, 1, &colorBlendAttachment};

        vk::PipelineLayoutCreateInfo pipelineLayoutInfo{{}, 1, &descriptorSetLayout};
        pipelineLayout = device.createPipelineLayout(pipelineLayoutInfo);

        vk::GraphicsPipelineCreateInfo pipelineInfo{
            {},
            static_cast<uint32_t>(shaderStages.size()),
            shaderStages.data(),
            &vertexInputInfo,
            &inputAssembly,
            nullptr,
            &viewportState,
            &rasterizer,
            &multisampling,
            nullptr,
            &colorBlending,
            nullptr,
            pipelineLayout,
            renderPass,
            0,
        };

        graphicsPipeline = device.createGraphicsPipeline(nullptr, pipelineInfo).value;

        device.destroyShaderModule(fragShaderModule);
        device.destroyShaderModule(vertShaderModule);
    }

    void createFramebuffers() {
        swapChainFramebuffers.resize(swapChainImageViews.size());

        for (size_t i = 0; i < swapChainImageViews.size(); ++i) {
            vk::ImageView attachments[] = {swapChainImageViews[i]};

            vk::FramebufferCreateInfo framebufferInfo{
                {},
                renderPass,
                1,
                attachments,
                swapChainExtent.width,
                swapChainExtent.height,
                1,
            };

            swapChainFramebuffers[i] = device.createFramebuffer(framebufferInfo);
        }
    }

    void createCommandPool() {
        const QueueFamilyIndices queueFamilyIndices = findQueueFamilies(physicalDevice);

        vk::CommandPoolCreateInfo poolInfo{
            vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
            queueFamilyIndices.graphicsFamily.value(),
        };

        commandPool = device.createCommandPool(poolInfo);
    }

    uint32_t findMemoryType(uint32_t typeFilter, vk::MemoryPropertyFlags properties) const {
        const vk::PhysicalDeviceMemoryProperties memoryProperties = physicalDevice.getMemoryProperties();

        for (uint32_t i = 0; i < memoryProperties.memoryTypeCount; ++i) {
            if ((typeFilter & (1u << i)) && (memoryProperties.memoryTypes[i].propertyFlags & properties) == properties) {
                return i;
            }
        }

        throw std::runtime_error("Failed to find suitable memory type");
    }

    Buffer createBuffer(vk::DeviceSize size, vk::BufferUsageFlags usage, vk::MemoryPropertyFlags properties) {
        Buffer result{};

        vk::BufferCreateInfo bufferInfo{{}, size, usage, vk::SharingMode::eExclusive};
        result.buffer = device.createBuffer(bufferInfo);

        const vk::MemoryRequirements memoryRequirements = device.getBufferMemoryRequirements(result.buffer);

        vk::MemoryAllocateInfo allocateInfo{
            memoryRequirements.size,
            findMemoryType(memoryRequirements.memoryTypeBits, properties),
        };

        result.memory = device.allocateMemory(allocateInfo);
        device.bindBufferMemory(result.buffer, result.memory, 0);

        return result;
    }

    void copyBuffer(vk::Buffer source, vk::Buffer destination, vk::DeviceSize size) {
        vk::CommandBufferAllocateInfo allocateInfo{commandPool, vk::CommandBufferLevel::ePrimary, 1};
        const vk::CommandBuffer commandBuffer = device.allocateCommandBuffers(allocateInfo).front();

        vk::CommandBufferBeginInfo beginInfo{vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
        commandBuffer.begin(beginInfo);
        commandBuffer.copyBuffer(source, destination, vk::BufferCopy{0, 0, size});
        commandBuffer.end();

        vk::SubmitInfo submitInfo{0, nullptr, nullptr, 1, &commandBuffer};
        graphicsQueue.submit(submitInfo);
        graphicsQueue.waitIdle();

        device.freeCommandBuffers(commandPool, commandBuffer);
    }

    template <typename T>
    Buffer createDeviceLocalBuffer(const std::vector<T>& data, vk::BufferUsageFlags usage) {
        const vk::DeviceSize size = sizeof(T) * data.size();

        Buffer staging = createBuffer(
            size,
            vk::BufferUsageFlagBits::eTransferSrc,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent
        );

        void* mappedData = device.mapMemory(staging.memory, 0, size);
        std::memcpy(mappedData, data.data(), static_cast<size_t>(size));
        device.unmapMemory(staging.memory);

        Buffer destination = createBuffer(
            size,
            vk::BufferUsageFlagBits::eTransferDst | usage,
            vk::MemoryPropertyFlagBits::eDeviceLocal
        );

        copyBuffer(staging.buffer, destination.buffer, size);
        destroyBuffer(staging);

        return destination;
    }

    template <typename T, size_t N>
    Buffer createDeviceLocalBuffer(const std::array<T, N>& data, vk::BufferUsageFlags usage) {
        return createDeviceLocalBuffer(std::vector<T>(data.begin(), data.end()), usage);
    }

    void createVertexBuffer() {
        vertexBuffer = createDeviceLocalBuffer(CubeVertices, vk::BufferUsageFlagBits::eVertexBuffer);
    }

    void createIndexBuffer() {
        indexBuffer = createDeviceLocalBuffer(CubeIndices, vk::BufferUsageFlagBits::eIndexBuffer);
    }

    void createInstanceBuffer() {
        instanceBuffer = createDeviceLocalBuffer(instances, vk::BufferUsageFlagBits::eVertexBuffer);
    }

    void createUniformBuffers() {
        const vk::DeviceSize bufferSize = sizeof(UniformBufferObject);
        uniformBuffers.resize(MaxFramesInFlight);

        for (auto& buffer : uniformBuffers) {
            buffer = createBuffer(
                bufferSize,
                vk::BufferUsageFlagBits::eUniformBuffer,
                vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent
            );
        }
    }

    void createDescriptorPool() {
        vk::DescriptorPoolSize poolSize{vk::DescriptorType::eUniformBuffer, MaxFramesInFlight};

        vk::DescriptorPoolCreateInfo poolInfo{{}, MaxFramesInFlight, 1, &poolSize};
        descriptorPool = device.createDescriptorPool(poolInfo);
    }

    void createDescriptorSets() {
        std::vector<vk::DescriptorSetLayout> layouts(MaxFramesInFlight, descriptorSetLayout);

        vk::DescriptorSetAllocateInfo allocateInfo{
            descriptorPool,
            MaxFramesInFlight,
            layouts.data(),
        };

        descriptorSets = device.allocateDescriptorSets(allocateInfo);

        for (size_t i = 0; i < MaxFramesInFlight; ++i) {
            vk::DescriptorBufferInfo bufferInfo{uniformBuffers[i].buffer, 0, sizeof(UniformBufferObject)};

            vk::WriteDescriptorSet descriptorWrite{
                descriptorSets[i],
                0,
                0,
                1,
                vk::DescriptorType::eUniformBuffer,
                nullptr,
                &bufferInfo,
            };

            device.updateDescriptorSets(descriptorWrite, nullptr);
        }
    }

    void createCommandBuffers() {
        commandBuffers.resize(MaxFramesInFlight);

        vk::CommandBufferAllocateInfo allocateInfo{
            commandPool,
            vk::CommandBufferLevel::ePrimary,
            static_cast<uint32_t>(commandBuffers.size()),
        };

        commandBuffers = device.allocateCommandBuffers(allocateInfo);
    }

    void recordCommandBuffer(vk::CommandBuffer commandBuffer, uint32_t imageIndex) {
        vk::CommandBufferBeginInfo beginInfo{};
        commandBuffer.begin(beginInfo);

        vk::ClearValue clearColor{std::array<float, 4>{0.03f, 0.04f, 0.06f, 1.0f}};

        vk::RenderPassBeginInfo renderPassInfo{
            renderPass,
            swapChainFramebuffers[imageIndex],
            {{0, 0}, swapChainExtent},
            1,
            &clearColor,
        };

        commandBuffer.beginRenderPass(renderPassInfo, vk::SubpassContents::eInline);
        commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, graphicsPipeline);

        const std::array<vk::Buffer, 2> vertexBuffers{vertexBuffer.buffer, instanceBuffer.buffer};
        const std::array<vk::DeviceSize, 2> offsets{0, 0};
        commandBuffer.bindVertexBuffers(0, vertexBuffers, offsets);
        commandBuffer.bindIndexBuffer(indexBuffer.buffer, 0, vk::IndexType::eUint32);
        commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, pipelineLayout, 0, descriptorSets[currentFrame], nullptr);
        commandBuffer.drawIndexed(static_cast<uint32_t>(CubeIndices.size()), static_cast<uint32_t>(instances.size()), 0, 0, 0);

        commandBuffer.endRenderPass();
        commandBuffer.end();
    }

    void createSyncObjects() {
        imageAvailableSemaphores.resize(MaxFramesInFlight);
        renderFinishedSemaphores.resize(MaxFramesInFlight);
        inFlightFences.resize(MaxFramesInFlight);

        vk::SemaphoreCreateInfo semaphoreInfo{};
        vk::FenceCreateInfo fenceInfo{vk::FenceCreateFlagBits::eSignaled};

        for (size_t i = 0; i < MaxFramesInFlight; ++i) {
            imageAvailableSemaphores[i] = device.createSemaphore(semaphoreInfo);
            renderFinishedSemaphores[i] = device.createSemaphore(semaphoreInfo);
            inFlightFences[i] = device.createFence(fenceInfo);
        }
    }

    void updateUniformBuffer(uint32_t frameIndex) {
        UniformBufferObject ubo{};
        ubo.view = camera.view();
        ubo.proj = glm::perspective(
            glm::radians(45.0f),
            static_cast<float>(swapChainExtent.width) / static_cast<float>(swapChainExtent.height),
            0.1f,
            100.0f
        );
        ubo.proj[1][1] *= -1.0f;

        void* data = device.mapMemory(uniformBuffers[frameIndex].memory, 0, sizeof(ubo));
        std::memcpy(data, &ubo, sizeof(ubo));
        device.unmapMemory(uniformBuffers[frameIndex].memory);
    }

    void drawFrame() {
        (void)device.waitForFences(inFlightFences[currentFrame], VK_TRUE, UINT64_MAX);

        auto acquireResult = device.acquireNextImageKHR(swapChain, UINT64_MAX, imageAvailableSemaphores[currentFrame], nullptr);

        if (acquireResult.result == vk::Result::eErrorOutOfDateKHR) {
            recreateSwapChain();
            return;
        }

        if (acquireResult.result != vk::Result::eSuccess && acquireResult.result != vk::Result::eSuboptimalKHR) {
            throw std::runtime_error("Failed to acquire swap chain image");
        }

        const uint32_t imageIndex = acquireResult.value;

        updateUniformBuffer(currentFrame);

        device.resetFences(inFlightFences[currentFrame]);
        commandBuffers[currentFrame].reset();
        recordCommandBuffer(commandBuffers[currentFrame], imageIndex);

        vk::Semaphore waitSemaphores[] = {imageAvailableSemaphores[currentFrame]};
        vk::PipelineStageFlags waitStages[] = {vk::PipelineStageFlagBits::eColorAttachmentOutput};
        vk::Semaphore signalSemaphores[] = {renderFinishedSemaphores[currentFrame]};

        vk::SubmitInfo submitInfo{
            1,
            waitSemaphores,
            waitStages,
            1,
            &commandBuffers[currentFrame],
            1,
            signalSemaphores,
        };

        graphicsQueue.submit(submitInfo, inFlightFences[currentFrame]);

        vk::PresentInfoKHR presentInfo{
            1,
            signalSemaphores,
            1,
            &swapChain,
            &imageIndex,
        };

        const vk::Result presentResult = presentQueue.presentKHR(presentInfo);

        if (presentResult == vk::Result::eErrorOutOfDateKHR || presentResult == vk::Result::eSuboptimalKHR || framebufferResized) {
            framebufferResized = false;
            recreateSwapChain();
        } else if (presentResult != vk::Result::eSuccess) {
            throw std::runtime_error("Failed to present swap chain image");
        }

        currentFrame = (currentFrame + 1) % MaxFramesInFlight;
    }

    void recreateSwapChain() {
        int width = 0;
        int height = 0;
        glfwGetFramebufferSize(window, &width, &height);

        while (width == 0 || height == 0) {
            glfwGetFramebufferSize(window, &width, &height);
            glfwWaitEvents();
        }

        device.waitIdle();

        cleanupSwapChain();

        createSwapChain();
        createImageViews();
        createRenderPass();
        createGraphicsPipeline();
        createFramebuffers();
    }

    void cleanupSwapChain() {
        for (const auto framebuffer : swapChainFramebuffers) {
            device.destroyFramebuffer(framebuffer);
        }
        swapChainFramebuffers.clear();

        if (graphicsPipeline) {
            device.destroyPipeline(graphicsPipeline);
            graphicsPipeline = nullptr;
        }

        if (pipelineLayout) {
            device.destroyPipelineLayout(pipelineLayout);
            pipelineLayout = nullptr;
        }

        if (renderPass) {
            device.destroyRenderPass(renderPass);
            renderPass = nullptr;
        }

        for (const auto imageView : swapChainImageViews) {
            device.destroyImageView(imageView);
        }
        swapChainImageViews.clear();

        if (swapChain) {
            device.destroySwapchainKHR(swapChain);
            swapChain = nullptr;
        }
    }

    void destroyBuffer(Buffer& buffer) {
        if (buffer.buffer) {
            device.destroyBuffer(buffer.buffer);
            buffer.buffer = nullptr;
        }

        if (buffer.memory) {
            device.freeMemory(buffer.memory);
            buffer.memory = nullptr;
        }
    }

    void cleanup() {
        if (!device) {
            if (window) {
                glfwDestroyWindow(window);
                glfwTerminate();
            }
            return;
        }

        device.waitIdle();

        cleanupSwapChain();

        for (size_t i = 0; i < MaxFramesInFlight; ++i) {
            if (renderFinishedSemaphores[i]) {
                device.destroySemaphore(renderFinishedSemaphores[i]);
            }
            if (imageAvailableSemaphores[i]) {
                device.destroySemaphore(imageAvailableSemaphores[i]);
            }
            if (inFlightFences[i]) {
                device.destroyFence(inFlightFences[i]);
            }
        }

        if (descriptorPool) {
            device.destroyDescriptorPool(descriptorPool);
        }

        for (auto& buffer : uniformBuffers) {
            destroyBuffer(buffer);
        }

        destroyBuffer(instanceBuffer);
        destroyBuffer(indexBuffer);
        destroyBuffer(vertexBuffer);

        if (commandPool) {
            device.destroyCommandPool(commandPool);
        }

        if (descriptorSetLayout) {
            device.destroyDescriptorSetLayout(descriptorSetLayout);
        }

        device.destroy();

        if (surface) {
            instance.destroySurfaceKHR(surface);
        }

        if (instance) {
            instance.destroy();
        }

        if (window) {
            glfwDestroyWindow(window);
            glfwTerminate();
        }
    }
};