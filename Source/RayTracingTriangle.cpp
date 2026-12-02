// © 2021 NVIDIA Corporation

// Build a triangle BLAS and a single-instance TLAS, then dispatch rays through a shader binding table.

#include "NRIFramework.h"

#include <array>

constexpr auto BUILD_FLAGS = nri::AccelerationStructureBits::PREFER_FAST_TRACE;

struct QueuedFrame {
    nri::CommandAllocator* commandAllocator;
    nri::CommandBuffer* commandBuffer;
};

class Sample : public SampleBase {
public:
    Sample() = default;

    ~Sample();

private:
    void InitCmdLine(cmdline::parser& cmdLine) override;
    void ReadCmdLine(cmdline::parser& cmdLine) override;
    bool Initialize(nri::GraphicsAPI graphicsAPI, bool) override;
    void LatencySleep(uint32_t frameIndex) override;
    void RenderFrame(uint32_t frameIndex) override;

    void CreateSwapChain(nri::Format& swapChainFormat);
    void CreateCommandBuffers();
    void CreateRayTracingPipeline();
    void CreateRayTracingOutput(nri::Format swapChainFormat);
    void CreateDescriptorSet();
    void CreateBottomLevelAccelerationStructure();
    void CreateTopLevelAccelerationStructure();
    void CreateShaderBindingTable();
    void CreateUploadBuffer(uint64_t size, nri::BufferUsageBits usage, nri::Buffer*& buffer, nri::Memory*& memory);
    void CreateScratchBuffer(nri::AccelerationStructure& accelerationStructure, nri::Buffer*& buffer, nri::Memory*& memory);
    void BuildBottomLevelAccelerationStructure(nri::AccelerationStructure& accelerationStructure, const nri::BottomLevelGeometryDesc* objects, const uint32_t objectNum);
    void BuildTopLevelAccelerationStructure(nri::AccelerationStructure& accelerationStructure, uint32_t instanceNum, nri::Buffer& instanceBuffer);

    NRIInterface NRI = {};
    nri::Device* m_Device = nullptr;
    nri::SwapChain* m_SwapChain = nullptr;
    nri::Queue* m_GraphicsQueue = nullptr;
    nri::Fence* m_FrameFence = nullptr;

    std::vector<QueuedFrame> m_QueuedFrames = {};

    nri::Pipeline* m_Pipeline = nullptr;
    nri::PipelineLayout* m_PipelineLayout = nullptr;

    nri::Buffer* m_ShaderBindingTable = nullptr;
    nri::Memory* m_ShaderBindingTableMemory = nullptr;
    uint64_t m_ShaderGroupIdentifierSize = 0;
    uint64_t m_MissShaderOffset = 0;
    uint64_t m_HitShaderGroupOffset = 0;

    nri::Texture* m_RayTracingOutput = nullptr;
    nri::Descriptor* m_RayTracingOutputView = nullptr;

    nri::DescriptorPool* m_DescriptorPool = nullptr;
    nri::DescriptorSet* m_DescriptorSet = nullptr;

    nri::AccelerationStructure* m_BLAS = nullptr;
    nri::AccelerationStructure* m_TLAS = nullptr;
    nri::Descriptor* m_TLASDescriptor = nullptr;
    nri::Memory* m_BLASMemory = nullptr;
    nri::Memory* m_TLASMemory = nullptr;

    const SwapChainTexture* m_BackBuffer = nullptr;
    std::vector<SwapChainTexture> m_SwapChainTextures;
    std::vector<nri::Memory*> m_MemoryAllocations;

    bool m_NativeShaders = false;
};

void Sample::InitCmdLine(cmdline::parser& cmdLine) {
    cmdLine.add("nativeShaders", 0, "Metal: use the native MSL ray tracing shaders (\"*.metallib\") instead of HLSL");
}

void Sample::ReadCmdLine(cmdline::parser& cmdLine) {
    m_NativeShaders = cmdLine.exist("nativeShaders");
}

// Native Metal ray tracing shaders ("Shaders/RayTracingTriangle.*.metal"), loaded even if the shader converter is enabled
static nri::ShaderDesc LoadNativeMetalShader(const char* shaderName, nri::StageBits stage, utils::ShaderCodeStorage& storage, const char* entryPointName) {
    std::string path = utils::GetFullPath(std::string(shaderName) + ".metallib", utils::DataFolder::SHADERS);

    storage.push_back(std::vector<uint8_t>());
    std::vector<uint8_t>& code = storage.back();
    if (!utils::LoadFile(path, code)) {
        printf("ERROR: can't load '%s'!\n", path.c_str());
        NRI_ABORT_ON_FALSE(false);
    }

    nri::ShaderDesc shaderDesc = {};
    shaderDesc.stage = stage;
    shaderDesc.bytecode = code.data();
    shaderDesc.size = code.size();
    shaderDesc.entryPointName = entryPointName;

    return shaderDesc;
}

Sample::~Sample() {
    if (NRI.HasCore()) {
        NRI.DeviceWaitIdle(m_Device);

        if (NRI.HasRayTracing()) {
            NRI.DestroyAccelerationStructure(m_BLAS);
            NRI.DestroyAccelerationStructure(m_TLAS);
        }

        for (QueuedFrame& queuedFrame : m_QueuedFrames) {
            NRI.DestroyCommandBuffer(queuedFrame.commandBuffer);
            NRI.DestroyCommandAllocator(queuedFrame.commandAllocator);
        }

        for (SwapChainTexture& swapChainTexture : m_SwapChainTextures) {
            NRI.DestroyFence(swapChainTexture.acquireSemaphore);
            NRI.DestroyFence(swapChainTexture.releaseSemaphore);
            NRI.DestroyDescriptor(swapChainTexture.colorAttachment);
        }

        NRI.DestroyDescriptor(m_RayTracingOutputView);
        NRI.DestroyDescriptor(m_TLASDescriptor);

        NRI.DestroyTexture(m_RayTracingOutput);

        NRI.DestroyDescriptorPool(m_DescriptorPool);

        NRI.DestroyBuffer(m_ShaderBindingTable);

        NRI.DestroyPipeline(m_Pipeline);
        NRI.DestroyPipelineLayout(m_PipelineLayout);

        NRI.DestroyFence(m_FrameFence);

        for (nri::Memory* memory : m_MemoryAllocations)
            NRI.FreeMemory(memory);

        NRI.FreeMemory(m_BLASMemory);
        NRI.FreeMemory(m_TLASMemory);
        NRI.FreeMemory(m_ShaderBindingTableMemory);
    }

    if (NRI.HasSwapChain())
        NRI.DestroySwapChain(m_SwapChain);

    DestroyImgui();

    nri::nriDestroyDevice(m_Device);
}

bool Sample::Initialize(nri::GraphicsAPI graphicsAPI, bool) {
    // Adapters
    nri::AdapterDesc adapterDesc[2] = {};
    uint32_t adapterDescsNum = helper::GetCountOf(adapterDesc);
    NRI_ABORT_ON_FAILURE(nri::nriEnumerateAdapters(adapterDesc, adapterDescsNum));

    nri::DeviceCreationDesc deviceCreationDesc = {};
    deviceCreationDesc.graphicsAPI = graphicsAPI;
    deviceCreationDesc.enableGraphicsAPIValidation = m_DebugAPI;
    deviceCreationDesc.enableNRIValidation = m_DebugNRI;
    deviceCreationDesc.vkBindingOffsets = VK_BINDING_OFFSETS;
    deviceCreationDesc.adapterDesc = &adapterDesc[std::min(m_AdapterIndex, adapterDescsNum - 1)];
    deviceCreationDesc.allocationCallbacks = m_AllocationCallbacks;

    if (!(deviceCreationDesc.adapterDesc->supportedGraphicsAPIs & graphicsAPI))
        exit(NRIF_SKIP);

    NRI_ABORT_ON_FAILURE(nri::nriCreateDevice(deviceCreationDesc, m_Device));

    NRI_ABORT_ON_FAILURE(nri::nriGetInterface(*m_Device, NRI_INTERFACE(nri::CoreInterface), (nri::CoreInterface*)&NRI));

    const nri::DeviceDesc& deviceDesc = NRI.GetDeviceDesc(*m_Device);
    if (deviceDesc.tiers.rayTracing == 0) {
        printf("Ray tracing is not supported!\n");
        exit(NRIF_SKIP);
    }

    NRI_ABORT_ON_FAILURE(nri::nriGetInterface(*m_Device, NRI_INTERFACE(nri::SwapChainInterface), (nri::SwapChainInterface*)&NRI));
    NRI_ABORT_ON_FAILURE(nri::nriGetInterface(*m_Device, NRI_INTERFACE(nri::RayTracingInterface), (nri::RayTracingInterface*)&NRI));
    NRI_ABORT_ON_FAILURE(nri::nriGetInterface(*m_Device, NRI_INTERFACE(nri::HelperInterface), (nri::HelperInterface*)&NRI));

    NRI_ABORT_ON_FAILURE(NRI.GetQueue(*m_Device, nri::QueueType::GRAPHICS, 0, m_GraphicsQueue));
    NRI_ABORT_ON_FAILURE(NRI.CreateFence(*m_Device, {}, m_FrameFence));

    CreateCommandBuffers();

    nri::Format swapChainFormat = nri::Format::UNKNOWN;
    CreateSwapChain(swapChainFormat);
    CreateRayTracingPipeline();
    CreateDescriptorSet();
    CreateRayTracingOutput(swapChainFormat);
    CreateBottomLevelAccelerationStructure();
    CreateTopLevelAccelerationStructure();
    CreateShaderBindingTable();

    return InitImgui(*m_Device);
}

void Sample::LatencySleep(uint32_t frameIndex) {
    uint32_t queuedFrameIndex = frameIndex % GetQueuedFrameNum();
    const QueuedFrame& queuedFrame = m_QueuedFrames[queuedFrameIndex];

    NRI.Wait(*m_FrameFence, frameIndex >= GetQueuedFrameNum() ? 1 + frameIndex - GetQueuedFrameNum() : 0);
    NRI.ResetCommandAllocator(*queuedFrame.commandAllocator);
}

void Sample::RenderFrame(uint32_t frameIndex) {
    uint32_t queuedFrameIndex = frameIndex % GetQueuedFrameNum();
    const QueuedFrame& queuedFrame = m_QueuedFrames[queuedFrameIndex];

    // Acquire a swap chain texture
    uint32_t recycledSemaphoreIndex = frameIndex % (uint32_t)m_SwapChainTextures.size();
    nri::Fence* swapChainAcquireSemaphore = m_SwapChainTextures[recycledSemaphoreIndex].acquireSemaphore;

    uint32_t currentSwapChainTextureIndex = 0;
    NRI.AcquireNextTexture(*m_SwapChain, *swapChainAcquireSemaphore, currentSwapChainTextureIndex);

    const SwapChainTexture& swapChainTexture = m_SwapChainTextures[currentSwapChainTextureIndex];

    m_BackBuffer = &m_SwapChainTextures[currentSwapChainTextureIndex];

    // Record
    nri::TextureBarrierDesc textureTransitions[2] = {};
    nri::BarrierDesc barrierDesc = {};

    nri::CommandBuffer& commandBuffer = *queuedFrame.commandBuffer;
    NRI.BeginCommandBuffer(commandBuffer, m_DescriptorPool);
    {
        // Rendering
        textureTransitions[0].texture = m_BackBuffer->texture;
        textureTransitions[0].after = {nri::AccessBits::COPY_DESTINATION, nri::Layout::COPY_DESTINATION};
        textureTransitions[0].layerNum = 1;
        textureTransitions[0].mipNum = 1;

        textureTransitions[1].texture = m_RayTracingOutput;
        textureTransitions[1].before = {frameIndex == 0 ? nri::AccessBits::NONE : nri::AccessBits::COPY_SOURCE, frameIndex == 0 ? nri::Layout::UNDEFINED : nri::Layout::COPY_SOURCE};
        textureTransitions[1].after = {nri::AccessBits::SHADER_RESOURCE_STORAGE, nri::Layout::SHADER_RESOURCE_STORAGE};
        textureTransitions[1].layerNum = 1;
        textureTransitions[1].mipNum = 1;

        barrierDesc.textures = textureTransitions;
        barrierDesc.textureNum = 2;
        NRI.CmdBarrier(commandBuffer, barrierDesc);

        NRI.CmdSetPipelineLayout(commandBuffer, nri::BindPoint::RAY_TRACING, *m_PipelineLayout);
        NRI.CmdSetPipeline(commandBuffer, *m_Pipeline);

        nri::SetDescriptorSetDesc descriptorSet0 = {0, m_DescriptorSet};
        NRI.CmdSetDescriptorSet(commandBuffer, descriptorSet0);

        nri::DispatchRaysDesc dispatchRaysDesc = {};
        dispatchRaysDesc.raygenShaderRecord = {m_ShaderBindingTable, 0, m_ShaderGroupIdentifierSize, m_ShaderGroupIdentifierSize};
        dispatchRaysDesc.missShaderBindingTable = {m_ShaderBindingTable, m_MissShaderOffset, m_ShaderGroupIdentifierSize, m_ShaderGroupIdentifierSize};
        dispatchRaysDesc.hitShaderBindingTable = {m_ShaderBindingTable, m_HitShaderGroupOffset, m_ShaderGroupIdentifierSize, m_ShaderGroupIdentifierSize};
        dispatchRaysDesc.width = (uint16_t)GetOutputResolution().x;
        dispatchRaysDesc.height = (uint16_t)GetOutputResolution().y;
        dispatchRaysDesc.depth = 1;
        NRI.CmdDispatchRays(commandBuffer, dispatchRaysDesc);

        // Copy
        textureTransitions[1].before = textureTransitions[1].after;
        textureTransitions[1].after = {nri::AccessBits::COPY_SOURCE, nri::Layout::COPY_SOURCE};

        barrierDesc.textures = textureTransitions + 1;
        barrierDesc.textureNum = 1;
        NRI.CmdBarrier(commandBuffer, barrierDesc);

        NRI.CmdCopyTexture(commandBuffer, *m_BackBuffer->texture, nullptr, *m_RayTracingOutput, nullptr);

        // Present
        textureTransitions[0].before = textureTransitions[0].after;
        textureTransitions[0].after = {nri::AccessBits::NONE, nri::Layout::PRESENT, nri::StageBits::NONE};

        barrierDesc.textures = textureTransitions;
        barrierDesc.textureNum = 1;
        NRI.CmdBarrier(commandBuffer, barrierDesc);
    }
    NRI.EndCommandBuffer(commandBuffer);

    { // Submit
        nri::FenceSubmitDesc frameFence = {};
        frameFence.fence = m_FrameFence;
        frameFence.value = 1 + frameIndex;

        nri::FenceSubmitDesc textureAcquiredFence = {};
        textureAcquiredFence.fence = swapChainAcquireSemaphore;
        textureAcquiredFence.stages = nri::StageBits::ALL;

        nri::FenceSubmitDesc renderingFinishedFence = {};
        renderingFinishedFence.fence = swapChainTexture.releaseSemaphore;

        nri::FenceSubmitDesc signalFences[] = {renderingFinishedFence, frameFence};

        nri::QueueSubmitDesc queueSubmitDesc = {};
        queueSubmitDesc.waitFences = &textureAcquiredFence;
        queueSubmitDesc.waitFenceNum = 1;
        queueSubmitDesc.commandBuffers = &queuedFrame.commandBuffer;
        queueSubmitDesc.commandBufferNum = 1;
        queueSubmitDesc.signalFences = signalFences;
        queueSubmitDesc.signalFenceNum = helper::GetCountOf(signalFences);
        NRI.QueueSubmit(*m_GraphicsQueue, queueSubmitDesc);
    }

    // Present
    NRI.QueuePresent(*m_SwapChain, *swapChainTexture.releaseSemaphore, 0);
}

void Sample::CreateSwapChain(nri::Format& swapChainFormat) {
    nri::SwapChainDesc swapChainDesc = {};
    swapChainDesc.window = GetWindow();
    swapChainDesc.queue = m_GraphicsQueue;
    swapChainDesc.format = nri::SwapChainFormat::BT709_G22_8BIT;
    swapChainDesc.flags = (m_Vsync ? nri::SwapChainBits::VSYNC : nri::SwapChainBits::NONE) | nri::SwapChainBits::ALLOW_TEARING;
    swapChainDesc.width = (uint16_t)GetOutputResolution().x;
    swapChainDesc.height = (uint16_t)GetOutputResolution().y;
    swapChainDesc.textureNum = GetOptimalSwapChainTextureNum();
    swapChainDesc.queuedFrameNum = GetQueuedFrameNum();
    NRI_ABORT_ON_FAILURE(NRI.CreateSwapChain(*m_Device, swapChainDesc, m_SwapChain));

    uint32_t swapChainTextureNum = 0;
    nri::Texture* const* swapChainTextures = NRI.GetSwapChainTextures(*m_SwapChain, swapChainTextureNum);

    swapChainFormat = NRI.GetTextureDesc(*swapChainTextures[0]).format;

    m_SwapChainTextures.clear();
    for (uint32_t i = 0; i < swapChainTextureNum; i++) {
        nri::TextureViewDesc textureViewDesc = {swapChainTextures[i], nri::TextureView::COLOR_ATTACHMENT, swapChainFormat};

        nri::Descriptor* colorAttachment = nullptr;
        NRI_ABORT_ON_FAILURE(NRI.CreateTextureView(textureViewDesc, colorAttachment));

        nri::Fence* acquireSemaphore = nullptr;
        NRI_ABORT_ON_FAILURE(NRI.CreateFence(*m_Device, {nri::SWAPCHAIN_SEMAPHORE}, acquireSemaphore));

        nri::Fence* releaseSemaphore = nullptr;
        NRI_ABORT_ON_FAILURE(NRI.CreateFence(*m_Device, {nri::SWAPCHAIN_SEMAPHORE}, releaseSemaphore));

        SwapChainTexture& swapChainTexture = m_SwapChainTextures.emplace_back();

        swapChainTexture = {};
        swapChainTexture.acquireSemaphore = acquireSemaphore;
        swapChainTexture.releaseSemaphore = releaseSemaphore;
        swapChainTexture.texture = swapChainTextures[i];
        swapChainTexture.colorAttachment = colorAttachment;
        swapChainTexture.attachmentFormat = swapChainFormat;
    }
}

void Sample::CreateCommandBuffers() {
    m_QueuedFrames.resize(GetQueuedFrameNum());
    for (QueuedFrame& queuedFrame : m_QueuedFrames) {
        NRI_ABORT_ON_FAILURE(NRI.CreateCommandAllocator(*m_GraphicsQueue, queuedFrame.commandAllocator));
        NRI_ABORT_ON_FAILURE(NRI.CreateCommandBuffer(*queuedFrame.commandAllocator, queuedFrame.commandBuffer));
    }
}

void Sample::CreateRayTracingPipeline() {
    nri::DescriptorRangeDesc descriptorRanges[2] = {};
    descriptorRanges[0].descriptorNum = 1;
    descriptorRanges[0].descriptorType = nri::DescriptorType::STORAGE_TEXTURE;
    descriptorRanges[0].baseRegisterIndex = 0;
    descriptorRanges[0].shaderStages = nri::StageBits::RAYGEN_SHADER;

    descriptorRanges[1].descriptorNum = 1;
    descriptorRanges[1].descriptorType = nri::DescriptorType::ACCELERATION_STRUCTURE;
    descriptorRanges[1].baseRegisterIndex = 1;
    descriptorRanges[1].shaderStages = nri::StageBits::RAYGEN_SHADER;

    nri::DescriptorSetDesc descriptorSetDesc = {0, descriptorRanges, helper::GetCountOf(descriptorRanges)};

    nri::PipelineLayoutDesc pipelineLayoutDesc = {};
    pipelineLayoutDesc.descriptorSets = &descriptorSetDesc;
    pipelineLayoutDesc.descriptorSetNum = 1;
    pipelineLayoutDesc.shaderStages = nri::StageBits::RAYGEN_SHADER;
    NRI_ABORT_ON_FAILURE(NRI.CreatePipelineLayout(*m_Device, pipelineLayoutDesc, m_PipelineLayout));

    const nri::DeviceDesc& deviceDesc = NRI.GetDeviceDesc(*m_Device);
    utils::ShaderCodeStorage shaderCodeStorage;
    nri::ShaderDesc shaders[3] = {};
    if (m_NativeShaders && deviceDesc.graphicsAPI == nri::GraphicsAPI::METAL) {
        shaders[0] = LoadNativeMetalShader("RayTracingTriangle.rgen", nri::StageBits::RAYGEN_SHADER, shaderCodeStorage, "raygen");
        shaders[1] = LoadNativeMetalShader("RayTracingTriangle.rmiss", nri::StageBits::MISS_SHADER, shaderCodeStorage, "miss");
        shaders[2] = LoadNativeMetalShader("RayTracingTriangle.rchit", nri::StageBits::CLOSEST_HIT_SHADER, shaderCodeStorage, "closest_hit");
    } else {
        shaders[0] = utils::LoadShader(deviceDesc.graphicsAPI, "RayTracingTriangle.rgen", shaderCodeStorage, "raygen");
        shaders[1] = utils::LoadShader(deviceDesc.graphicsAPI, "RayTracingTriangle.rmiss", shaderCodeStorage, "miss");
        shaders[2] = utils::LoadShader(deviceDesc.graphicsAPI, "RayTracingTriangle.rchit", shaderCodeStorage, "closest_hit");
    }

    nri::ShaderLibraryDesc shaderLibrary = {};
    shaderLibrary.shaders = shaders;
    shaderLibrary.shaderNum = helper::GetCountOf(shaders);

    const nri::ShaderGroupDesc shaderGroupDescs[] = {{1}, {2}, {3}};

    nri::RayTracingPipelineDesc pipelineDesc = {};
    pipelineDesc.recursionMaxDepth = 1;
    pipelineDesc.rayPayloadMaxSize = 3 * sizeof(float);
    pipelineDesc.rayHitAttributeMaxSize = 2 * sizeof(float);
    pipelineDesc.pipelineLayout = m_PipelineLayout;
    pipelineDesc.shaderGroups = shaderGroupDescs;
    pipelineDesc.shaderGroupNum = helper::GetCountOf(shaderGroupDescs);
    pipelineDesc.shaderLibrary = &shaderLibrary;
    NRI_ABORT_ON_FAILURE(NRI.CreateRayTracingPipeline(*m_Device, pipelineDesc, m_Pipeline));
}

void Sample::CreateRayTracingOutput(nri::Format swapChainFormat) {
    nri::TextureDesc rayTracingOutputDesc = {};
    rayTracingOutputDesc.type = nri::TextureType::TEXTURE_2D;
    rayTracingOutputDesc.format = swapChainFormat;
    rayTracingOutputDesc.width = (uint16_t)GetOutputResolution().x;
    rayTracingOutputDesc.height = (uint16_t)GetOutputResolution().y;
    rayTracingOutputDesc.depth = 1;
    rayTracingOutputDesc.layerNum = 1;
    rayTracingOutputDesc.mipNum = 1;
    rayTracingOutputDesc.sampleNum = 1;
    rayTracingOutputDesc.usage = nri::TextureUsageBits::SHADER_RESOURCE_STORAGE;
    NRI_ABORT_ON_FAILURE(NRI.CreateTexture(*m_Device, rayTracingOutputDesc, m_RayTracingOutput));

    nri::MemoryDesc memoryDesc = {};
    NRI.GetTextureMemoryDesc(*m_RayTracingOutput, nri::MemoryLocation::DEVICE, memoryDesc);

    nri::AllocateMemoryDesc allocateMemoryDesc = {};
    allocateMemoryDesc.size = memoryDesc.size;
    allocateMemoryDesc.type = memoryDesc.type;

    nri::Memory* memory = nullptr;
    NRI_ABORT_ON_FAILURE(NRI.AllocateMemory(*m_Device, allocateMemoryDesc, memory));
    m_MemoryAllocations.push_back(memory);

    const nri::BindTextureMemoryDesc memoryBindingDesc = {m_RayTracingOutput, memory};
    NRI_ABORT_ON_FAILURE(NRI.BindTextureMemory(&memoryBindingDesc, 1));

    nri::TextureViewDesc textureViewDesc = {m_RayTracingOutput, nri::TextureView::STORAGE_TEXTURE, swapChainFormat};
    NRI_ABORT_ON_FAILURE(NRI.CreateTextureView(textureViewDesc, m_RayTracingOutputView));

    const nri::UpdateDescriptorRangeDesc updateDescriptorRangeDesc = {m_DescriptorSet, 0, 0, &m_RayTracingOutputView, 1};
    NRI.UpdateDescriptorRanges(&updateDescriptorRangeDesc, 1);
}

void Sample::CreateDescriptorSet() {
    nri::DescriptorPoolDesc descriptorPoolDesc = {};
    descriptorPoolDesc.storageTextureMaxNum = 1;
    descriptorPoolDesc.accelerationStructureMaxNum = 1;
    descriptorPoolDesc.descriptorSetMaxNum = 1;
    NRI_ABORT_ON_FAILURE(NRI.CreateDescriptorPool(*m_Device, descriptorPoolDesc, m_DescriptorPool));
    NRI_ABORT_ON_FAILURE(NRI.AllocateDescriptorSets(*m_DescriptorPool, *m_PipelineLayout, 0, &m_DescriptorSet, 1, 0));
}

void Sample::CreateBottomLevelAccelerationStructure() {
    const uint64_t vertexDataSize = 3 * 3 * sizeof(float);
    const uint64_t indexDataSize = 3 * sizeof(uint16_t);

    nri::Buffer* buffer = nullptr;
    nri::Memory* memory = nullptr;
    CreateUploadBuffer(vertexDataSize + indexDataSize, nri::BufferUsageBits::ACCELERATION_STRUCTURE_BUILD_INPUT, buffer, memory);

    const float positions[] = {-0.5f, -0.5f, 0.0f, 0.0f, 0.5f, 0.0f, 0.5f, -0.5f, 0.0f};
    const uint16_t indices[] = {0, 1, 2};

    uint8_t* data = (uint8_t*)NRI.MapBuffer(*buffer, 0, vertexDataSize + indexDataSize);
    memcpy(data, positions, sizeof(positions));
    memcpy(data + vertexDataSize, indices, sizeof(indices));
    NRI.UnmapBuffer(*buffer);

    nri::BottomLevelGeometryDesc object = {};
    object.type = nri::BottomLevelGeometryType::TRIANGLES;
    object.flags = nri::BottomLevelGeometryBits::OPAQUE_GEOMETRY;
    object.triangles.vertexBuffer = buffer;
    object.triangles.vertexFormat = nri::Format::RGB32_SFLOAT;
    object.triangles.vertexNum = 3;
    object.triangles.vertexStride = 3 * sizeof(float);
    object.triangles.indexBuffer = buffer;
    object.triangles.indexOffset = vertexDataSize;
    object.triangles.indexNum = 3;
    object.triangles.indexType = nri::IndexType::UINT16;

    nri::AccelerationStructureDesc accelerationStructureDesc = {};
    accelerationStructureDesc.type = nri::AccelerationStructureType::BOTTOM_LEVEL;
    accelerationStructureDesc.flags = BUILD_FLAGS;
    accelerationStructureDesc.geometryOrInstanceNum = 1;
    accelerationStructureDesc.geometries = &object;
    NRI_ABORT_ON_FAILURE(NRI.CreateAccelerationStructure(*m_Device, accelerationStructureDesc, m_BLAS));

    nri::MemoryDesc memoryDesc = {};
    NRI.GetAccelerationStructureMemoryDesc(*m_BLAS, nri::MemoryLocation::DEVICE, memoryDesc);

    nri::AllocateMemoryDesc allocateMemoryDesc = {};
    allocateMemoryDesc.size = memoryDesc.size;
    allocateMemoryDesc.type = memoryDesc.type;
    NRI_ABORT_ON_FAILURE(NRI.AllocateMemory(*m_Device, allocateMemoryDesc, m_BLASMemory));

    const nri::BindAccelerationStructureMemoryDesc memoryBindingDesc = {m_BLAS, m_BLASMemory};
    NRI_ABORT_ON_FAILURE(NRI.BindAccelerationStructureMemory(&memoryBindingDesc, 1));

    BuildBottomLevelAccelerationStructure(*m_BLAS, &object, 1);

    NRI.DestroyBuffer(buffer);
    NRI.FreeMemory(memory);
}

void Sample::CreateTopLevelAccelerationStructure() {
    nri::AccelerationStructureDesc accelerationStructureDesc = {};
    accelerationStructureDesc.type = nri::AccelerationStructureType::TOP_LEVEL;
    accelerationStructureDesc.flags = BUILD_FLAGS;
    accelerationStructureDesc.geometryOrInstanceNum = 1;
    NRI_ABORT_ON_FAILURE(NRI.CreateAccelerationStructure(*m_Device, accelerationStructureDesc, m_TLAS));

    nri::MemoryDesc memoryDesc = {};
    NRI.GetAccelerationStructureMemoryDesc(*m_TLAS, nri::MemoryLocation::DEVICE, memoryDesc);

    nri::AllocateMemoryDesc allocateMemoryDesc = {};
    allocateMemoryDesc.size = memoryDesc.size;
    allocateMemoryDesc.type = memoryDesc.type;
    NRI_ABORT_ON_FAILURE(NRI.AllocateMemory(*m_Device, allocateMemoryDesc, m_TLASMemory));

    const nri::BindAccelerationStructureMemoryDesc memoryBindingDesc = {m_TLAS, m_TLASMemory};
    NRI_ABORT_ON_FAILURE(NRI.BindAccelerationStructureMemory(&memoryBindingDesc, 1));

    nri::Buffer* buffer = nullptr;
    nri::Memory* memory = nullptr;
    CreateUploadBuffer(sizeof(nri::TopLevelInstance), nri::BufferUsageBits::ACCELERATION_STRUCTURE_BUILD_INPUT, buffer, memory);

    nri::TopLevelInstance geometryObjectInstance = {};
    geometryObjectInstance.accelerationStructureHandle = NRI.GetAccelerationStructureHandle(*m_BLAS);
    geometryObjectInstance.transform[0][0] = 1.0f;
    geometryObjectInstance.transform[1][1] = 1.0f;
    geometryObjectInstance.transform[2][2] = 1.0f;
    geometryObjectInstance.mask = 0xFF;
    geometryObjectInstance.flags = nri::TopLevelInstanceBits::FORCE_OPAQUE;

    void* data = NRI.MapBuffer(*buffer, 0, sizeof(geometryObjectInstance));
    memcpy(data, &geometryObjectInstance, sizeof(geometryObjectInstance));
    NRI.UnmapBuffer(*buffer);

    BuildTopLevelAccelerationStructure(*m_TLAS, 1, *buffer);

    NRI.DestroyBuffer(buffer);
    NRI.FreeMemory(memory);

    NRI_ABORT_ON_FAILURE(NRI.CreateAccelerationStructureDescriptor(*m_TLAS, m_TLASDescriptor));

    const nri::UpdateDescriptorRangeDesc updateDescriptorRangeDesc = {m_DescriptorSet, 1, 0, &m_TLASDescriptor, 1};
    NRI.UpdateDescriptorRanges(&updateDescriptorRangeDesc, 1);
}

void Sample::CreateUploadBuffer(uint64_t size, nri::BufferUsageBits usage, nri::Buffer*& buffer, nri::Memory*& memory) {
    nri::BufferDesc bufferDesc = {size, 0, usage};
    NRI_ABORT_ON_FAILURE(NRI.CreateBuffer(*m_Device, bufferDesc, buffer));

    nri::MemoryDesc memoryDesc = {};
    NRI.GetBufferMemoryDesc(*buffer, nri::MemoryLocation::HOST_UPLOAD, memoryDesc);

    nri::AllocateMemoryDesc allocateMemoryDesc = {};
    allocateMemoryDesc.size = memoryDesc.size;
    allocateMemoryDesc.type = memoryDesc.type;
    NRI_ABORT_ON_FAILURE(NRI.AllocateMemory(*m_Device, allocateMemoryDesc, memory));

    nri::BindBufferMemoryDesc bufferMemoryBindingDesc = {buffer, memory};
    NRI_ABORT_ON_FAILURE(NRI.BindBufferMemory(&bufferMemoryBindingDesc, 1));
}

void Sample::CreateScratchBuffer(nri::AccelerationStructure& accelerationStructure, nri::Buffer*& buffer, nri::Memory*& memory) {
    uint64_t scratchBufferSize = NRI.GetAccelerationStructureBuildScratchBufferSize(accelerationStructure);

    nri::BufferDesc bufferDesc = {scratchBufferSize, 0, nri::BufferUsageBits::SCRATCH};
    NRI_ABORT_ON_FAILURE(NRI.CreateBuffer(*m_Device, bufferDesc, buffer));

    nri::MemoryDesc memoryDesc = {};
    NRI.GetBufferMemoryDesc(*buffer, nri::MemoryLocation::DEVICE, memoryDesc);

    nri::AllocateMemoryDesc allocateMemoryDesc = {};
    allocateMemoryDesc.size = memoryDesc.size;
    allocateMemoryDesc.type = memoryDesc.type;
    NRI_ABORT_ON_FAILURE(NRI.AllocateMemory(*m_Device, allocateMemoryDesc, memory));

    nri::BindBufferMemoryDesc bufferMemoryBindingDesc = {buffer, memory};
    NRI_ABORT_ON_FAILURE(NRI.BindBufferMemory(&bufferMemoryBindingDesc, 1));
}

void Sample::BuildBottomLevelAccelerationStructure(nri::AccelerationStructure& accelerationStructure, const nri::BottomLevelGeometryDesc* objects, const uint32_t objectNum) {
    nri::Buffer* scratchBuffer = nullptr;
    nri::Memory* scratchBufferMemory = nullptr;
    CreateScratchBuffer(accelerationStructure, scratchBuffer, scratchBufferMemory);

    nri::CommandAllocator* commandAllocator = nullptr;
    NRI_ABORT_ON_FAILURE(NRI.CreateCommandAllocator(*m_GraphicsQueue, commandAllocator));

    nri::CommandBuffer* commandBuffer = nullptr;
    NRI_ABORT_ON_FAILURE(NRI.CreateCommandBuffer(*commandAllocator, commandBuffer));

    nri::QueueSubmitDesc queueSubmitDesc = {};
    queueSubmitDesc.commandBuffers = &commandBuffer;
    queueSubmitDesc.commandBufferNum = 1;

    NRI.BeginCommandBuffer(*commandBuffer, nullptr);
    {
        nri::BuildBottomLevelAccelerationStructureDesc desc = {};
        desc.dst = &accelerationStructure;
        desc.geometries = objects;
        desc.geometryNum = objectNum;
        desc.scratchBuffer = scratchBuffer;
        NRI.CmdBuildBottomLevelAccelerationStructures(*commandBuffer, &desc, 1);
    }
    NRI.EndCommandBuffer(*commandBuffer);

    NRI.QueueSubmit(*m_GraphicsQueue, queueSubmitDesc);
    NRI.QueueWaitIdle(m_GraphicsQueue);

    NRI.DestroyCommandBuffer(commandBuffer);
    NRI.DestroyCommandAllocator(commandAllocator);

    NRI.DestroyBuffer(scratchBuffer);
    NRI.FreeMemory(scratchBufferMemory);
}

void Sample::BuildTopLevelAccelerationStructure(nri::AccelerationStructure& accelerationStructure, uint32_t instanceNum, nri::Buffer& instanceBuffer) {
    nri::Buffer* scratchBuffer = nullptr;
    nri::Memory* scratchBufferMemory = nullptr;
    CreateScratchBuffer(accelerationStructure, scratchBuffer, scratchBufferMemory);

    nri::CommandAllocator* commandAllocator = nullptr;
    NRI_ABORT_ON_FAILURE(NRI.CreateCommandAllocator(*m_GraphicsQueue, commandAllocator));

    nri::CommandBuffer* commandBuffer = nullptr;
    NRI_ABORT_ON_FAILURE(NRI.CreateCommandBuffer(*commandAllocator, commandBuffer));

    nri::QueueSubmitDesc queueSubmitDesc = {};
    queueSubmitDesc.commandBuffers = &commandBuffer;
    queueSubmitDesc.commandBufferNum = 1;

    NRI.BeginCommandBuffer(*commandBuffer, nullptr);
    {
        nri::BuildTopLevelAccelerationStructureDesc desc = {};
        desc.dst = &accelerationStructure;
        desc.instanceNum = instanceNum;
        desc.instanceBuffer = &instanceBuffer;
        desc.scratchBuffer = scratchBuffer;
        NRI.CmdBuildTopLevelAccelerationStructures(*commandBuffer, &desc, 1);
    }
    NRI.EndCommandBuffer(*commandBuffer);

    NRI.QueueSubmit(*m_GraphicsQueue, queueSubmitDesc);
    NRI.QueueWaitIdle(m_GraphicsQueue);

    NRI.DestroyCommandBuffer(commandBuffer);
    NRI.DestroyCommandAllocator(commandAllocator);

    NRI.DestroyBuffer(scratchBuffer);
    NRI.FreeMemory(scratchBufferMemory);
}

void Sample::CreateShaderBindingTable() {
    const nri::DeviceDesc& deviceDesc = NRI.GetDeviceDesc(*m_Device);
    const uint64_t identifierSize = deviceDesc.shaderStage.rayTracing.shaderGroupIdentifierSize;
    const uint64_t tableAlignment = deviceDesc.memoryAlignment.shaderBindingTable;
    const uint32_t shaderBindingTableRecordStride = (uint32_t)helper::Align(identifierSize, tableAlignment);

    m_ShaderGroupIdentifierSize = identifierSize;
    m_MissShaderOffset = shaderBindingTableRecordStride;
    m_HitShaderGroupOffset = helper::Align(m_MissShaderOffset + identifierSize, tableAlignment);
    const uint64_t shaderBindingTableSize = helper::Align(m_HitShaderGroupOffset + identifierSize, tableAlignment);

    const nri::BufferDesc bufferDesc = {shaderBindingTableSize, 0, nri::BufferUsageBits::SHADER_BINDING_TABLE};
    NRI_ABORT_ON_FAILURE(NRI.CreateBuffer(*m_Device, bufferDesc, m_ShaderBindingTable));

    nri::MemoryDesc memoryDesc = {};
    NRI.GetBufferMemoryDesc(*m_ShaderBindingTable, nri::MemoryLocation::DEVICE, memoryDesc);

    nri::AllocateMemoryDesc allocateMemoryDesc = {};
    allocateMemoryDesc.size = memoryDesc.size;
    allocateMemoryDesc.type = memoryDesc.type;
    NRI_ABORT_ON_FAILURE(NRI.AllocateMemory(*m_Device, allocateMemoryDesc, m_ShaderBindingTableMemory));

    const nri::BindBufferMemoryDesc bufferMemoryBindingDesc = {m_ShaderBindingTable, m_ShaderBindingTableMemory};
    NRI_ABORT_ON_FAILURE(NRI.BindBufferMemory(&bufferMemoryBindingDesc, 1));

    nri::Buffer* buffer = nullptr;
    nri::Memory* memory = nullptr;
    CreateUploadBuffer(shaderBindingTableSize, nri::BufferUsageBits::NONE, buffer, memory);

    uint8_t* data = (uint8_t*)NRI.MapBuffer(*buffer, 0, shaderBindingTableSize);
    NRI_ABORT_ON_FAILURE(NRI.WriteShaderGroupIdentifiers(*m_Pipeline, 0, 3, shaderBindingTableRecordStride, data));
    NRI.UnmapBuffer(*buffer);

    nri::CommandAllocator* commandAllocator = nullptr;
    NRI_ABORT_ON_FAILURE(NRI.CreateCommandAllocator(*m_GraphicsQueue, commandAllocator));

    nri::CommandBuffer* commandBuffer = nullptr;
    NRI_ABORT_ON_FAILURE(NRI.CreateCommandBuffer(*commandAllocator, commandBuffer));

    nri::QueueSubmitDesc queueSubmitDesc = {};
    queueSubmitDesc.commandBuffers = &commandBuffer;
    queueSubmitDesc.commandBufferNum = 1;

    NRI.BeginCommandBuffer(*commandBuffer, nullptr);
    {
        nri::BufferBarrierDesc bufferBarrier = {};
        bufferBarrier.buffer = m_ShaderBindingTable;

        nri::BarrierDesc barrierDesc = {};
        barrierDesc.bufferNum = 1;
        barrierDesc.buffers = &bufferBarrier;

        bufferBarrier.after = {nri::AccessBits::COPY_DESTINATION};
        NRI.CmdBarrier(*commandBuffer, barrierDesc);

        NRI.CmdCopyBuffer(*commandBuffer, *m_ShaderBindingTable, 0, *buffer, 0, shaderBindingTableSize);

        bufferBarrier.before = bufferBarrier.after;
        bufferBarrier.after = {nri::AccessBits::SHADER_BINDING_TABLE};
        NRI.CmdBarrier(*commandBuffer, barrierDesc);
    }
    NRI.EndCommandBuffer(*commandBuffer);

    NRI.QueueSubmit(*m_GraphicsQueue, queueSubmitDesc);
    NRI.QueueWaitIdle(m_GraphicsQueue);

    NRI.DestroyCommandBuffer(commandBuffer);
    NRI.DestroyCommandAllocator(commandAllocator);

    NRI.DestroyBuffer(buffer);
    NRI.FreeMemory(memory);
}

SAMPLE_MAIN(Sample, 0);
