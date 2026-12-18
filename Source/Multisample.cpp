// © 2021 NVIDIA Corporation

// Compare attachment resolves with explicit resolves of a multisampled render target.

#include "NRIFramework.h"

struct ConstantBufferLayout {
    float color[3];
    float scale;
};

struct Vertex {
    float position[2];
    float uv[2];
};

static const Vertex g_VertexData[] = {
    {{-0.71f, -0.50f}, {0.0f, 0.0f}},
    {{0.00f, 0.71f}, {1.0f, 1.0f}},
    {{0.71f, -0.50f}, {0.0f, 1.0f}},
};

static const uint16_t g_IndexData[] = {0, 1, 2};

struct QueuedFrame {
    nri::CommandAllocator* commandAllocator;
    nri::CommandBuffer* commandBuffer;
    nri::Descriptor* constantBufferView;
    nri::DescriptorSet* constantBufferDescriptorSet;
    uint64_t constantBufferViewOffset;
};

class Sample : public SampleBase {
public:
    Sample() = default;

    ~Sample();

    bool Initialize(nri::GraphicsAPI graphicsAPI, bool) override;
    void LatencySleep(uint32_t frameIndex) override;
    void PrepareFrame(uint32_t frameIndex) override;
    void RenderFrame(uint32_t frameIndex) override;

private:
    NRIInterface NRI = {};
    nri::Device* m_Device = nullptr;
    nri::Streamer* m_Streamer = nullptr;
    nri::SwapChain* m_SwapChain = nullptr;
    nri::Queue* m_GraphicsQueue = nullptr;
    nri::Fence* m_FrameFence = nullptr;
    nri::DescriptorPool* m_DescriptorPool = nullptr;
    nri::PipelineLayout* m_PipelineLayout = nullptr;
    nri::Pipeline* m_Pipeline = nullptr;
    nri::DescriptorSet* m_TextureDescriptorSet = nullptr;
    nri::Descriptor* m_TextureShaderResource = nullptr;
    nri::Descriptor* m_AttachmentMsaa = nullptr;
    nri::Buffer* m_ConstantBuffer = nullptr;
    nri::Buffer* m_GeometryBuffer = nullptr;
    nri::Texture* m_Texture = nullptr;
    nri::Texture* m_TextureMsaa = nullptr;
    nri::AccessLayoutStage m_TextureMsaaLastState = {};

    std::vector<QueuedFrame> m_QueuedFrames = {};
    std::vector<SwapChainTexture> m_SwapChainTextures;
    std::vector<nri::Memory*> m_MemoryAllocations;

    uint64_t m_GeometryOffset = 0;
    bool m_RenderPassResolve = false;
    nri::ResolveOp m_ResolveOp = nri::ResolveOp::AVERAGE;
};

Sample::~Sample() {
    if (NRI.HasCore()) {
        NRI.DeviceWaitIdle(m_Device);

        for (QueuedFrame& queuedFrame : m_QueuedFrames) {
            NRI.DestroyCommandBuffer(queuedFrame.commandBuffer);
            NRI.DestroyCommandAllocator(queuedFrame.commandAllocator);
            NRI.DestroyDescriptor(queuedFrame.constantBufferView);
        }

        for (SwapChainTexture& swapChainTexture : m_SwapChainTextures) {
            NRI.DestroyFence(swapChainTexture.acquireSemaphore);
            NRI.DestroyFence(swapChainTexture.releaseSemaphore);
            NRI.DestroyDescriptor(swapChainTexture.colorAttachment);
        }

        NRI.DestroyPipeline(m_Pipeline);
        NRI.DestroyPipelineLayout(m_PipelineLayout);
        NRI.DestroyDescriptor(m_TextureShaderResource);
        NRI.DestroyDescriptor(m_AttachmentMsaa);
        NRI.DestroyBuffer(m_ConstantBuffer);
        NRI.DestroyBuffer(m_GeometryBuffer);
        NRI.DestroyTexture(m_Texture);
        NRI.DestroyTexture(m_TextureMsaa);
        NRI.DestroyDescriptorPool(m_DescriptorPool);
        NRI.DestroyFence(m_FrameFence);

        for (nri::Memory* memory : m_MemoryAllocations)
            NRI.FreeMemory(memory);
    }

    if (NRI.HasSwapChain())
        NRI.DestroySwapChain(m_SwapChain);

    if (NRI.HasStreamer())
        NRI.DestroyStreamer(m_Streamer);

    DestroyImgui();

    nri::nriDestroyDevice(m_Device);
}

bool Sample::Initialize(nri::GraphicsAPI graphicsAPI, bool) {
    // Adapters
    nri::AdapterDesc adapterDesc[2] = {};
    uint32_t adapterDescsNum = helper::GetCountOf(adapterDesc);
    NRI_ABORT_ON_FAILURE(nri::nriEnumerateAdapters(adapterDesc, adapterDescsNum));

    // Device
    nri::DeviceCreationDesc deviceCreationDesc = {};
    deviceCreationDesc.graphicsAPI = graphicsAPI;
    deviceCreationDesc.enableGraphicsAPIValidation = m_DebugAPI;
    deviceCreationDesc.enableVKSynchronizationValidation = VK_ENABLE_SYNCHRONIZATION_VALIDATION;
    deviceCreationDesc.enableNRIValidation = m_DebugNRI;
    deviceCreationDesc.enableD3D11CommandBufferEmulation = D3D11_ENABLE_COMMAND_BUFFER_EMULATION;
    deviceCreationDesc.disableD3D12EnhancedBarriers = D3D12_DISABLE_ENHANCED_BARRIERS;
    deviceCreationDesc.vkBindingOffsets = VK_BINDING_OFFSETS;
    deviceCreationDesc.adapterDesc = &adapterDesc[std::min(m_AdapterIndex, adapterDescsNum - 1)];
    deviceCreationDesc.allocationCallbacks = m_AllocationCallbacks;

    if (!(deviceCreationDesc.adapterDesc->supportedGraphicsAPIs & graphicsAPI))
        exit(NRIF_SKIP);

    NRI_ABORT_ON_FAILURE(nri::nriCreateDevice(deviceCreationDesc, m_Device));

    // NRI
    NRI_ABORT_ON_FAILURE(nri::nriGetInterface(*m_Device, NRI_INTERFACE(nri::CoreInterface), (nri::CoreInterface*)&NRI));
    NRI_ABORT_ON_FAILURE(nri::nriGetInterface(*m_Device, NRI_INTERFACE(nri::LegacyInterface), (nri::LegacyInterface*)&NRI));
    NRI_ABORT_ON_FAILURE(nri::nriGetInterface(*m_Device, NRI_INTERFACE(nri::HelperInterface), (nri::HelperInterface*)&NRI));
    NRI_ABORT_ON_FAILURE(nri::nriGetInterface(*m_Device, NRI_INTERFACE(nri::StreamerInterface), (nri::StreamerInterface*)&NRI));
    NRI_ABORT_ON_FAILURE(nri::nriGetInterface(*m_Device, NRI_INTERFACE(nri::SwapChainInterface), (nri::SwapChainInterface*)&NRI));

    // Create streamer
    nri::StreamerDesc streamerDesc = {};
    streamerDesc.dynamicBufferMemoryLocation = nri::MemoryLocation::HOST_UPLOAD;
    streamerDesc.dynamicBufferDesc = {0, 0, nri::BufferUsageBits::VERTEX | nri::BufferUsageBits::INDEX};
    streamerDesc.constantBufferMemoryLocation = nri::MemoryLocation::HOST_UPLOAD;
    streamerDesc.queuedFrameNum = GetQueuedFrameNum();
    streamerDesc.hostDataCapacity = IMGUI_HOST_DATA_CAPACITY;
    NRI_ABORT_ON_FAILURE(NRI.CreateStreamer(*m_Device, streamerDesc, m_Streamer));

    // Command queue
    NRI_ABORT_ON_FAILURE(NRI.GetQueue(*m_Device, nri::QueueType::GRAPHICS, 0, m_GraphicsQueue));

    // Fences
    NRI_ABORT_ON_FAILURE(NRI.CreateFence(*m_Device, {}, m_FrameFence));

    // Swap chain
    nri::Format swapChainFormat;
    {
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

        uint32_t swapChainTextureNum;
        nri::Texture* const* swapChainTextures = NRI.GetSwapChainTextures(*m_SwapChain, swapChainTextureNum);

        swapChainFormat = NRI.GetTextureDesc(*swapChainTextures[0]).format;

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

    // Multisampling support
    nri::FormatSupportBits formatSupportBits = NRI.GetFormatSupport(*m_Device, swapChainFormat);
    nri::Sample_t sampleNum = 1;
    if (formatSupportBits & nri::FormatSupportBits::MULTISAMPLE_8X)
        sampleNum = 8;
    else if (formatSupportBits & nri::FormatSupportBits::MULTISAMPLE_4X)
        sampleNum = 4;
    else if (formatSupportBits & nri::FormatSupportBits::MULTISAMPLE_2X)
        sampleNum = 2;

    if (sampleNum == 1) {
        printf("Multisampling is not supported\n");
        exit(NRIF_SKIP);
    }

    // Queued frames
    m_QueuedFrames.resize(GetQueuedFrameNum());
    for (QueuedFrame& queuedFrame : m_QueuedFrames) {
        NRI_ABORT_ON_FAILURE(NRI.CreateCommandAllocator(*m_GraphicsQueue, queuedFrame.commandAllocator));
        NRI_ABORT_ON_FAILURE(NRI.CreateCommandBuffer(*queuedFrame.commandAllocator, queuedFrame.commandBuffer));
    }

    { // Pipeline layout
        nri::SamplerDesc samplerDesc = {};
        samplerDesc.addressModes = {nri::AddressMode::MIRRORED_REPEAT, nri::AddressMode::MIRRORED_REPEAT};
        samplerDesc.filters = {nri::Filter::LINEAR, nri::Filter::LINEAR, nri::Filter::LINEAR};
        samplerDesc.anisotropy = 4;
        samplerDesc.mipMax = 16.0f;

        nri::RootConstantDesc rootConstant = {1, sizeof(float), nri::StageBits::FRAGMENT_SHADER};
        nri::RootSamplerDesc rootSampler = {0, samplerDesc, nri::StageBits::FRAGMENT_SHADER};

        nri::DescriptorRangeDesc setConstantBuffer = {0, 1, nri::DescriptorType::CONSTANT_BUFFER, nri::StageBits::ALL};

        nri::DescriptorRangeDesc setTexture = {0, 1, nri::DescriptorType::TEXTURE, nri::StageBits::FRAGMENT_SHADER};

        nri::DescriptorSetDesc descriptorSetDescs[] = {
            {0, &setConstantBuffer, 1},
            {1, &setTexture, 1},
        };

        nri::PipelineLayoutDesc pipelineLayoutDesc = {};
        pipelineLayoutDesc.rootRegisterSpace = 2; // see shader
        pipelineLayoutDesc.rootConstantNum = 1;
        pipelineLayoutDesc.rootConstants = &rootConstant;
        pipelineLayoutDesc.rootSamplerNum = 1;
        pipelineLayoutDesc.rootSamplers = &rootSampler;
        pipelineLayoutDesc.descriptorSetNum = helper::GetCountOf(descriptorSetDescs);
        pipelineLayoutDesc.descriptorSets = descriptorSetDescs;
        pipelineLayoutDesc.shaderStages = nri::StageBits::VERTEX_SHADER | nri::StageBits::FRAGMENT_SHADER;
        NRI_ABORT_ON_FAILURE(NRI.CreatePipelineLayout(*m_Device, pipelineLayoutDesc, m_PipelineLayout));

        nri::DescriptorPoolDesc descriptorPoolDesc = {};
        NRI_ABORT_ON_FAILURE(nri::nriAccumulateDescriptorPoolDesc(descriptorPoolDesc, descriptorSetDescs[0], GetQueuedFrameNum(), 0));
        NRI_ABORT_ON_FAILURE(nri::nriAccumulateDescriptorPoolDesc(descriptorPoolDesc, descriptorSetDescs[1], 1, 0));
        NRI_ABORT_ON_FAILURE(NRI.CreateDescriptorPool(*m_Device, descriptorPoolDesc, m_DescriptorPool));
    }

    // Pipeline
    const nri::DeviceDesc& deviceDesc = NRI.GetDeviceDesc(*m_Device);
    utils::ShaderCodeStorage shaderCodeStorage;
    {
        nri::VertexStreamDesc vertexStreamDesc = {};
        vertexStreamDesc.bindingSlot = 0;
        vertexStreamDesc.stride = deviceDesc.features.extendedDynamicState ? 0 : sizeof(Vertex);

        nri::VertexAttributeDesc vertexAttributeDesc[2] = {};
        {
            vertexAttributeDesc[0].format = nri::Format::RG32_SFLOAT;
            vertexAttributeDesc[0].streamIndex = 0;
            vertexAttributeDesc[0].offset = offsetof(Vertex, position);
            vertexAttributeDesc[0].d3d = {"POSITION", 0};
            vertexAttributeDesc[0].vk.location = {0};

            vertexAttributeDesc[1].format = nri::Format::RG32_SFLOAT;
            vertexAttributeDesc[1].streamIndex = 0;
            vertexAttributeDesc[1].offset = offsetof(Vertex, uv);
            vertexAttributeDesc[1].d3d = {"TEXCOORD", 0};
            vertexAttributeDesc[1].vk.location = {1};
        }

        nri::VertexInputDesc vertexInputDesc = {};
        vertexInputDesc.attributes = vertexAttributeDesc;
        vertexInputDesc.attributeNum = (uint8_t)helper::GetCountOf(vertexAttributeDesc);
        vertexInputDesc.streams = &vertexStreamDesc;
        vertexInputDesc.streamNum = 1;

        nri::InputAssemblyDesc inputAssemblyDesc = {};
        inputAssemblyDesc.topology = nri::Topology::TRIANGLE_LIST;

        nri::RasterizationDesc rasterizationDesc = {};
        rasterizationDesc.fillMode = nri::FillMode::SOLID;
        rasterizationDesc.cullMode = nri::CullMode::NONE;

        nri::ColorAttachmentDesc colorAttachmentDesc = {};
        colorAttachmentDesc.format = swapChainFormat;
        colorAttachmentDesc.colorWriteMask = nri::ColorWriteBits::RGBA;
        colorAttachmentDesc.blendEnabled = true;
        colorAttachmentDesc.colorBlend = {nri::BlendFactor::SRC_ALPHA, nri::BlendFactor::ONE_MINUS_SRC_ALPHA, nri::BlendOp::ADD};

        nri::OutputMergerDesc outputMergerDesc = {};
        outputMergerDesc.colors = &colorAttachmentDesc;
        outputMergerDesc.colorNum = 1;

        nri::ShaderDesc shaderStages[] = {
            utils::LoadShader(deviceDesc.graphicsAPI, deviceDesc.graphicsAPI == nri::GraphicsAPI::METAL ? "Triangle.vs" : "TriangleFlexibleMultiview.vs", shaderCodeStorage),
            utils::LoadShader(deviceDesc.graphicsAPI, "Triangle.fs", shaderCodeStorage),
        };

        nri::MultisampleDesc multisampleDesc = {};
        multisampleDesc.sampleMask = nri::ALL;
        multisampleDesc.sampleNum = sampleNum;
        multisampleDesc.alphaToCoverage = false;

        nri::GraphicsPipelineDesc graphicsPipelineDesc = {};
        graphicsPipelineDesc.pipelineLayout = m_PipelineLayout;
        graphicsPipelineDesc.vertexInput = &vertexInputDesc;
        graphicsPipelineDesc.inputAssembly = inputAssemblyDesc;
        graphicsPipelineDesc.rasterization = rasterizationDesc;
        graphicsPipelineDesc.multisample = &multisampleDesc;
        graphicsPipelineDesc.outputMerger = outputMergerDesc;
        graphicsPipelineDesc.shaders = shaderStages;
        graphicsPipelineDesc.shaderNum = helper::GetCountOf(shaderStages);
        NRI_ABORT_ON_FAILURE(NRI.CreateGraphicsPipeline(*m_Device, graphicsPipelineDesc, m_Pipeline));
    }

    // Load texture
    utils::Texture texture;
    std::string path = utils::GetFullPath("wood.dds", utils::DataFolder::TEXTURES);
    if (!utils::LoadTexture(path, texture))
        return false;

    // Resources
    const uint32_t constantBufferSize = helper::Align((uint32_t)sizeof(ConstantBufferLayout), deviceDesc.memoryAlignment.constantBufferOffset);
    constexpr uint64_t indexDataSize = sizeof(g_IndexData);
    constexpr uint64_t indexDataAlignedSize = helper::Align(indexDataSize, 16);
    constexpr uint64_t vertexDataSize = sizeof(g_VertexData);
    {
        { // Texture MSAA
            nri::TextureDesc textureDesc = {};
            textureDesc.type = nri::TextureType::TEXTURE_2D;
            textureDesc.usage = nri::TextureUsageBits::COLOR_ATTACHMENT;
            textureDesc.format = swapChainFormat;
            textureDesc.width = (nri::Dim_t)GetOutputResolution().x;
            textureDesc.height = (nri::Dim_t)GetOutputResolution().y;
            textureDesc.sampleNum = sampleNum;
            textureDesc.mipNum = 1;
            NRI_ABORT_ON_FAILURE(NRI.CreateTexture(*m_Device, textureDesc, m_TextureMsaa));
        }

        { // Read-only texture
            nri::TextureDesc textureDesc = {};
            textureDesc.type = nri::TextureType::TEXTURE_2D;
            textureDesc.usage = nri::TextureUsageBits::SHADER_RESOURCE;
            textureDesc.format = texture.GetFormat();
            textureDesc.width = texture.GetWidth();
            textureDesc.height = texture.GetHeight();
            textureDesc.mipNum = texture.GetMipNum();
            NRI_ABORT_ON_FAILURE(NRI.CreateTexture(*m_Device, textureDesc, m_Texture));
        }

        { // Constant buffer
            nri::BufferDesc bufferDesc = {};
            bufferDesc.size = constantBufferSize * GetQueuedFrameNum();
            bufferDesc.usage = nri::BufferUsageBits::CONSTANT;
            NRI_ABORT_ON_FAILURE(NRI.CreateBuffer(*m_Device, bufferDesc, m_ConstantBuffer));
        }

        { // Geometry buffer
            nri::BufferDesc bufferDesc = {};
            bufferDesc.size = indexDataAlignedSize + vertexDataSize;
            bufferDesc.usage = nri::BufferUsageBits::VERTEX | nri::BufferUsageBits::INDEX;
            NRI_ABORT_ON_FAILURE(NRI.CreateBuffer(*m_Device, bufferDesc, m_GeometryBuffer));

            m_GeometryOffset = indexDataAlignedSize;
        }

        // Bind to memory
        nri::ResourceGroupDesc resourceGroupDesc = {};
        resourceGroupDesc.memoryLocation = nri::MemoryLocation::HOST_UPLOAD;
        resourceGroupDesc.bufferNum = 1;
        resourceGroupDesc.buffers = &m_ConstantBuffer;

        m_MemoryAllocations.resize(1, nullptr);
        NRI_ABORT_ON_FAILURE(NRI.AllocateAndBindMemory(*m_Device, resourceGroupDesc, m_MemoryAllocations.data()));

        nri::Texture* textures[] = {m_TextureMsaa, m_Texture};

        resourceGroupDesc.memoryLocation = nri::MemoryLocation::DEVICE;
        resourceGroupDesc.bufferNum = 1;
        resourceGroupDesc.buffers = &m_GeometryBuffer;
        resourceGroupDesc.textureNum = helper::GetCountOf(textures);
        resourceGroupDesc.textures = textures;

        m_MemoryAllocations.resize(1 + NRI.CalculateAllocationNumber(*m_Device, resourceGroupDesc), nullptr);
        NRI_ABORT_ON_FAILURE(NRI.AllocateAndBindMemory(*m_Device, resourceGroupDesc, m_MemoryAllocations.data() + 1));
    }

    // Descriptors
    {
        { // Attachment MSAA
            nri::TextureViewDesc textureViewDesc = {m_TextureMsaa, nri::TextureView::COLOR_ATTACHMENT, swapChainFormat};
            NRI_ABORT_ON_FAILURE(NRI.CreateTextureView(textureViewDesc, m_AttachmentMsaa));
        }

        { // Read-only texture
            nri::TextureViewDesc textureViewDesc = {m_Texture, nri::TextureView::TEXTURE, texture.GetFormat()};
            NRI_ABORT_ON_FAILURE(NRI.CreateTextureView(textureViewDesc, m_TextureShaderResource));
        }

        // Constant buffer
        for (uint32_t i = 0; i < GetQueuedFrameNum(); i++) {
            nri::BufferViewDesc bufferViewDesc = {};
            bufferViewDesc.buffer = m_ConstantBuffer;
            bufferViewDesc.type = nri::BufferView::CONSTANT_BUFFER;
            bufferViewDesc.offset = i * constantBufferSize;
            bufferViewDesc.size = constantBufferSize;
            NRI_ABORT_ON_FAILURE(NRI.CreateBufferView(bufferViewDesc, m_QueuedFrames[i].constantBufferView));

            m_QueuedFrames[i].constantBufferViewOffset = bufferViewDesc.offset;
        }
    }

    { // Descriptor sets
        // Texture
        NRI_ABORT_ON_FAILURE(NRI.AllocateDescriptorSets(*m_DescriptorPool, *m_PipelineLayout, 1, &m_TextureDescriptorSet, 1, 0));

        nri::UpdateDescriptorRangeDesc updateTexture = {m_TextureDescriptorSet, 0, 0, &m_TextureShaderResource, 1};
        NRI.UpdateDescriptorRanges(&updateTexture, 1);

        // Constant buffer
        for (QueuedFrame& queuedFrame : m_QueuedFrames) {
            NRI_ABORT_ON_FAILURE(NRI.AllocateDescriptorSets(*m_DescriptorPool, *m_PipelineLayout, 0, &queuedFrame.constantBufferDescriptorSet, 1, 0));

            nri::UpdateDescriptorRangeDesc updateDescriptorRangeDesc = {queuedFrame.constantBufferDescriptorSet, 0, 0, &queuedFrame.constantBufferView, 1};
            NRI.UpdateDescriptorRanges(&updateDescriptorRangeDesc, 1);
        }
    }

    { // Upload data
        std::vector<uint8_t> geometryBufferData(indexDataAlignedSize + vertexDataSize);
        memcpy(&geometryBufferData[0], g_IndexData, indexDataSize);
        memcpy(&geometryBufferData[indexDataAlignedSize], g_VertexData, vertexDataSize);

        std::array<nri::TextureSubresourceUploadDesc, 16> subresources;
        for (uint32_t mip = 0; mip < texture.GetMipNum(); mip++)
            texture.GetSubresource(subresources[mip], mip);

        nri::TextureUploadDesc textureData = {};
        textureData.subresources = subresources.data();
        textureData.texture = m_Texture;
        textureData.after = {nri::AccessBits::SHADER_RESOURCE, nri::Layout::SHADER_RESOURCE};

        nri::BufferUploadDesc bufferData = {};
        bufferData.buffer = m_GeometryBuffer;
        bufferData.data = geometryBufferData.data();
        bufferData.after = {nri::AccessBits::INDEX_BUFFER | nri::AccessBits::VERTEX_BUFFER};
        NRI_ABORT_ON_FAILURE(NRI.UploadData(*m_GraphicsQueue, &textureData, 1, &bufferData, 1));
    }

    // User interface
    bool initialized = InitImgui(*m_Device);

    return initialized;
}

void Sample::LatencySleep(uint32_t frameIndex) {
    uint32_t queuedFrameIndex = frameIndex % GetQueuedFrameNum();
    const QueuedFrame& queuedFrame = m_QueuedFrames[queuedFrameIndex];

    NRI.Wait(*m_FrameFence, frameIndex >= GetQueuedFrameNum() ? 1 + frameIndex - GetQueuedFrameNum() : 0);
    NRI.ResetCommandAllocator(*queuedFrame.commandAllocator);
}

void Sample::PrepareFrame(uint32_t) {
    if (IsHalfTimeLimitReached())
        m_RenderPassResolve = !m_RenderPassResolve;

    ImGui::NewFrame();
    {
        ImGui::SetNextWindowPos(ImVec2(30, 30), ImGuiCond_Once);
        ImGui::SetNextWindowSize(ImVec2(0, 0));
        ImGui::Begin("Settings", nullptr, ImGuiWindowFlags_NoResize);
        {
            ImGui::Checkbox("Resolve within render pass", &m_RenderPassResolve);

            // Only supported resolve ops are listed, the selection falls back to the first one if the current op becomes unsupported
            const nri::DeviceDesc& deviceDesc = NRI.GetDeviceDesc(*m_Device);
            const nri::ResolveOpBits resolveOps = m_RenderPassResolve ? deviceDesc.resolve.attachment.color : deviceDesc.resolve.command.color;

            static const char* names[] = {
                "Average",
                "Min",
                "Max",
                "Sample zero",
            };
            static_assert(helper::GetCountOf(names) == (uint32_t)nri::ResolveOp::MAX_NUM, "Unexpected");

            const char* items[(uint32_t)nri::ResolveOp::MAX_NUM] = {};
            nri::ResolveOp ops[(uint32_t)nri::ResolveOp::MAX_NUM] = {};
            int itemNum = 0;
            int selected = 0;
            for (uint32_t i = 0; i < (uint32_t)nri::ResolveOp::MAX_NUM; i++) {
                if (resolveOps & (nri::ResolveOpBits)(1u << i)) {
                    if (m_ResolveOp == (nri::ResolveOp)i)
                        selected = itemNum;

                    items[itemNum] = names[i];
                    ops[itemNum++] = (nri::ResolveOp)i;
                }
            }

            if (itemNum > 1)
                ImGui::Combo("Resolve mode", &selected, items, itemNum);

            if (itemNum)
                m_ResolveOp = ops[selected];
        }
        ImGui::End();
    }
    ImGui::EndFrame();
    ImGui::Render();
}

void Sample::RenderFrame(uint32_t frameIndex) {
    nri::Dim_t w = (nri::Dim_t)GetOutputResolution().x;
    nri::Dim_t h = (nri::Dim_t)GetOutputResolution().y;

    uint32_t queuedFrameIndex = frameIndex % GetQueuedFrameNum();
    const QueuedFrame& queuedFrame = m_QueuedFrames[queuedFrameIndex];

    // Acquire a swap chain texture
    uint32_t recycledSemaphoreIndex = frameIndex % (uint32_t)m_SwapChainTextures.size();
    nri::Fence* swapChainAcquireSemaphore = m_SwapChainTextures[recycledSemaphoreIndex].acquireSemaphore;

    uint32_t currentSwapChainTextureIndex = 0;
    NRI.AcquireNextTexture(*m_SwapChain, *swapChainAcquireSemaphore, currentSwapChainTextureIndex);

    const SwapChainTexture& swapChainTexture = m_SwapChainTextures[currentSwapChainTextureIndex];

    // Update constants
    ConstantBufferLayout* commonConstants = (ConstantBufferLayout*)NRI.MapBuffer(*m_ConstantBuffer, queuedFrame.constantBufferViewOffset, sizeof(ConstantBufferLayout));
    if (commonConstants) {
        commonConstants->color[0] = 0.8f;
        commonConstants->color[1] = 0.5f;
        commonConstants->color[2] = 0.1f;
        commonConstants->scale = 1.0f;

        NRI.UnmapBuffer(*m_ConstantBuffer);
    }

    // Record commands
    nri::CommandBuffer* commandBuffer = queuedFrame.commandBuffer;
    NRI.BeginCommandBuffer(*commandBuffer, m_DescriptorPool);
    {
        nri::AccessLayoutStage resolveDstState = {};
        if (m_RenderPassResolve) {
            // On-the-fly resolve
            resolveDstState.access = nri::AccessBits::RESOLVE_ATTACHMENT_DESTINATION;
            resolveDstState.layout = nri::Layout::COLOR_ATTACHMENT;
            resolveDstState.stages = nri::StageBits::RESOLVE_ATTACHMENT;
        } else {
            // Explicit resolve
            resolveDstState.access = nri::AccessBits::RESOLVE_DESTINATION;
            resolveDstState.layout = nri::Layout::RESOLVE_DESTINATION;
            resolveDstState.stages = nri::StageBits::RESOLVE;
        }

        { // Barriers
            nri::TextureBarrierDesc textureBarriers[2] = {};
            textureBarriers[0].texture = swapChainTexture.texture;
            textureBarriers[0].after = resolveDstState;

            textureBarriers[1].texture = m_TextureMsaa;
            textureBarriers[1].before = m_TextureMsaaLastState;
            textureBarriers[1].after = {nri::AccessBits::COLOR_ATTACHMENT, nri::Layout::COLOR_ATTACHMENT, nri::StageBits::COLOR_ATTACHMENT};

            if (m_RenderPassResolve) {
                textureBarriers[1].after.access |= nri::AccessBits::RESOLVE_ATTACHMENT_SOURCE;
                textureBarriers[1].after.stages |= nri::StageBits::RESOLVE_ATTACHMENT;
            }

            bool isAlreadyAttachment = m_TextureMsaaLastState.access == textureBarriers[1].after.access;
            m_TextureMsaaLastState = textureBarriers[1].after;

            nri::BarrierDesc barrierGroup = {};
            barrierGroup.textureNum = isAlreadyAttachment ? 1 : 2;
            barrierGroup.textures = textureBarriers;
            NRI.CmdBarrier(*commandBuffer, barrierGroup);
        }

        { // Multisampling rendering
            nri::AttachmentDesc colorAttachmentDesc = {};
            colorAttachmentDesc.descriptor = m_AttachmentMsaa;
            colorAttachmentDesc.clearValue.color = {{1.0f, 1.0f, 1.0f, 1.0f}};
            colorAttachmentDesc.loadOp = nri::LoadOp::CLEAR;
            colorAttachmentDesc.resolveOp = m_ResolveOp;

            if (m_RenderPassResolve) {
                colorAttachmentDesc.storeOp = nri::StoreOp::DISCARD;
                colorAttachmentDesc.resolveDst = swapChainTexture.colorAttachment;
            } else
                colorAttachmentDesc.storeOp = nri::StoreOp::STORE;

            nri::RenderingDesc renderingDesc = {};
            renderingDesc.colorNum = 1;
            renderingDesc.colors = &colorAttachmentDesc;
            NRI.CmdBeginRendering(*commandBuffer, renderingDesc);
            {
                helper::Annotation annotation(NRI, *commandBuffer, "Triangle");

                NRI.CmdSetPipelineLayout(*commandBuffer, nri::BindPoint::GRAPHICS, *m_PipelineLayout);
                NRI.CmdSetPipeline(*commandBuffer, *m_Pipeline);

                const float transparency = 1.0f;
                nri::SetRootConstantsDesc rootConstant = {0, &transparency, 4};
                NRI.CmdSetRootConstants(*commandBuffer, rootConstant);

                NRI.CmdSetIndexBuffer(*commandBuffer, *m_GeometryBuffer, 0, nri::IndexType::UINT16);

                nri::VertexBufferDesc vertexBufferDesc = {};
                vertexBufferDesc.buffer = m_GeometryBuffer;
                vertexBufferDesc.offset = m_GeometryOffset;
                vertexBufferDesc.stride = sizeof(Vertex);
                NRI.CmdSetVertexBuffers(*commandBuffer, 0, &vertexBufferDesc, 1);

                nri::SetDescriptorSetDesc descriptorSet0 = {0, queuedFrame.constantBufferDescriptorSet};
                NRI.CmdSetDescriptorSet(*commandBuffer, descriptorSet0);

                nri::SetDescriptorSetDesc descriptorSet1 = {1, m_TextureDescriptorSet};
                NRI.CmdSetDescriptorSet(*commandBuffer, descriptorSet1);

                const nri::Viewport viewport = {0.0f, 0.0f, (float)w, (float)h, 0.0f, 1.0f};
                NRI.CmdSetViewports(*commandBuffer, &viewport, 1);

                nri::Rect scissor = {0, 0, w, h};
                NRI.CmdSetScissors(*commandBuffer, &scissor, 1);

                NRI.CmdDrawIndexed(*commandBuffer, {3, 1, 0, 0, 0});
            }
            NRI.CmdEndRendering(*commandBuffer);
        }

        if (!m_RenderPassResolve) {
            { // Barriers: prepare MSAA target for manual resolve
                nri::TextureBarrierDesc textureBarrier = {};
                textureBarrier.texture = m_TextureMsaa;
                textureBarrier.before = {nri::AccessBits::COLOR_ATTACHMENT, nri::Layout::COLOR_ATTACHMENT, nri::StageBits::COLOR_ATTACHMENT};
                textureBarrier.after = {nri::AccessBits::RESOLVE_SOURCE, nri::Layout::RESOLVE_SOURCE, nri::StageBits::RESOLVE}; // Sync to explicit resolve stage
                m_TextureMsaaLastState = textureBarrier.after;

                nri::BarrierDesc barrierGroup = {};
                barrierGroup.textureNum = 1;
                barrierGroup.textures = &textureBarrier;
                NRI.CmdBarrier(*commandBuffer, barrierGroup);
            }

            // Explicit resolve needs the multisampled contents stored by the render pass.
            NRI.CmdResolveTexture(*commandBuffer, *swapChainTexture.texture, nullptr, *m_TextureMsaa, nullptr, m_ResolveOp);
        }

        { // Barriers: prepare Swap Chain for Composition
            nri::TextureBarrierDesc textureBarrier = {};
            textureBarrier.texture = swapChainTexture.texture;
            textureBarrier.before = resolveDstState;
            textureBarrier.after = {nri::AccessBits::COLOR_ATTACHMENT, nri::Layout::COLOR_ATTACHMENT, nri::StageBits::COLOR_ATTACHMENT};

            nri::BarrierDesc barrierGroup = {};
            barrierGroup.textureNum = 1;
            barrierGroup.textures = &textureBarrier;
            NRI.CmdBarrier(*commandBuffer, barrierGroup);
        }

        { // Composition
            nri::AttachmentDesc colorAttachmentDesc = {};
            colorAttachmentDesc.descriptor = swapChainTexture.colorAttachment;

            nri::RenderingDesc renderingDesc = {};
            renderingDesc.colorNum = 1;
            renderingDesc.colors = &colorAttachmentDesc;

            const nri::ImguiRenderData imguiRenderData = CmdCopyImguiData(*commandBuffer, *m_Streamer);

            NRI.CmdBeginRendering(*commandBuffer, renderingDesc);
            {
                helper::Annotation annotation(NRI, *commandBuffer, "UI");

                CmdDrawImgui(*commandBuffer, imguiRenderData, swapChainTexture.attachmentFormat, 1.0f, true);
            }
            NRI.CmdEndRendering(*commandBuffer);
        }

        { // Barriers: transition to present
            nri::TextureBarrierDesc textureBarrier = {};
            textureBarrier.texture = swapChainTexture.texture;
            textureBarrier.before = {nri::AccessBits::COLOR_ATTACHMENT, nri::Layout::COLOR_ATTACHMENT, nri::StageBits::COLOR_ATTACHMENT};
            textureBarrier.after = {nri::AccessBits::NONE, nri::Layout::PRESENT, nri::StageBits::NONE};

            nri::BarrierDesc barrierGroup = {};
            barrierGroup.textureNum = 1;
            barrierGroup.textures = &textureBarrier;
            NRI.CmdBarrier(*commandBuffer, barrierGroup);
        }
    }
    NRI.EndCommandBuffer(*commandBuffer);

    { // Submit
        nri::FenceSubmitDesc textureAcquiredFence = {};
        textureAcquiredFence.fence = swapChainAcquireSemaphore;
        textureAcquiredFence.stages = m_RenderPassResolve ? nri::StageBits::RESOLVE_ATTACHMENT : nri::StageBits::RESOLVE;

        nri::FenceSubmitDesc renderingFinishedFence = {};
        renderingFinishedFence.fence = swapChainTexture.releaseSemaphore;

        nri::QueueSubmitDesc queueSubmitDesc = {};
        queueSubmitDesc.waitFences = &textureAcquiredFence;
        queueSubmitDesc.waitFenceNum = 1;
        queueSubmitDesc.commandBuffers = &queuedFrame.commandBuffer;
        queueSubmitDesc.commandBufferNum = 1;
        queueSubmitDesc.signalFences = &renderingFinishedFence;
        queueSubmitDesc.signalFenceNum = 1;
        NRI.QueueSubmit(*m_GraphicsQueue, queueSubmitDesc);
    }

    NRI.EndStreamerFrame(*m_Streamer);

    // Present
    NRI.QueuePresent(*m_SwapChain, *swapChainTexture.releaseSemaphore, 0);

    { // Signaling after "Present" improves D3D11 performance a bit
        nri::FenceSubmitDesc signalFence = {};
        signalFence.fence = m_FrameFence;
        signalFence.value = 1 + frameIndex;

        nri::QueueSubmitDesc queueSubmitDesc = {};
        queueSubmitDesc.signalFences = &signalFence;
        queueSubmitDesc.signalFenceNum = 1;
        NRI.QueueSubmit(*m_GraphicsQueue, queueSubmitDesc);
    }
}

SAMPLE_MAIN(Sample, 0);
