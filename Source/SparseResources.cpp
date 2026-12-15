// © 2026 NVIDIA Corporation

// Verify sparse tile bindings with deterministic uploads, readbacks and explicit queue fences

#include "TestShared.h"

#include "Extensions/NRISparse.h"
#include "Extensions/NRIWrapperVK.h"

#if (NRIF_PLATFORM == NRIF_WINDOWS)
#    include "Extensions/NRIWrapperD3D11.h"
#    include "Extensions/NRIWrapperD3D12.h"
#endif

#include <array>

constexpr uint64_t TILE_SIZE = nri::SPARSE_TILE_SIZE;

struct TextureData {
    nri::TextureRegionDesc region = {};
    nri::TextureDataLayoutDesc layout = {};
    uint32_t rowSize = 0;
    uint32_t rowNum = 0;
    std::vector<uint8_t> bytes;
};

class SparseTests {
public:
    explicit SparseTests(test::Context& context)
        : m_Context(context) {
    }

    bool Initialize();
    bool Run();

private:
    bool Begin();
    bool Submit();
    bool Bind(const nri::BindSparseBufferMemoryDesc* buffers, uint32_t bufferNum, const nri::BindSparseTextureMemoryDesc* textures = nullptr, uint32_t textureNum = 0, nri::Queue* queue = nullptr);
    bool Allocate(const nri::MemoryDesc& desc, uint64_t tileNum, nri::Memory*& memory, bool vma = false);
    bool CreateBuffer(uint64_t size, nri::Buffer*& buffer);
    bool CreateHostBuffer(uint64_t size, nri::MemoryLocation location, nri::Buffer*& buffer);
    bool CreateTexture(nri::TextureDesc desc, nri::Texture*& texture, nri::TextureSparseDesc& sparse);
    bool BindTexture(nri::Texture& texture, const nri::TextureDesc& desc, const nri::TextureSparseDesc& sparse);
    bool WriteBuffer(nri::Buffer& buffer, uint64_t offset, const std::vector<uint8_t>& bytes);
    bool ReadBuffer(nri::Buffer& buffer, uint64_t offset, const std::vector<uint8_t>& expected);
    TextureData MakeTextureData(nri::Format format, const nri::TextureRegionDesc& region, uint8_t seed, bool uniform = false) const;
    void TextureBarrier(nri::Texture& texture, const nri::TextureRegionDesc& region, const nri::AccessLayoutStage& before, const nri::AccessLayoutStage& after);
    bool WriteTexture(nri::Texture& texture, const TextureData& data, bool firstUse);
    bool ReadTexture(nri::Texture& texture, const TextureData& expected);
    bool RoundTrip(nri::Texture& texture, const TextureData& data, bool firstUse);
    bool TestBuffers();
    bool TestVma();
    bool TestMemoryLifecycle();
    bool TestTileOrder(bool is3D);
    bool TestTexture(nri::TextureDesc desc, const char* name);
    bool TestRepeatedTexture();
    bool TestAttachment(nri::Format format);
    bool TestMixed();
    bool TestQueues();
    bool TestWrappers();
    void Skip(const char* name);

    test::Context& m_Context;
    nri::SparseInterface m_Sparse = {};
    nri::Queue* m_Queue = nullptr;
    nri::CommandAllocator* m_Allocator = nullptr;
    nri::CommandBuffer* m_CommandBuffer = nullptr;
    nri::Fence* m_BindFence = nullptr;
    nri::Fence* m_WorkFence = nullptr;
    uint64_t m_BindValue = 0;
    uint64_t m_WorkValue = 0;
    uint32_t m_Skipped = 0;
};

void SparseTests::Skip(const char* name) {
    printf("SKIP  %s\n", name);
    m_Skipped++;
}

bool SparseTests::Initialize() {
    if (!m_Context.deviceDesc->tiers.sparseResources)
        return m_Context.Skip("Sparse resources are unsupported");

    TEST_CHECK(nri::nriGetInterface(*m_Context.device, NRI_INTERFACE(nri::SparseInterface), &m_Sparse));
    TEST_CHECK(m_Context.core.GetQueue(*m_Context.device, nri::QueueType::GRAPHICS, 0, m_Queue));
    TEST_CHECK(m_Context.CreateCommandObjects(*m_Queue, m_Allocator, m_CommandBuffer));
    TEST_CHECK(m_Context.core.CreateFence(*m_Context.device, {}, m_BindFence));
    m_Context.Track(m_BindFence);

    TEST_CHECK(m_Context.core.CreateFence(*m_Context.device, {}, m_WorkFence));
    m_Context.Track(m_WorkFence);
    printf("SparseResources: tier %u, tile size %u bytes\n", m_Context.deviceDesc->tiers.sparseResources, nri::SPARSE_TILE_SIZE);

    return true;
}

bool SparseTests::Begin() {
    m_Context.core.ResetCommandAllocator(*m_Allocator);
    TEST_CHECK(m_Context.core.BeginCommandBuffer(*m_CommandBuffer, nullptr));

    // Keep memory dependencies explicit when an allocation is reused through another alias
    nri::GlobalBarrierDesc global = {};
    global.before = {nri::AccessBits::COPY_DESTINATION, nri::StageBits::COPY};
    global.after = {nri::AccessBits::COPY_SOURCE | nri::AccessBits::COPY_DESTINATION, nri::StageBits::COPY};
    nri::BarrierDesc barrier = {};
    barrier.globals = &global;
    barrier.globalNum = 1;
    m_Context.core.CmdBarrier(*m_CommandBuffer, barrier);

    return true;
}

bool SparseTests::Submit() {
    TEST_CHECK(m_Context.core.EndCommandBuffer(*m_CommandBuffer));

    nri::FenceSubmitDesc wait = {m_BindFence, m_BindValue, nri::StageBits::ALL};
    nri::FenceSubmitDesc signal = {m_WorkFence, ++m_WorkValue, nri::StageBits::ALL};
    nri::QueueSubmitDesc submit = {};
    submit.waitFences = &wait;
    submit.waitFenceNum = m_BindValue ? 1 : 0;
    submit.commandBuffers = &m_CommandBuffer;
    submit.commandBufferNum = 1;
    submit.signalFences = &signal;
    submit.signalFenceNum = 1;
    TEST_CHECK(m_Context.core.QueueSubmit(*m_Queue, submit));
    m_Context.core.Wait(*m_WorkFence, m_WorkValue);

    return true;
}

bool SparseTests::Bind(const nri::BindSparseBufferMemoryDesc* buffers, uint32_t bufferNum, const nri::BindSparseTextureMemoryDesc* textures, uint32_t textureNum, nri::Queue* queue) {
    const nri::FenceSubmitDesc waits[] = {{m_WorkFence, m_WorkValue, nri::StageBits::ALL}, {m_BindFence, m_BindValue, nri::StageBits::ALL}};
    nri::FenceSubmitDesc signal = {m_BindFence, ++m_BindValue, nri::StageBits::ALL};
    nri::BindSparseMemoryDesc bind = {};
    bind.waitFences = waits;
    bind.waitFenceNum = 2;
    bind.buffers = buffers;
    bind.bufferNum = bufferNum;
    bind.textures = textures;
    bind.textureNum = textureNum;
    bind.signalFences = &signal;
    bind.signalFenceNum = 1;
    TEST_CHECK(m_Sparse.QueueBindSparseMemory(queue ? *queue : *m_Queue, bind));

    return true;
}

bool SparseTests::Allocate(const nri::MemoryDesc& desc, uint64_t tileNum, nri::Memory*& memory, bool vma) {
    nri::AllocateMemoryDesc allocation = {};
    allocation.type = desc.type;
    allocation.size = tileNum * TILE_SIZE;
    allocation.vma.enable = vma;
    allocation.vma.alignment = nri::SPARSE_TILE_SIZE;
    TEST_CHECK(m_Context.core.AllocateMemory(*m_Context.device, allocation, memory));
    m_Context.Track(memory);

    return true;
}

bool SparseTests::CreateBuffer(uint64_t size, nri::Buffer*& buffer) {
    nri::BufferDesc desc = {};
    desc.size = size;
    desc.usage = nri::BufferUsageBits::SPARSE;
    TEST_CHECK(m_Context.core.CreateBuffer(*m_Context.device, desc, buffer));
    m_Context.Track(buffer);

    return true;
}

bool SparseTests::CreateHostBuffer(uint64_t size, nri::MemoryLocation location, nri::Buffer*& buffer) {
    nri::BufferDesc desc = {};
    desc.size = size;

    return m_Context.CreateBuffer(desc, location, buffer);
}

bool SparseTests::WriteBuffer(nri::Buffer& buffer, uint64_t offset, const std::vector<uint8_t>& bytes) {
    nri::Buffer* upload = nullptr;
    TEST_CHECK(CreateHostBuffer(bytes.size(), nri::MemoryLocation::HOST_UPLOAD, upload));

    void* mapped = m_Context.core.MapBuffer(*upload, 0, nri::WHOLE_SIZE);
    TEST_CHECK(mapped);
    memcpy(mapped, bytes.data(), bytes.size());
    m_Context.core.UnmapBuffer(*upload);

    TEST_CHECK(Begin());
    m_Context.core.CmdCopyBuffer(*m_CommandBuffer, buffer, offset, *upload, 0, bytes.size());

    TEST_CHECK(Submit());

    return true;
}

bool SparseTests::ReadBuffer(nri::Buffer& buffer, uint64_t offset, const std::vector<uint8_t>& expected) {
    nri::Buffer* readback = nullptr;
    TEST_CHECK(CreateHostBuffer(expected.size(), nri::MemoryLocation::HOST_READBACK, readback));

    TEST_CHECK(Begin());
    m_Context.core.CmdCopyBuffer(*m_CommandBuffer, *readback, 0, buffer, offset, expected.size());

    TEST_CHECK(Submit());
    TEST_CHECK(test::VerifyBytes(m_Context.core, *readback, expected.data(), expected.size()));

    return true;
}

bool SparseTests::TestBuffers() {
    nri::Buffer* bufferA = nullptr;
    nri::Buffer* bufferB = nullptr;
    TEST_CHECK(CreateBuffer(3 * TILE_SIZE + 37, bufferA));
    TEST_CHECK(CreateBuffer(2 * TILE_SIZE, bufferB));

    nri::MemoryDesc memoryDesc = {};
    m_Context.core.GetBufferMemoryDesc(*bufferA, nri::MemoryLocation::DEVICE, memoryDesc);
    nri::Memory* firstMemory = nullptr;
    nri::Memory* secondMemory = nullptr;
    TEST_CHECK(Allocate(memoryDesc, 6, firstMemory));
    TEST_CHECK(Allocate(memoryDesc, 4, secondMemory));

    const nri::BindSparseBufferMemoryDesc bindings[] = {
        {bufferA, 0, TILE_SIZE, firstMemory, TILE_SIZE, false},
        {bufferA, TILE_SIZE, TILE_SIZE, firstMemory, 2 * TILE_SIZE, false},
        {bufferA, 2 * TILE_SIZE, nri::WHOLE_SIZE, secondMemory, TILE_SIZE, false},
        {bufferB, 0, nri::WHOLE_SIZE, firstMemory, 4 * TILE_SIZE, false},
    };
    TEST_CHECK(Bind(bindings, uint32_t(std::size(bindings))));

    std::vector<uint8_t> dataA(size_t(3 * TILE_SIZE + 37));
    std::vector<uint8_t> dataB(size_t(2 * TILE_SIZE));

    for (size_t i = 0; i < dataA.size(); i++)
        dataA[i] = uint8_t(i * 29 + (i / TILE_SIZE) * 53 + 7);

    for (size_t i = 0; i < dataB.size(); i++)
        dataB[i] = uint8_t(i * 11 + (i / TILE_SIZE) * 37 + 19);

    TEST_CHECK(WriteBuffer(*bufferA, 0, dataA));
    TEST_CHECK(WriteBuffer(*bufferB, 0, dataB));
    TEST_CHECK(ReadBuffer(*bufferA, 0, dataA));
    TEST_CHECK(ReadBuffer(*bufferB, 0, dataB));
    test::Report("buffers: batches, disjoint ranges, shared/multiple allocations, offsets, partial last tile and WHOLE_SIZE", true);

    nri::BindSparseBufferMemoryDesc repeated = {bufferB, 0, nri::WHOLE_SIZE, firstMemory, 3 * TILE_SIZE, true};
    TEST_CHECK(Bind(&repeated, 1));

    std::vector<uint8_t> tile(size_t(TILE_SIZE), 0);

    for (size_t i = 0; i < tile.size(); i++)
        tile[i] = uint8_t(i * 43 + 31);

    TEST_CHECK(WriteBuffer(*bufferB, 0, tile));

    std::copy(tile.begin(), tile.end(), dataB.begin());
    std::copy(tile.begin(), tile.end(), dataB.begin() + size_t(TILE_SIZE));
    TEST_CHECK(ReadBuffer(*bufferB, 0, dataB));
    test::Report("buffers: singleMemoryTile aliases", true);

    nri::BindSparseBufferMemoryDesc remap = {bufferA, TILE_SIZE, TILE_SIZE, nullptr, 0, false};
    TEST_CHECK(Bind(&remap, 1));

    if (m_Context.deviceDesc->tiers.sparseResources >= 2) {
        TEST_CHECK(WriteBuffer(*bufferA, TILE_SIZE, tile));
        std::vector<uint8_t> zero(size_t(TILE_SIZE), 0);
        TEST_CHECK(ReadBuffer(*bufferA, TILE_SIZE, zero));
        test::Report("buffers: unbound reads are zero and writes are discarded", true);
    } else
        Skip("buffers: unbound access requires tier 2");

    remap.memory = secondMemory;
    remap.memoryOffset = 0;
    TEST_CHECK(Bind(&remap, 1));
    TEST_CHECK(WriteBuffer(*bufferA, TILE_SIZE, tile));
    TEST_CHECK(ReadBuffer(*bufferA, TILE_SIZE, tile));
    TEST_CHECK(ReadBuffer(*bufferA, 0, std::vector<uint8_t>(dataA.begin(), dataA.begin() + size_t(TILE_SIZE))));

    return test::Report("buffers: rebind preserves unrelated tiles", true);
}

bool SparseTests::TestMemoryLifecycle() {
    nri::Buffer* buffer = nullptr;
    TEST_CHECK(CreateBuffer(TILE_SIZE, buffer));

    nri::MemoryDesc desc = {};
    m_Context.core.GetBufferMemoryDesc(*buffer, nri::MemoryLocation::DEVICE, desc);
    nri::Memory* first = nullptr;
    nri::Memory* middle = nullptr;
    nri::Memory* last = nullptr;
    nri::Memory* replacement = nullptr;
    nri::Memory* combined = nullptr;
    auto release = [&](nri::Memory*& memory) {
        m_Context.memories.erase(std::find(m_Context.memories.begin(), m_Context.memories.end(), memory));
        m_Context.core.FreeMemory(memory);
        memory = nullptr;
    };
    TEST_CHECK(Allocate(desc, 2, first));
    TEST_CHECK(Allocate(desc, 3, middle));
    TEST_CHECK(Allocate(desc, 2, last));
    // Reuse a hole while a higher allocation remains live
    release(middle);
    TEST_CHECK(Allocate(desc, 1, replacement));

    nri::BindSparseBufferMemoryDesc binding = {buffer, 0, nri::WHOLE_SIZE, last, TILE_SIZE, false};
    TEST_CHECK(Bind(&binding, 1));

    std::vector<uint8_t> bytes(size_t(TILE_SIZE), 0x91);
    TEST_CHECK(WriteBuffer(*buffer, 0, bytes));
    TEST_CHECK(ReadBuffer(*buffer, 0, bytes));
    // Adjacent free ranges must coalesce for the larger allocation
    release(first);
    release(replacement);
    TEST_CHECK(Allocate(desc, 4, combined));
    binding.memory = combined;
    binding.memoryOffset = 3 * TILE_SIZE;
    TEST_CHECK(Bind(&binding, 1));
    m_Context.core.Wait(*m_BindFence, m_BindValue);
    std::fill(bytes.begin(), bytes.end(), uint8_t(0x6C));
    TEST_CHECK(WriteBuffer(*buffer, 0, bytes));
    TEST_CHECK(ReadBuffer(*buffer, 0, bytes));
    // Shrinking the pool must preserve the lower live allocation
    release(last);
    TEST_CHECK(ReadBuffer(*buffer, 0, bytes));
    binding.memory = nullptr;
    TEST_CHECK(Bind(&binding, 1));
    m_Context.core.Wait(*m_BindFence, m_BindValue);
    // Grow the pool again after releasing its final allocation
    release(combined);
    TEST_CHECK(Allocate(desc, 2, first));
    binding.memory = first;
    binding.memoryOffset = TILE_SIZE;
    TEST_CHECK(Bind(&binding, 1));

    std::fill(bytes.begin(), bytes.end(), uint8_t(0x24));
    TEST_CHECK(WriteBuffer(*buffer, 0, bytes));
    TEST_CHECK(ReadBuffer(*buffer, 0, bytes));
    binding.memory = nullptr;
    TEST_CHECK(Bind(&binding, 1));
    m_Context.core.Wait(*m_BindFence, m_BindValue);
    release(first);

    return test::Report("memory slices: middle reuse, coalescing, tail release and pool regrowth", true);
}

bool SparseTests::TestTileOrder(bool is3D) {
    const char* name = is3D ? "3D consecutive memory tiles follow x/y/z order" : "2D consecutive memory tiles follow x/y order";
    const nri::FormatSupportBits required = is3D ? nri::FormatSupportBits::SPARSE_3D : nri::FormatSupportBits::SPARSE;

    if (!(m_Context.core.GetFormatSupport(*m_Context.device, nri::Format::RGBA8_UNORM) & required)) {
        Skip(name);

        return true;
    }

    nri::TextureDesc desc = {};
    desc.type = is3D ? nri::TextureType::TEXTURE_3D : nri::TextureType::TEXTURE_2D;
    desc.usage = nri::TextureUsageBits::SHADER_RESOURCE;
    desc.format = nri::Format::RGBA8_UNORM;
    desc.width = desc.height = is3D ? 128 : 512;
    desc.depth = is3D ? 128 : 1;
    desc.mipNum = desc.layerNum = desc.sampleNum = 1;
    nri::Texture* texture = nullptr;
    nri::TextureSparseDesc sparse = {};
    TEST_CHECK(CreateTexture(desc, texture, sparse));

    if (!sparse.standardMipNum) {
        Skip(name);

        return true;
    }

    nri::TextureRegionDesc region = {};
    region.width = nri::Dim_t(2 * sparse.tileWidth);
    region.height = nri::Dim_t(2 * sparse.tileHeight);
    region.depth = is3D ? nri::Dim_t(2 * sparse.tileDepth) : 1;
    region.planes = nri::PlaneBits::COLOR;
    TEST_CHECK((region.width <= desc.width) && (region.height <= desc.height) && (region.depth <= desc.depth));

    nri::MemoryDesc memoryDesc = {};
    m_Context.core.GetTextureMemoryDesc(*texture, nri::MemoryLocation::DEVICE, memoryDesc);
    const uint32_t tileNum = is3D ? 8 : 4;
    nri::Memory* memory = nullptr;
    TEST_CHECK(Allocate(memoryDesc, tileNum + 1, memory));

    nri::BindSparseTextureMemoryDesc binding = {texture, region, memory, TILE_SIZE, false};
    TEST_CHECK(Bind(nullptr, 0, &binding, 1));
    TextureData data = MakeTextureData(desc.format, region, 0, true);

    for (uint32_t z = 0; z < region.depth; z++) {
        for (uint32_t y = 0; y < region.height; y++) {
            for (uint32_t x = 0; x < region.width; x++) {
                const uint32_t tile = (x / sparse.tileWidth) + (y / sparse.tileHeight) * 2 + (z / sparse.tileDepth) * 4;
                const size_t offset = size_t(data.layout.offset + uint64_t(z) * data.layout.slicePitch + uint64_t(y) * data.layout.rowPitch + x * 4);
                memset(data.bytes.data() + offset, int(17 + tile * 23), 4);
            }
        }
    }
    TEST_CHECK(WriteTexture(*texture, data, true));
    binding.region.width = sparse.tileWidth;
    binding.region.height = sparse.tileHeight;
    binding.region.depth = sparse.tileDepth;
    binding.region.x = sparse.tileWidth;
    binding.region.y = sparse.tileHeight;
    binding.region.z = nri::Dim_t(is3D ? sparse.tileDepth : 0);

    // Probe each physical tile independently so a mapping permutation cannot cancel during readback
    for (uint32_t tile = 0; tile < tileNum; tile++) {
        binding.memoryOffset = (tile + 1) * TILE_SIZE;
        TEST_CHECK(Bind(nullptr, 0, &binding, 1));
        TEST_CHECK(ReadTexture(*texture, MakeTextureData(desc.format, binding.region, uint8_t(17 + tile * 23), true)));
    }

    return test::Report(name, true);
}

bool SparseTests::TestVma() {
    nri::Buffer* buffer = nullptr;
    TEST_CHECK(CreateBuffer(TILE_SIZE, buffer));

    nri::MemoryDesc desc = {};
    m_Context.core.GetBufferMemoryDesc(*buffer, nri::MemoryLocation::DEVICE, desc);
    nri::Memory* memory = nullptr;
    TEST_CHECK(Allocate(desc, 3, memory, true));

    nri::BindSparseBufferMemoryDesc binding = {buffer, 0, nri::WHOLE_SIZE, memory, TILE_SIZE, false};
    TEST_CHECK(Bind(&binding, 1));

    std::vector<uint8_t> bytes(size_t(TILE_SIZE), 0x5B);
    TEST_CHECK(WriteBuffer(*buffer, 0, bytes));
    TEST_CHECK(ReadBuffer(*buffer, 0, bytes));

    return test::Report("tile-aligned VMA suballocation", true);
}

bool SparseTests::CreateTexture(nri::TextureDesc desc, nri::Texture*& texture, nri::TextureSparseDesc& sparse) {
    desc.usage |= nri::TextureUsageBits::SPARSE;
    TEST_CHECK(m_Context.core.CreateTexture(*m_Context.device, desc, texture));
    m_Context.Track(texture);
    m_Sparse.GetTextureSparseDesc(*texture, sparse);
    TEST_CHECK((sparse.standardMipNum + sparse.packedMipNum) == desc.mipNum);
    TEST_CHECK(!sparse.packedMipNum || sparse.packedTileNum);

    return true;
}

bool SparseTests::BindTexture(nri::Texture& texture, const nri::TextureDesc& desc, const nri::TextureSparseDesc& sparse) {
    std::vector<nri::BindSparseTextureMemoryDesc> bindings;
    uint64_t tileNum = 1;

    for (uint32_t layer = 0; layer < desc.layerNum; layer++) {
        for (uint32_t mip = 0; mip < sparse.standardMipNum; mip++) {
            TEST_CHECK(sparse.tileWidth && sparse.tileHeight && sparse.tileDepth);
            nri::BindSparseTextureMemoryDesc binding = {};
            binding.texture = &texture;
            binding.region.mipOffset = nri::Dim_t(mip);
            binding.region.layerOffset = nri::Dim_t(layer);
            binding.region.planes = nri::PlaneBits::COLOR;
            binding.memoryOffset = tileNum * TILE_SIZE;
            bindings.push_back(binding);
            tileNum += uint64_t((test::GetMipSize(desc.width, mip) + sparse.tileWidth - 1) / sparse.tileWidth)
                * ((test::GetMipSize(desc.height, mip) + sparse.tileHeight - 1) / sparse.tileHeight)
                * ((test::GetMipSize(desc.depth, mip) + sparse.tileDepth - 1) / sparse.tileDepth);
        }

        if (sparse.packedMipNum) {
            nri::BindSparseTextureMemoryDesc binding = {};
            binding.texture = &texture;
            binding.region.mipOffset = nri::Dim_t(desc.mipNum - 1);
            binding.region.layerOffset = nri::Dim_t(layer);
            binding.region.x = 1;
            binding.region.y = 1;
            binding.region.z = 1;
            binding.region.width = 1;
            binding.region.height = 1;
            binding.region.depth = 1;
            binding.memoryOffset = tileNum * TILE_SIZE;
            binding.singleMemoryTile = sparse.packedTileNum == 1;
            bindings.push_back(binding);
            tileNum += sparse.packedTileNum;
        }
    }

    nri::MemoryDesc memoryDesc = {};
    m_Context.core.GetTextureMemoryDesc(texture, nri::MemoryLocation::DEVICE, memoryDesc);
    nri::Memory* memory = nullptr;
    TEST_CHECK(Allocate(memoryDesc, tileNum, memory));

    for (nri::BindSparseTextureMemoryDesc& binding : bindings)
        binding.memory = memory;

    TEST_CHECK(Bind(nullptr, 0, bindings.data(), uint32_t(bindings.size())));

    return true;
}

TextureData SparseTests::MakeTextureData(nri::Format format, const nri::TextureRegionDesc& region, uint8_t seed, bool uniform) const {
    const nri::FormatProps& props = *nri::nriGetFormatProps(format);
    TextureData data;
    data.region = region;
    data.rowSize = ((region.width + props.blockWidth - 1) / props.blockWidth) * props.stride;
    data.rowNum = (region.height + props.blockHeight - 1) / props.blockHeight;
    data.layout.rowPitch = test::Align(data.rowSize, std::max<uint32_t>(m_Context.deviceDesc->memoryAlignment.uploadBufferTextureRow, props.stride));
    data.layout.slicePitch = data.layout.rowPitch * data.rowNum;
    const uint32_t alignment = std::max<uint32_t>(m_Context.deviceDesc->memoryAlignment.uploadBufferTextureSlice, props.stride);

    while (data.layout.slicePitch % alignment)
        data.layout.slicePitch += data.layout.rowPitch;

    data.layout.offset = alignment;
    data.bytes.resize(size_t(data.layout.offset + uint64_t(data.layout.slicePitch) * region.depth), 0xCD);

    for (uint32_t z = 0; z < region.depth; z++) {
        for (uint32_t y = 0; y < data.rowNum; y++) {
            for (uint32_t x = 0; x < data.rowSize; x++)
                data.bytes[size_t(data.layout.offset + uint64_t(z) * data.layout.slicePitch + uint64_t(y) * data.layout.rowPitch + x)] = uniform ? seed : uint8_t(seed + x * 13 + y * 17 + z * 31);
        }
    }

    return data;
}

void SparseTests::TextureBarrier(nri::Texture& texture, const nri::TextureRegionDesc& region, const nri::AccessLayoutStage& before, const nri::AccessLayoutStage& after) {
    nri::TextureBarrierDesc textureBarrier = {};
    textureBarrier.texture = &texture;
    textureBarrier.before = before;
    textureBarrier.after = after;
    textureBarrier.mipOffset = region.mipOffset;
    textureBarrier.mipNum = 1;
    textureBarrier.layerOffset = region.layerOffset;
    textureBarrier.layerNum = 1;
    textureBarrier.planes = nri::PlaneBits::COLOR;
    nri::BarrierDesc barrier = {};
    barrier.textures = &textureBarrier;
    barrier.textureNum = 1;
    m_Context.core.CmdBarrier(*m_CommandBuffer, barrier);
}

bool SparseTests::WriteTexture(nri::Texture& texture, const TextureData& data, bool firstUse) {
    nri::Buffer* upload = nullptr;
    TEST_CHECK(CreateHostBuffer(data.bytes.size(), nri::MemoryLocation::HOST_UPLOAD, upload));

    void* mapped = m_Context.core.MapBuffer(*upload, 0, nri::WHOLE_SIZE);
    TEST_CHECK(mapped);
    memcpy(mapped, data.bytes.data(), data.bytes.size());
    m_Context.core.UnmapBuffer(*upload);

    TEST_CHECK(Begin());

    const nri::AccessLayoutStage before = firstUse
        ? nri::AccessLayoutStage{nri::AccessBits::NONE, nri::Layout::UNDEFINED, nri::StageBits::NONE}
        : nri::AccessLayoutStage{nri::AccessBits::COPY_SOURCE, nri::Layout::COPY_SOURCE, nri::StageBits::COPY};
    const nri::AccessLayoutStage copyDst = {nri::AccessBits::COPY_DESTINATION, nri::Layout::COPY_DESTINATION, nri::StageBits::COPY};
    const nri::AccessLayoutStage copySrc = {nri::AccessBits::COPY_SOURCE, nri::Layout::COPY_SOURCE, nri::StageBits::COPY};
    TextureBarrier(texture, data.region, before, copyDst);
    m_Context.core.CmdUploadBufferToTexture(*m_CommandBuffer, texture, data.region, *upload, data.layout);
    TextureBarrier(texture, data.region, copyDst, copySrc);

    TEST_CHECK(Submit());

    return true;
}

bool SparseTests::ReadTexture(nri::Texture& texture, const TextureData& expected) {
    nri::Buffer* readback = nullptr;
    TEST_CHECK(CreateHostBuffer(expected.bytes.size(), nri::MemoryLocation::HOST_READBACK, readback));

    TEST_CHECK(Begin());
    m_Context.core.CmdReadbackTextureToBuffer(*m_CommandBuffer, *readback, expected.layout, texture, expected.region);

    TEST_CHECK(Submit());

    const uint8_t* actual = (const uint8_t*)m_Context.core.MapBuffer(*readback, 0, nri::WHOLE_SIZE);
    TEST_CHECK(actual);
    bool passed = true;

    for (uint32_t z = 0; z < expected.region.depth; z++) {
        for (uint32_t y = 0; y < expected.rowNum; y++) {
            const size_t offset = size_t(expected.layout.offset + uint64_t(z) * expected.layout.slicePitch + uint64_t(y) * expected.layout.rowPitch);
            passed &= memcmp(actual + offset, expected.bytes.data() + offset, expected.rowSize) == 0;
        }
    }
    m_Context.core.UnmapBuffer(*readback);
    TEST_CHECK(passed);

    return true;
}

bool SparseTests::RoundTrip(nri::Texture& texture, const TextureData& data, bool firstUse) {
    TEST_CHECK(WriteTexture(texture, data, firstUse));
    TEST_CHECK(ReadTexture(texture, data));

    return true;
}

bool SparseTests::TestTexture(nri::TextureDesc desc, const char* name) {
    const nri::FormatSupportBits required = desc.type == nri::TextureType::TEXTURE_3D ? nri::FormatSupportBits::SPARSE_3D : nri::FormatSupportBits::SPARSE;

    if (!(m_Context.core.GetFormatSupport(*m_Context.device, desc.format) & required)) {
        Skip(name);

        return true;
    }

    nri::Texture* texture = nullptr;
    nri::TextureSparseDesc sparse = {};
    TEST_CHECK(CreateTexture(desc, texture, sparse));
    printf("INFO  %s: tiles %u x %u x %u, standard/packed mips %u/%u, packed tiles/layer %u\n", name,
        sparse.tileWidth, sparse.tileHeight, sparse.tileDepth, sparse.standardMipNum, sparse.packedMipNum, sparse.packedTileNum);
    TEST_CHECK(BindTexture(*texture, desc, sparse));

    std::vector<TextureData> subresources;

    for (uint32_t layer = 0; layer < desc.layerNum; layer++) {
        for (uint32_t mip = 0; mip < desc.mipNum; mip++) {
            nri::TextureRegionDesc region = {};
            region.width = nri::Dim_t(test::GetMipSize(desc.width, mip));
            region.height = nri::Dim_t(test::GetMipSize(desc.height, mip));
            region.depth = nri::Dim_t(test::GetMipSize(desc.depth, mip));
            region.mipOffset = nri::Dim_t(mip);
            region.layerOffset = nri::Dim_t(layer);
            region.planes = nri::PlaneBits::COLOR;
            subresources.push_back(MakeTextureData(desc.format, region, uint8_t(7 + mip * 23 + layer * 71)));
            TEST_CHECK(WriteTexture(*texture, subresources.back(), true));
        }
    }

    // Read after every mip and layer has been written to catch overlapping packed tails
    for (const TextureData& data : subresources)
        TEST_CHECK(ReadTexture(*texture, data));

    if (sparse.standardMipNum && (desc.width > sparse.tileWidth)) {
        nri::TextureRegionDesc region = {};
        region.x = nri::Dim_t(((desc.width - 1) / sparse.tileWidth) * sparse.tileWidth);
        region.y = nri::Dim_t(((desc.height - 1) / sparse.tileHeight) * sparse.tileHeight);
        region.z = nri::Dim_t(((desc.depth - 1) / sparse.tileDepth) * sparse.tileDepth);
        region.width = nri::Dim_t(desc.width - region.x);
        region.height = nri::Dim_t(desc.height - region.y);
        region.depth = nri::Dim_t(desc.depth - region.z);
        region.planes = nri::PlaneBits::COLOR;
        nri::MemoryDesc memoryDesc = {};
        m_Context.core.GetTextureMemoryDesc(*texture, nri::MemoryLocation::DEVICE, memoryDesc);
        nri::Memory* memory = nullptr;
        TEST_CHECK(Allocate(memoryDesc, 2, memory));
        nri::BindSparseTextureMemoryDesc binding = {texture, region, memory, TILE_SIZE, false};
        TEST_CHECK(Bind(nullptr, 0, &binding, 1));
        TextureData expected = subresources.front();
        const nri::FormatProps& props = *nri::nriGetFormatProps(desc.format);
        auto verifyUpdate = [&](const TextureData& update) {
            for (uint32_t z = 0; z < region.depth; z++) {
                for (uint32_t y = 0; y < update.rowNum; y++) {
                    const size_t src = size_t(update.layout.offset + uint64_t(z) * update.layout.slicePitch + uint64_t(y) * update.layout.rowPitch);
                    const size_t dst = size_t(expected.layout.offset + uint64_t(region.z + z) * expected.layout.slicePitch
                        + uint64_t(region.y / props.blockHeight + y) * expected.layout.rowPitch + (region.x / props.blockWidth) * props.stride);
                    memcpy(expected.bytes.data() + dst, update.bytes.data() + src, update.rowSize);
                }
            }

            return ReadTexture(*texture, expected);
        };
        const TextureData firstUpdate = MakeTextureData(desc.format, region, 0xB9);
        TEST_CHECK(RoundTrip(*texture, firstUpdate, false));
        TEST_CHECK(verifyUpdate(firstUpdate));
        binding.memory = nullptr;
        TEST_CHECK(Bind(nullptr, 0, &binding, 1));

        if (m_Context.deviceDesc->tiers.sparseResources >= 2) {
            TEST_CHECK(WriteTexture(*texture, MakeTextureData(desc.format, region, 0xF3), false));
            const TextureData zero = MakeTextureData(desc.format, region, 0, true);
            TEST_CHECK(ReadTexture(*texture, zero));
            TEST_CHECK(verifyUpdate(zero));
        }

        binding.memory = memory;
        TEST_CHECK(Bind(nullptr, 0, &binding, 1));
        const TextureData secondUpdate = MakeTextureData(desc.format, region, 0x63);
        TEST_CHECK(RoundTrip(*texture, secondUpdate, false));
        TEST_CHECK(verifyUpdate(secondUpdate));
    }
    return test::Report(name, true);
}

bool SparseTests::TestRepeatedTexture() {
    nri::TextureDesc desc = {};
    desc.type = nri::TextureType::TEXTURE_2D;
    desc.usage = nri::TextureUsageBits::SHADER_RESOURCE;
    desc.format = nri::Format::RGBA8_UNORM;
    desc.width = 512;
    desc.height = 256;
    desc.depth = 1;
    desc.layerNum = 1;
    desc.mipNum = 1;
    desc.sampleNum = 1;
    nri::Texture* texture = nullptr;
    nri::TextureSparseDesc sparse = {};
    TEST_CHECK(CreateTexture(desc, texture, sparse));

    if (!sparse.standardMipNum) {
        Skip("textures: repeated standard memory tile");

        return true;
    }

    nri::MemoryDesc memoryDesc = {};
    m_Context.core.GetTextureMemoryDesc(*texture, nri::MemoryLocation::DEVICE, memoryDesc);
    nri::Memory* memory = nullptr;
    TEST_CHECK(Allocate(memoryDesc, 2, memory));

    nri::BindSparseTextureMemoryDesc binding = {};
    binding.texture = texture;
    binding.memory = memory;
    binding.memoryOffset = TILE_SIZE;
    binding.singleMemoryTile = true;
    TEST_CHECK(Bind(nullptr, 0, &binding, 1));

    nri::TextureRegionDesc firstTile = {};
    firstTile.width = sparse.tileWidth;
    firstTile.height = sparse.tileHeight;
    firstTile.depth = 1;
    firstTile.planes = nri::PlaneBits::COLOR;
    TEST_CHECK(WriteTexture(*texture, MakeTextureData(desc.format, firstTile, 0x5A, true), true));

    nri::TextureRegionDesc whole = firstTile;
    whole.width = desc.width;
    whole.height = desc.height;
    TEST_CHECK(ReadTexture(*texture, MakeTextureData(desc.format, whole, 0x5A, true)));

    return test::Report("textures: singleMemoryTile aliases", true);
}

bool SparseTests::TestMixed() {
    nri::Buffer* buffer = nullptr;
    TEST_CHECK(CreateBuffer(TILE_SIZE, buffer));

    nri::TextureDesc desc = {};
    desc.type = nri::TextureType::TEXTURE_2D;
    desc.usage = nri::TextureUsageBits::SHADER_RESOURCE;
    desc.format = nri::Format::RGBA8_UNORM;
    desc.width = 1;
    desc.height = 1;
    desc.depth = 1;
    desc.mipNum = 1;
    desc.layerNum = 1;
    desc.sampleNum = 1;
    nri::Texture* texture = nullptr;
    nri::TextureSparseDesc sparse = {};
    TEST_CHECK(CreateTexture(desc, texture, sparse));

    nri::MemoryDesc bufferMemory = {};
    nri::MemoryDesc textureMemory = {};
    m_Context.core.GetBufferMemoryDesc(*buffer, nri::MemoryLocation::DEVICE, bufferMemory);
    m_Context.core.GetTextureMemoryDesc(*texture, nri::MemoryLocation::DEVICE, textureMemory);
    nri::Memory* first = nullptr;
    nri::Memory* second = nullptr;
    TEST_CHECK(Allocate(bufferMemory, 2, first));

    if ((bufferMemory.type == textureMemory.type) && m_Context.deviceDesc->tiers.memory)
        second = first;
    else
        TEST_CHECK(Allocate(textureMemory, 2, second));

    nri::BindSparseBufferMemoryDesc bufferBinding = {buffer, 0, nri::WHOLE_SIZE, first, 0, false};
    nri::BindSparseTextureMemoryDesc textureBinding = {};
    textureBinding.texture = texture;
    textureBinding.memory = second;
    textureBinding.memoryOffset = TILE_SIZE;
    TEST_CHECK(Bind(&bufferBinding, 1, &textureBinding, 1));

    std::vector<uint8_t> bytes(size_t(TILE_SIZE), 0x37);
    TEST_CHECK(WriteBuffer(*buffer, 0, bytes));
    TEST_CHECK(ReadBuffer(*buffer, 0, bytes));

    nri::TextureRegionDesc region = {};
    region.width = region.height = region.depth = 1;
    region.planes = nri::PlaneBits::COLOR;
    TEST_CHECK(RoundTrip(*texture, MakeTextureData(desc.format, region, 0x87), true));

    return test::Report("mixed buffer/texture binding batch and all-packed texture", true);
}

bool SparseTests::TestAttachment(nri::Format format) {
    constexpr nri::FormatSupportBits required = nri::FormatSupportBits::SPARSE | nri::FormatSupportBits::COLOR_ATTACHMENT;

    if ((m_Context.core.GetFormatSupport(*m_Context.device, format) & required) != uint32_t(required)) {
        Skip("sparse attachment rect clear");

        return true;
    }

    const bool isInteger = format == nri::Format::RGBA8_UINT;
    nri::TextureDesc desc = {};
    desc.type = nri::TextureType::TEXTURE_2D;
    desc.usage = nri::TextureUsageBits::COLOR_ATTACHMENT;
    desc.format = format;
    desc.width = desc.height = 256;

    if (isInteger)
        desc.optimizedClearValue.color.ui = {17, 31, 53, 71};

    desc.depth = desc.layerNum = desc.mipNum = desc.sampleNum = 1;
    nri::Texture* texture = nullptr;
    nri::TextureSparseDesc sparse = {};
    desc.usage |= nri::TextureUsageBits::SPARSE;
    const nri::Result result = m_Context.core.CreateTexture(*m_Context.device, desc, texture);

    if (result == nri::Result::UNSUPPORTED) {
        Skip("sparse attachment format/usage combination");

        return true;
    }

    TEST_CHECK(result);
    m_Context.Track(texture);
    m_Sparse.GetTextureSparseDesc(*texture, sparse);
    TEST_CHECK((sparse.standardMipNum + sparse.packedMipNum) == desc.mipNum);
    TEST_CHECK(BindTexture(*texture, desc, sparse));

    nri::TextureRegionDesc region = {};
    region.width = desc.width;
    region.height = desc.height;
    region.depth = 1;
    region.planes = nri::PlaneBits::COLOR;
    TextureData expected = MakeTextureData(desc.format, region, 0, true);
    TEST_CHECK(WriteTexture(*texture, expected, true));

    nri::TextureViewDesc view = {};
    view.texture = texture;
    view.type = nri::TextureView::COLOR_ATTACHMENT;
    nri::Descriptor* descriptor = nullptr;
    TEST_CHECK(m_Context.core.CreateTextureView(view, descriptor));
    m_Context.Track(descriptor);

    const nri::AccessLayoutStage copySrc = {nri::AccessBits::COPY_SOURCE, nri::Layout::COPY_SOURCE, nri::StageBits::COPY};
    const nri::AccessLayoutStage attachment = {nri::AccessBits::COLOR_ATTACHMENT, nri::Layout::COLOR_ATTACHMENT, nri::StageBits::COLOR_ATTACHMENT};
    nri::AttachmentDesc color = {};
    color.descriptor = descriptor;
    color.loadOp = nri::LoadOp::LOAD;
    color.storeOp = nri::StoreOp::STORE;
    nri::RenderingDesc rendering = {};
    rendering.colors = &color;
    rendering.colorNum = 1;
    nri::ClearAttachmentDesc clear = {};
    clear.planes = nri::PlaneBits::COLOR;

    if (isInteger)
        clear.value.color.ui = {17, 31, 53, 71};
    else
        clear.value.color.f = {1.0f, 0.0f, 0.0f, 1.0f};

    auto clearRect = [&](const nri::Rect& rect) {
        TEST_CHECK(Begin());
        TextureBarrier(*texture, region, copySrc, attachment);
        m_Context.core.CmdBeginRendering(*m_CommandBuffer, rendering);
        m_Context.core.CmdClearAttachments(*m_CommandBuffer, &clear, 1, &rect, 1);
        m_Context.core.CmdEndRendering(*m_CommandBuffer);
        TextureBarrier(*texture, region, attachment, copySrc);
        TEST_CHECK(Submit());

        for (uint32_t y = uint32_t(rect.y); y < (uint32_t(rect.y) + rect.height); y++) {
            for (uint32_t x = uint32_t(rect.x); x < (uint32_t(rect.x) + rect.width); x++) {
                const size_t offset = size_t(expected.layout.offset + uint64_t(y) * expected.layout.rowPitch + x * 4);
                expected.bytes[offset] = isInteger ? 17 : 255;
                expected.bytes[offset + 1] = isInteger ? 31 : 0;
                expected.bytes[offset + 2] = isInteger ? 53 : 0;
                expected.bytes[offset + 3] = isInteger ? 71 : 255;
            }
        }
        TEST_CHECK(ReadTexture(*texture, expected));

        return true;
    };
    TEST_CHECK(clearRect({17, 13, 47, 29}));

    if (sparse.standardMipNum && (desc.width > sparse.tileWidth)) {
        nri::MemoryDesc memoryDesc = {};
        m_Context.core.GetTextureMemoryDesc(*texture, nri::MemoryLocation::DEVICE, memoryDesc);
        nri::Memory* memory = nullptr;
        TEST_CHECK(Allocate(memoryDesc, 2, memory));
        nri::BindSparseTextureMemoryDesc binding = {};
        binding.texture = texture;
        binding.region.x = sparse.tileWidth;
        binding.region.width = sparse.tileWidth;
        binding.region.height = sparse.tileHeight;
        binding.region.depth = 1;
        binding.memory = memory;
        binding.memoryOffset = TILE_SIZE;
        TEST_CHECK(Bind(nullptr, 0, &binding, 1));
        TEST_CHECK(clearRect({int16_t(sparse.tileWidth), 0, sparse.tileWidth, sparse.tileHeight}));
    }

    return test::Report(isInteger ? "sparse integer attachment clears initialize rebound tiles and preserve neighbors" : "sparse color attachment clears initialize rebound tiles and preserve neighbors", true);
}

bool SparseTests::TestQueues() {
    TEST_CHECK(Bind(nullptr, 0));
    m_Context.core.Wait(*m_BindFence, m_BindValue);
    TEST_CHECK(m_Context.core.GetFenceValue(*m_BindFence) >= m_BindValue);

    nri::Fence* extra = nullptr;
    TEST_CHECK(m_Context.core.CreateFence(*m_Context.device, {}, extra));
    m_Context.Track(extra);

    const nri::FenceSubmitDesc waits[] = {{m_BindFence, m_BindValue, nri::StageBits::NONE}, {m_WorkFence, m_WorkValue, nri::StageBits::ALL}};
    const nri::FenceSubmitDesc signals[] = {{m_BindFence, ++m_BindValue, nri::StageBits::ALL}, {extra, 1, nri::StageBits::NONE}};
    nri::BindSparseMemoryDesc empty = {};
    empty.waitFences = waits;
    empty.waitFenceNum = 2;
    empty.signalFences = signals;
    empty.signalFenceNum = 2;
    TEST_CHECK(m_Sparse.QueueBindSparseMemory(*m_Queue, empty));
    m_Context.core.Wait(*extra, 1);
    test::Report("fence-only bind, multiple waits/signals and ignored fence stages", true);

    for (nri::QueueType type : {nri::QueueType::COMPUTE, nri::QueueType::COPY}) {
        const char* name = type == nri::QueueType::COMPUTE ? "sparse bindings on COMPUTE" : "sparse bindings on COPY";
        const bool supported = type == nri::QueueType::COMPUTE ? m_Context.deviceDesc->features.sparseBindingOnCompute : m_Context.deviceDesc->features.sparseBindingOnCopy;

        if (!supported || !m_Context.adapterDesc.queueNum[uint32_t(type)]) {
            Skip(name);
            continue;
        }

        nri::Queue* queue = nullptr;
        TEST_CHECK(m_Context.core.GetQueue(*m_Context.device, type, 0, queue));
        nri::Buffer* buffer = nullptr;
        TEST_CHECK(CreateBuffer(TILE_SIZE, buffer));
        nri::MemoryDesc memoryDesc = {};
        m_Context.core.GetBufferMemoryDesc(*buffer, nri::MemoryLocation::DEVICE, memoryDesc);
        nri::Memory* memory = nullptr;
        TEST_CHECK(Allocate(memoryDesc, 1, memory));
        nri::BindSparseBufferMemoryDesc binding = {buffer, 0, nri::WHOLE_SIZE, memory, 0, false};
        TEST_CHECK(Bind(&binding, 1, nullptr, 0, queue));
        std::vector<uint8_t> bytes(size_t(TILE_SIZE), uint8_t(37 + uint32_t(type)));
        TEST_CHECK(WriteBuffer(*buffer, 0, bytes));
        TEST_CHECK(ReadBuffer(*buffer, 0, bytes));
        test::Report(name, true);
    }

    return true;
}

bool SparseTests::TestWrappers() {
    nri::Buffer* originalBuffer = nullptr;
    TEST_CHECK(CreateBuffer(TILE_SIZE, originalBuffer));

    nri::TextureDesc desc = {};
    desc.type = nri::TextureType::TEXTURE_2D;
    desc.usage = nri::TextureUsageBits::SHADER_RESOURCE;
    desc.format = nri::Format::RGBA8_UNORM;
    desc.width = desc.height = 256;
    desc.depth = desc.mipNum = desc.layerNum = desc.sampleNum = 1;
    nri::Texture* originalTexture = nullptr;
    nri::TextureSparseDesc sparse = {};
    TEST_CHECK(CreateTexture(desc, originalTexture, sparse));

    nri::Buffer* buffer = nullptr;
    nri::Texture* texture = nullptr;
    const uint64_t nativeBuffer = m_Context.core.GetBufferNativeObject(originalBuffer);
    const uint64_t nativeTexture = m_Context.core.GetTextureNativeObject(originalTexture);

    // Insert borrowed wrappers first so cleanup destroys them before their native owners
    if (m_Context.deviceDesc->graphicsAPI == nri::GraphicsAPI::VK) {
        nri::WrapperVKInterface wrapper = {};
        TEST_CHECK(nri::nriGetInterface(*m_Context.device, NRI_INTERFACE(nri::WrapperVKInterface), &wrapper));
        nri::BufferVKDesc bufferDesc = {};
        bufferDesc.vkBuffer = nativeBuffer;
        bufferDesc.size = TILE_SIZE;
        bufferDesc.deviceAddress = m_Context.core.GetBufferDeviceAddress(*originalBuffer);
        bufferDesc.vkBufferCreateFlags = 0x7; // SPARSE_BINDING | SPARSE_RESIDENCY | SPARSE_ALIASED
        TEST_CHECK(wrapper.CreateBufferVK(*m_Context.device, bufferDesc, buffer));
        m_Context.buffers.insert(m_Context.buffers.begin(), buffer);
        nri::TextureVKDesc textureDesc = {};
        textureDesc.vkImage = nativeTexture;
        textureDesc.vkFormat = 37;           // VK_FORMAT_R8G8B8A8_UNORM
        textureDesc.vkImageType = 1;         // VK_IMAGE_TYPE_2D
        textureDesc.vkImageUsageFlags = 0x7; // TRANSFER_SRC | TRANSFER_DST | SAMPLED
        textureDesc.width = desc.width;
        textureDesc.height = desc.height;
        textureDesc.depth = textureDesc.mipNum = textureDesc.layerNum = textureDesc.sampleNum = 1;
        textureDesc.vkImageCreateFlags = 0x7; // SPARSE_BINDING | SPARSE_RESIDENCY | SPARSE_ALIASED
        TEST_CHECK(wrapper.CreateTextureVK(*m_Context.device, textureDesc, texture));
        m_Context.textures.insert(m_Context.textures.begin(), texture);
    }
#if (NRIF_PLATFORM == NRIF_WINDOWS)
    else if (m_Context.deviceDesc->graphicsAPI == nri::GraphicsAPI::D3D12) {
        nri::WrapperD3D12Interface wrapper = {};
        TEST_CHECK(nri::nriGetInterface(*m_Context.device, NRI_INTERFACE(nri::WrapperD3D12Interface), &wrapper));
        nri::BufferD3D12Desc bufferDesc = {};
        bufferDesc.d3d12Resource = (ID3D12Resource*)(uintptr_t)nativeBuffer;
        bufferDesc.reserved = true;
        TEST_CHECK(wrapper.CreateBufferD3D12(*m_Context.device, bufferDesc, buffer));
        m_Context.buffers.insert(m_Context.buffers.begin(), buffer);
        nri::TextureD3D12Desc textureDesc = {};
        textureDesc.d3d12Resource = (ID3D12Resource*)(uintptr_t)nativeTexture;
        textureDesc.format = 28; // DXGI_FORMAT_R8G8B8A8_UNORM
        textureDesc.reserved = true;
        TEST_CHECK(wrapper.CreateTextureD3D12(*m_Context.device, textureDesc, texture));
        m_Context.textures.insert(m_Context.textures.begin(), texture);
    } else if (m_Context.deviceDesc->graphicsAPI == nri::GraphicsAPI::D3D11) {
        nri::WrapperD3D11Interface wrapper = {};
        TEST_CHECK(nri::nriGetInterface(*m_Context.device, NRI_INTERFACE(nri::WrapperD3D11Interface), &wrapper));
        nri::BufferD3D11Desc bufferDesc = {};
        bufferDesc.d3d11Resource = (ID3D11Resource*)(uintptr_t)nativeBuffer;
        TEST_CHECK(wrapper.CreateBufferD3D11(*m_Context.device, bufferDesc, buffer));
        m_Context.buffers.insert(m_Context.buffers.begin(), buffer);
        nri::TextureD3D11Desc textureDesc = {};
        textureDesc.d3d11Resource = (ID3D11Resource*)(uintptr_t)nativeTexture;
        textureDesc.format = 28; // DXGI_FORMAT_R8G8B8A8_UNORM
        TEST_CHECK(wrapper.CreateTextureD3D11(*m_Context.device, textureDesc, texture));
        m_Context.textures.insert(m_Context.textures.begin(), texture);
    }
#endif
    else {
        Skip("native sparse wrappers");

        return true;
    }

    TEST_CHECK(m_Context.core.GetBufferDesc(*buffer).usage & nri::BufferUsageBits::SPARSE);
    TEST_CHECK(m_Context.core.GetTextureDesc(*texture).usage & nri::TextureUsageBits::SPARSE);

    nri::TextureSparseDesc wrappedSparse = {};
    m_Sparse.GetTextureSparseDesc(*texture, wrappedSparse);
    TEST_CHECK(memcmp(&wrappedSparse, &sparse, sizeof(sparse)) == 0);

    nri::MemoryDesc memoryDesc = {};
    m_Context.core.GetBufferMemoryDesc(*buffer, nri::MemoryLocation::DEVICE, memoryDesc);
    nri::Memory* memory = nullptr;
    TEST_CHECK(Allocate(memoryDesc, 1, memory));

    nri::BindSparseBufferMemoryDesc binding = {buffer, 0, nri::WHOLE_SIZE, memory, 0, false};
    TEST_CHECK(Bind(&binding, 1));

    std::vector<uint8_t> bytes(size_t(TILE_SIZE), 0x69);
    TEST_CHECK(WriteBuffer(*buffer, 0, bytes));
    TEST_CHECK(ReadBuffer(*buffer, 0, bytes));
    TEST_CHECK(BindTexture(*texture, desc, wrappedSparse));

    nri::TextureRegionDesc region = {};
    region.width = desc.width;
    region.height = desc.height;
    region.depth = 1;
    region.planes = nri::PlaneBits::COLOR;
    TEST_CHECK(RoundTrip(*texture, MakeTextureData(desc.format, region, 0xA3), true));

    return test::Report("wrapped native sparse buffer/texture queries, binding and transfers", true);
}

bool SparseTests::Run() {
    TEST_CHECK(TestMemoryLifecycle());
    TEST_CHECK(TestBuffers());
    TEST_CHECK(TestVma());
    TEST_CHECK(TestMixed());

    nri::TextureDesc desc = {};
    desc.type = nri::TextureType::TEXTURE_2D;
    desc.usage = nri::TextureUsageBits::SHADER_RESOURCE;
    desc.format = nri::Format::RGBA8_UNORM;
    desc.width = 529;
    desc.height = 265;
    desc.depth = desc.layerNum = desc.mipNum = desc.sampleNum = 1;
    TEST_CHECK(TestTexture(desc, "2D standard tiles, edge regions, partial remap and unbind/rebind"));
    desc.width = desc.height = 512;
    desc.mipNum = 10;
    TEST_CHECK(TestTexture(desc, "2D standard and packed mip chain"));
    desc.width = 17;
    desc.height = 9;
    desc.mipNum = 5;
    TEST_CHECK(TestTexture(desc, "small packed mip chain"));
    desc.width = desc.height = 512;
    desc.mipNum = 1;
    desc.layerNum = 2;
    TEST_CHECK(TestTexture(desc, "2D array standard tiles and layer isolation"));

    if (m_Context.deviceDesc->tiers.sparseResources >= 4) {
        desc.mipNum = 10;
        TEST_CHECK(TestTexture(desc, "2D array per-layer packed mip chains"));
    } else
        Skip("2D array packed mip chains require tier 4");

    desc.type = nri::TextureType::TEXTURE_3D;
    desc.width = 65;
    desc.height = 35;
    desc.depth = 19;
    desc.mipNum = 7;
    desc.layerNum = 1;
    TEST_CHECK(TestTexture(desc, "3D standard tiles, edges and packed mip chain"));
    desc.type = nri::TextureType::TEXTURE_2D;
    desc.format = nri::Format::BC1_RGBA_UNORM;
    desc.width = 532;
    desc.height = 268;
    desc.depth = 1;
    desc.mipNum = 1;
    TEST_CHECK(TestTexture(desc, "BC1 sparse block-compressed edge regions"));
    TEST_CHECK(TestTileOrder(false));
    TEST_CHECK(TestTileOrder(true));
    TEST_CHECK(TestRepeatedTexture());
    TEST_CHECK(TestAttachment(nri::Format::RGBA8_UNORM));
    TEST_CHECK(TestAttachment(nri::Format::RGBA8_UINT));
    TEST_CHECK(TestQueues());
    TEST_CHECK(TestWrappers());
    printf("SparseResources: all available checks passed (%u optional checks skipped)\n", m_Skipped);

    return true;
}

static inline bool Run(test::Context& context, const test::Settings& settings) {
    uint32_t adapterNum = 0;
    TEST_CHECK(nri::nriEnumerateAdapters(nullptr, adapterNum));

    if (!adapterNum)
        return context.Skip("No adapters found");

    std::vector<nri::AdapterDesc> adapters(adapterNum);
    TEST_CHECK(nri::nriEnumerateAdapters(adapters.data(), adapterNum));

    const nri::AdapterDesc& adapter = adapters[std::min(settings.adapterIndex, adapterNum - 1)];
    std::vector<nri::QueueFamilyDesc> queues;

    for (nri::QueueType type : {nri::QueueType::GRAPHICS, nri::QueueType::COMPUTE, nri::QueueType::COPY}) {
        if (adapter.queueNum[uint32_t(type)]) {
            nri::QueueFamilyDesc family = {};
            family.queueType = type;
            family.queueNum = 1;
            queues.push_back(family);
        }
    }

    TEST_CHECK(context.Initialize(settings, queues.data(), uint32_t(queues.size())));

    if (context.skipped)
        return true;

    SparseTests tests(context);
    TEST_CHECK(tests.Initialize());

    if (context.skipped)
        return true;

    return tests.Run();
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);

    return test::RunSample(argc, argv, Run);
}
