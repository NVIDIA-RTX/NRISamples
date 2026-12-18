// © 2026 NVIDIA Corporation

// Bind two buffers to the same memory and verify each buffer after writing through it

#include "TestShared.h"

#include <array>

namespace {

static inline bool CopyAndReadback(test::Context& context, nri::Queue& queue, nri::CommandAllocator& commandAllocator, nri::CommandBuffer& commandBuffer, nri::Buffer& uploadBuffer, nri::Buffer& aliasedBuffer, nri::Buffer& readbackBuffer) {
    context.core.ResetCommandAllocator(commandAllocator);
    TEST_CHECK(context.core.BeginCommandBuffer(commandBuffer, nullptr));
    context.core.CmdCopyBuffer(commandBuffer, aliasedBuffer, 0, uploadBuffer, 0, nri::WHOLE_SIZE);

    nri::GlobalBarrierDesc aliasingBarrier = {};
    aliasingBarrier.before = {nri::AccessBits::COPY_DESTINATION, nri::StageBits::COPY};
    aliasingBarrier.after = {nri::AccessBits::COPY_SOURCE, nri::StageBits::COPY};

    nri::BarrierDesc barrierDesc = {};
    barrierDesc.globals = &aliasingBarrier;
    barrierDesc.globalNum = 1;
    context.core.CmdBarrier(commandBuffer, barrierDesc);

    context.core.CmdCopyBuffer(commandBuffer, readbackBuffer, 0, aliasedBuffer, 0, nri::WHOLE_SIZE);
    TEST_CHECK(context.SubmitAndWait(queue, commandBuffer));

    return true;
}

static inline bool Run(test::Context& context, const test::Settings& settings) {
    if (!context.Initialize(settings) || context.skipped)
        return context.skipped;

    if (!context.deviceDesc->features.resourceAliasing) {
        return context.Skip("Resource aliasing is unsupported");
    }

    constexpr uint32_t dataSize = 4096;
    std::array<uint8_t, dataSize> dataA = {};
    std::array<uint8_t, dataSize> dataB = {};
    for (uint32_t i = 0; i < dataSize; i++) {
        dataA[i] = uint8_t(i * 7 + 3);
        dataB[i] = uint8_t(i * 23 + 17);
    }

    TEST_CHECK(nri::nriGetInterface(*context.device, NRI_INTERFACE(nri::LegacyInterface), &context.legacy));

    nri::Buffer* aliasedA = nullptr;
    nri::Buffer* aliasedB = nullptr;

    nri::BufferDesc bufferDesc = {};
    bufferDesc.size = dataSize;
    TEST_CHECK(context.legacy.CreateBuffer(*context.device, bufferDesc, aliasedA));
    TEST_CHECK(context.legacy.CreateBuffer(*context.device, bufferDesc, aliasedB));
    context.Track(aliasedA);
    context.Track(aliasedB);

    nri::MemoryDesc memoryDescA = {};
    nri::MemoryDesc memoryDescB = {};
    context.legacy.GetBufferMemoryDesc(*aliasedA, nri::MemoryLocation::DEVICE, memoryDescA);
    context.legacy.GetBufferMemoryDesc(*aliasedB, nri::MemoryLocation::DEVICE, memoryDescB);

    if (memoryDescA.type != memoryDescB.type) {
        printf("FAIL  Identical buffers returned incompatible memory types\n");

        return false;
    }

    nri::Memory* memory = nullptr;

    nri::AllocateMemoryDesc allocateMemoryDesc = {};
    allocateMemoryDesc.size = std::max(memoryDescA.size, memoryDescB.size);
    allocateMemoryDesc.type = memoryDescA.type;
    allocateMemoryDesc.priority = 0.5f;
    TEST_CHECK(context.core.AllocateMemory(*context.device, allocateMemoryDesc, memory));
    context.Track(memory);

    const nri::BindBufferMemoryDesc bindings[] = {
        {aliasedA, memory, 0},
        {aliasedB, memory, 0},
    };
    TEST_CHECK(context.legacy.BindBufferMemory(bindings, 2));

    nri::Buffer* uploadA = nullptr;
    nri::Buffer* uploadB = nullptr;
    nri::Buffer* readbackA = nullptr;
    nri::Buffer* readbackB = nullptr;
    TEST_CHECK(context.CreateBuffer(bufferDesc, nri::MemoryLocation::HOST_UPLOAD, uploadA));
    TEST_CHECK(context.CreateBuffer(bufferDesc, nri::MemoryLocation::HOST_UPLOAD, uploadB));
    TEST_CHECK(context.CreateBuffer(bufferDesc, nri::MemoryLocation::HOST_READBACK, readbackA));
    TEST_CHECK(context.CreateBuffer(bufferDesc, nri::MemoryLocation::HOST_READBACK, readbackB));

    void* mapped = context.core.MapBuffer(*uploadA, 0, dataSize);
    memcpy(mapped, dataA.data(), dataSize);
    context.core.UnmapBuffer(*uploadA);
    mapped = context.core.MapBuffer(*uploadB, 0, dataSize);
    memcpy(mapped, dataB.data(), dataSize);
    context.core.UnmapBuffer(*uploadB);

    nri::Queue* queue = nullptr;
    TEST_CHECK(context.core.GetQueue(*context.device, nri::QueueType::GRAPHICS, 0, queue));

    nri::CommandAllocator* commandAllocator = nullptr;
    nri::CommandBuffer* commandBuffer = nullptr;
    TEST_CHECK(context.CreateCommandObjects(*queue, commandAllocator, commandBuffer));

    TEST_CHECK(CopyAndReadback(context, *queue, *commandAllocator, *commandBuffer, *uploadA, *aliasedA, *readbackA));

    bool passed = test::VerifyBytes(context.core, *readbackA, dataA.data(), dataSize);

    TEST_CHECK(CopyAndReadback(context, *queue, *commandAllocator, *commandBuffer, *uploadB, *aliasedB, *readbackB));

    passed &= test::VerifyBytes(context.core, *readbackB, dataB.data(), dataSize);

    return test::Report("overlapping placed resources", passed);
}

} // namespace

int main(int argc, char** argv) {
    return test::RunSample(argc, argv, Run);
}
