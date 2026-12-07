// © 2026 NVIDIA Corporation

// Ray tracing pipelines with all shader stages (ray generation, miss, closest-hit, any-hit, intersection, callable), recursion (a shadow ray
// from a closest-hit shader) and "CmdDispatchRaysIndirect". Checks that direct and indirect dispatches produce the same image and, on Metal,
// that native MSL shaders ("RayTracingPipelineStages.rgen.metal") match the HLSL shaders converted by Metal Shader Converter

#include "TestShared.h"

#include "Extensions/NRIRayTracing.h"

#include <vector>

namespace {

constexpr uint32_t WIDTH = 128;
constexpr uint32_t HEIGHT = 72;
constexpr uint32_t ROW_PITCH = WIDTH * 4; // a multiple of 256
constexpr uint32_t IMAGE_SIZE = ROW_PITCH * HEIGHT;

// Shader library order, the shader groups below use 1-based indices
const char* g_EntryPoints[] = {
    "raygen",
    "miss",
    "shadow_miss",
    "triangle_closest_hit",
    "triangle_any_hit",
    "triangle_shadow_any_hit",
    "sphere_intersection",
    "sphere_closest_hit",
    "colorize",
};

const nri::StageBits g_Stages[] = {
    nri::StageBits::RAYGEN_SHADER,
    nri::StageBits::MISS_SHADER,
    nri::StageBits::MISS_SHADER,
    nri::StageBits::CLOSEST_HIT_SHADER,
    nri::StageBits::ANY_HIT_SHADER,
    nri::StageBits::ANY_HIT_SHADER,
    nri::StageBits::INTERSECTION_SHADER,
    nri::StageBits::CLOSEST_HIT_SHADER,
    nri::StageBits::CALLABLE_SHADER,
};

// Shader binding table: raygen (1), miss (2), hit (4: primary triangle, primary sphere, shadow triangle, shadow sphere), callable (1)
const nri::ShaderGroupDesc g_ShaderGroups[] = {
    {{1}},
    {{2}},
    {{3}},
    {{4, 5}},
    {{7, 8}},
    {{6}},
    {{7}},
    {{9}},
};

constexpr uint32_t MISS_GROUP = 1;
constexpr uint32_t MISS_NUM = 2;
constexpr uint32_t HIT_GROUP = 3;
constexpr uint32_t HIT_NUM = 4;
constexpr uint32_t CALLABLE_GROUP = 7;

struct RayTracingObjects {
    ~RayTracingObjects() {
        for (nri::AccelerationStructure* accelerationStructure : accelerationStructures)
            rayTracing.DestroyAccelerationStructure(accelerationStructure);
    }

    nri::RayTracingInterface rayTracing = {};
    std::vector<nri::AccelerationStructure*> accelerationStructures;
};

struct Scene {
    nri::Queue* queue = nullptr;
    nri::PipelineLayout* pipelineLayout = nullptr;
    nri::DescriptorSet* descriptorSet = nullptr;
    nri::Texture* output = nullptr;
    nri::Buffer* readback = nullptr;
};

bool LoadNativeShader(test::Context& context, nri::ShaderDesc& shader) {
    const std::string path = utils::GetFullPath("RayTracingPipelineStages.rgen.metallib", utils::DataFolder::SHADERS);

    context.shaderStorage.push_back(std::vector<uint8_t>());
    std::vector<uint8_t>& code = context.shaderStorage.back();
    TEST_CHECK(utils::LoadFile(path, code));

    shader.bytecode = code.data();
    shader.size = code.size();

    return true;
}

bool CreateUploadBuffer(test::Context& context, nri::BufferUsageBits usage, const void* data, uint64_t size, nri::Buffer*& buffer) {
    TEST_CHECK(context.CreateBuffer({size, 0, usage}, nri::MemoryLocation::HOST_UPLOAD, buffer));

    void* mapped = context.core.MapBuffer(*buffer, 0, size);
    TEST_CHECK(mapped != nullptr);
    memcpy(mapped, data, (size_t)size);
    context.core.UnmapBuffer(*buffer);

    return true;
}

bool CreateAccelerationStructure(test::Context& context, RayTracingObjects& objects, const nri::AccelerationStructureDesc& desc, nri::AccelerationStructure*& accelerationStructure, nri::Buffer*& scratch) {
    TEST_CHECK(objects.rayTracing.CreateCommittedAccelerationStructure(*context.device, nri::MemoryLocation::DEVICE, 0.0f, desc, accelerationStructure));
    objects.accelerationStructures.push_back(accelerationStructure);

    const uint64_t scratchSize = objects.rayTracing.GetAccelerationStructureBuildScratchBufferSize(*accelerationStructure);
    TEST_CHECK(context.CreateBuffer({scratchSize, 0, nri::BufferUsageBits::SCRATCH}, nri::MemoryLocation::DEVICE, scratch));

    return true;
}

// A non-opaque triangle (left, any-hit cuts it into stripes) and a non-opaque AABB around a sphere (right, intersection shader)
bool CreateScene(test::Context& context, RayTracingObjects& objects, Scene& scene) {
    const float positions[] = {-0.9f, -0.5f, 0.0f, -0.4f, 0.5f, 0.0f, 0.1f, -0.5f, 0.0f};
    const uint16_t indices[] = {0, 1, 2, 0};
    const nri::BottomLevelAabb aabb = {0.3f, -0.3f, -0.3f, 0.9f, 0.3f, 0.3f};

    nri::Buffer* vertexBuffer = nullptr;
    nri::Buffer* indexBuffer = nullptr;
    nri::Buffer* aabbBuffer = nullptr;
    TEST_CHECK(CreateUploadBuffer(context, nri::BufferUsageBits::ACCELERATION_STRUCTURE_BUILD_INPUT, positions, sizeof(positions), vertexBuffer));
    TEST_CHECK(CreateUploadBuffer(context, nri::BufferUsageBits::ACCELERATION_STRUCTURE_BUILD_INPUT, indices, sizeof(indices), indexBuffer));
    TEST_CHECK(CreateUploadBuffer(context, nri::BufferUsageBits::ACCELERATION_STRUCTURE_BUILD_INPUT, &aabb, sizeof(aabb), aabbBuffer));

    nri::BottomLevelGeometryDesc geometries[2] = {};
    geometries[0].type = nri::BottomLevelGeometryType::TRIANGLES;
    geometries[0].flags = nri::BottomLevelGeometryBits::NO_DUPLICATE_ANY_HIT_INVOCATION;
    geometries[0].triangles.vertexBuffer = vertexBuffer;
    geometries[0].triangles.vertexFormat = nri::Format::RGB32_SFLOAT;
    geometries[0].triangles.vertexNum = 3;
    geometries[0].triangles.vertexStride = 3 * sizeof(float);
    geometries[0].triangles.indexBuffer = indexBuffer;
    geometries[0].triangles.indexNum = 3;
    geometries[0].triangles.indexType = nri::IndexType::UINT16;

    geometries[1].type = nri::BottomLevelGeometryType::AABBS;
    geometries[1].flags = nri::BottomLevelGeometryBits::NO_DUPLICATE_ANY_HIT_INVOCATION;
    geometries[1].aabbs.buffer = aabbBuffer;
    geometries[1].aabbs.num = 1;
    geometries[1].aabbs.stride = sizeof(aabb);

    nri::AccelerationStructure* blas[2] = {};
    nri::Buffer* blasScratch[2] = {};

    for (uint32_t i = 0; i < 2; i++) {
        nri::AccelerationStructureDesc desc = {};
        desc.type = nri::AccelerationStructureType::BOTTOM_LEVEL;
        desc.flags = nri::AccelerationStructureBits::PREFER_FAST_TRACE;
        desc.geometryOrInstanceNum = 1;
        desc.geometries = &geometries[i];
        TEST_CHECK(CreateAccelerationStructure(context, objects, desc, blas[i], blasScratch[i]));
    }

    // Instance "i" uses hit group "i" for primary rays and "2 + i" for shadow rays ("rayContributionToHitGroupIndex = 2")
    nri::TopLevelInstance instances[2] = {};
    for (uint32_t i = 0; i < 2; i++) {
        instances[i].transform[0][0] = 1.0f;
        instances[i].transform[1][1] = 1.0f;
        instances[i].transform[2][2] = 1.0f;
        instances[i].instanceId = 10 + i;
        instances[i].mask = 0xFF;
        instances[i].shaderBindingTableRecordOffset = i;
        instances[i].accelerationStructureHandle = objects.rayTracing.GetAccelerationStructureHandle(*blas[i]);
    }

    nri::Buffer* instanceBuffer = nullptr;
    TEST_CHECK(CreateUploadBuffer(context, nri::BufferUsageBits::ACCELERATION_STRUCTURE_BUILD_INPUT, instances, sizeof(instances), instanceBuffer));

    nri::AccelerationStructureDesc tlasDesc = {};
    tlasDesc.type = nri::AccelerationStructureType::TOP_LEVEL;
    tlasDesc.flags = nri::AccelerationStructureBits::PREFER_FAST_TRACE;
    tlasDesc.geometryOrInstanceNum = 2;

    nri::AccelerationStructure* tlas = nullptr;
    nri::Buffer* tlasScratch = nullptr;
    TEST_CHECK(CreateAccelerationStructure(context, objects, tlasDesc, tlas, tlasScratch));

    nri::CommandAllocator* commandAllocator = nullptr;
    nri::CommandBuffer* commandBuffer = nullptr;
    TEST_CHECK(context.CreateCommandObjects(*scene.queue, commandAllocator, commandBuffer));
    TEST_CHECK(context.core.BeginCommandBuffer(*commandBuffer, nullptr));
    {
        nri::BuildBottomLevelAccelerationStructureDesc blasBuilds[2] = {};
        for (uint32_t i = 0; i < 2; i++) {
            blasBuilds[i].dst = blas[i];
            blasBuilds[i].geometries = &geometries[i];
            blasBuilds[i].geometryNum = 1;
            blasBuilds[i].scratchBuffer = blasScratch[i];
        }
        objects.rayTracing.CmdBuildBottomLevelAccelerationStructures(*commandBuffer, blasBuilds, 2);

        nri::GlobalBarrierDesc globalBarrier = {};
        globalBarrier.before = {nri::AccessBits::ACCELERATION_STRUCTURE_WRITE, nri::StageBits::ACCELERATION_STRUCTURE};
        globalBarrier.after = {nri::AccessBits::ACCELERATION_STRUCTURE_READ, nri::StageBits::ACCELERATION_STRUCTURE};

        nri::BarrierDesc barrierDesc = {};
        barrierDesc.globals = &globalBarrier;
        barrierDesc.globalNum = 1;
        context.core.CmdBarrier(*commandBuffer, barrierDesc);

        nri::BuildTopLevelAccelerationStructureDesc tlasBuild = {};
        tlasBuild.dst = tlas;
        tlasBuild.instanceNum = 2;
        tlasBuild.instanceBuffer = instanceBuffer;
        tlasBuild.scratchBuffer = tlasScratch;
        objects.rayTracing.CmdBuildTopLevelAccelerationStructures(*commandBuffer, &tlasBuild, 1);
    }
    TEST_CHECK(context.SubmitAndWait(*scene.queue, *commandBuffer));

    // Pipeline layout and descriptors: "u0" output, "t1" TLAS
    nri::DescriptorRangeDesc ranges[2] = {};
    ranges[0] = {0, 1, nri::DescriptorType::STORAGE_TEXTURE, nri::StageBits::RAY_TRACING_SHADERS};
    ranges[1] = {1, 1, nri::DescriptorType::ACCELERATION_STRUCTURE, nri::StageBits::RAY_TRACING_SHADERS};

    const nri::DescriptorSetDesc descriptorSetDesc = {0, ranges, 2};

    nri::PipelineLayoutDesc pipelineLayoutDesc = {};
    pipelineLayoutDesc.descriptorSets = &descriptorSetDesc;
    pipelineLayoutDesc.descriptorSetNum = 1;
    pipelineLayoutDesc.shaderStages = nri::StageBits::RAY_TRACING_SHADERS;
    TEST_CHECK(context.core.CreatePipelineLayout(*context.device, pipelineLayoutDesc, scene.pipelineLayout));
    context.Track(scene.pipelineLayout);

    nri::DescriptorPoolDesc descriptorPoolDesc = {};
    descriptorPoolDesc.storageTextureMaxNum = 1;
    descriptorPoolDesc.accelerationStructureMaxNum = 1;
    descriptorPoolDesc.descriptorSetMaxNum = 1;

    nri::DescriptorPool* descriptorPool = nullptr;
    TEST_CHECK(context.core.CreateDescriptorPool(*context.device, descriptorPoolDesc, descriptorPool));
    context.Track(descriptorPool);
    TEST_CHECK(context.core.AllocateDescriptorSets(*descriptorPool, *scene.pipelineLayout, 0, &scene.descriptorSet, 1, 0));

    nri::TextureDesc textureDesc = {};
    textureDesc.type = nri::TextureType::TEXTURE_2D;
    textureDesc.format = nri::Format::RGBA8_UNORM;
    textureDesc.width = WIDTH;
    textureDesc.height = HEIGHT;
    textureDesc.usage = nri::TextureUsageBits::SHADER_RESOURCE_STORAGE;
    TEST_CHECK(context.CreateTexture(textureDesc, nri::MemoryLocation::DEVICE, scene.output));

    nri::Descriptor* outputView = nullptr;
    TEST_CHECK(context.core.CreateTextureView({scene.output, nri::TextureView::STORAGE_TEXTURE, nri::Format::RGBA8_UNORM}, outputView));
    context.Track(outputView);

    nri::Descriptor* tlasView = nullptr;
    TEST_CHECK(objects.rayTracing.CreateAccelerationStructureDescriptor(*tlas, tlasView));
    context.Track(tlasView);

    const nri::UpdateDescriptorRangeDesc updates[] = {
        {scene.descriptorSet, 0, 0, &outputView, 1},
        {scene.descriptorSet, 1, 0, &tlasView, 1},
    };
    context.core.UpdateDescriptorRanges(updates, 2);

    TEST_CHECK(context.CreateBuffer({IMAGE_SIZE, 0, nri::BufferUsageBits::NONE}, nri::MemoryLocation::HOST_READBACK, scene.readback));

    return true;
}

// Renders the scene with a direct and an indirect dispatch, returns both images
bool Render(test::Context& context, RayTracingObjects& objects, const Scene& scene, bool isNative, std::vector<uint8_t> (&images)[2]) {
    nri::ShaderDesc shaders[helper::GetCountOf(g_EntryPoints)] = {};
    nri::ShaderDesc code = {};

    if (isNative)
        TEST_CHECK(LoadNativeShader(context, code));
    else
        code = utils::LoadShader(context.deviceDesc->graphicsAPI, "RayTracingPipelineStages.rgen", context.shaderStorage);

    for (uint32_t i = 0; i < helper::GetCountOf(shaders); i++) {
        shaders[i] = code;
        shaders[i].stage = g_Stages[i];
        shaders[i].entryPointName = g_EntryPoints[i];
    }

    nri::ShaderLibraryDesc shaderLibrary = {};
    shaderLibrary.shaders = shaders;
    shaderLibrary.shaderNum = helper::GetCountOf(shaders);

    nri::RayTracingPipelineDesc pipelineDesc = {};
    pipelineDesc.pipelineLayout = scene.pipelineLayout;
    pipelineDesc.shaderLibrary = &shaderLibrary;
    pipelineDesc.shaderGroups = g_ShaderGroups;
    pipelineDesc.shaderGroupNum = helper::GetCountOf(g_ShaderGroups);
    pipelineDesc.recursionMaxDepth = 2;
    pipelineDesc.rayPayloadMaxSize = 3 * sizeof(float);
    pipelineDesc.rayHitAttributeMaxSize = 2 * sizeof(float);

    nri::Pipeline* pipeline = nullptr;
    TEST_CHECK(objects.rayTracing.CreateRayTracingPipeline(*context.device, pipelineDesc, pipeline));
    context.Track(pipeline);

    // Shader binding table: every record is aligned to "shaderBindingTable", so every table starts at an aligned offset
    const nri::DeviceDesc& deviceDesc = *context.deviceDesc;
    const uint32_t identifierSize = deviceDesc.shaderStage.rayTracing.shaderGroupIdentifierSize;
    const uint32_t stride = helper::Align(identifierSize, deviceDesc.memoryAlignment.shaderBindingTable);
    const uint32_t groupNum = helper::GetCountOf(g_ShaderGroups);

    std::vector<uint8_t> records(stride * groupNum);
    TEST_CHECK(objects.rayTracing.WriteShaderGroupIdentifiers(*pipeline, 0, groupNum, stride, records.data()));

    nri::Buffer* shaderBindingTable = nullptr;
    TEST_CHECK(CreateUploadBuffer(context, nri::BufferUsageBits::SHADER_BINDING_TABLE, records.data(), records.size(), shaderBindingTable));

    nri::DispatchRaysDesc dispatchRaysDesc = {};
    dispatchRaysDesc.raygenShaderRecord = {shaderBindingTable, 0, stride, stride};
    dispatchRaysDesc.missShaderBindingTable = {shaderBindingTable, uint64_t(MISS_GROUP) * stride, uint64_t(MISS_NUM) * stride, stride};
    dispatchRaysDesc.hitShaderBindingTable = {shaderBindingTable, uint64_t(HIT_GROUP) * stride, uint64_t(HIT_NUM) * stride, stride};
    dispatchRaysDesc.callableShaderBindingTable = {shaderBindingTable, uint64_t(CALLABLE_GROUP) * stride, stride, stride};
    dispatchRaysDesc.width = WIDTH;
    dispatchRaysDesc.height = HEIGHT;
    dispatchRaysDesc.depth = 1;

    const uint64_t sbtAddress = context.core.GetBufferDeviceAddress(*shaderBindingTable);

    nri::DispatchRaysIndirectDesc indirectDesc = {};
    indirectDesc.raygenShaderRecordAddress = sbtAddress;
    indirectDesc.raygenShaderRecordSize = stride;
    indirectDesc.missShaderBindingTableAddress = sbtAddress + dispatchRaysDesc.missShaderBindingTable.offset;
    indirectDesc.missShaderBindingTableSize = dispatchRaysDesc.missShaderBindingTable.size;
    indirectDesc.missShaderBindingTableStride = stride;
    indirectDesc.hitShaderBindingTableAddress = sbtAddress + dispatchRaysDesc.hitShaderBindingTable.offset;
    indirectDesc.hitShaderBindingTableSize = dispatchRaysDesc.hitShaderBindingTable.size;
    indirectDesc.hitShaderBindingTableStride = stride;
    indirectDesc.callableShaderBindingTableAddress = sbtAddress + dispatchRaysDesc.callableShaderBindingTable.offset;
    indirectDesc.callableShaderBindingTableSize = stride;
    indirectDesc.callableShaderBindingTableStride = stride;
    indirectDesc.width = WIDTH;
    indirectDesc.height = HEIGHT;
    indirectDesc.depth = 1;

    nri::Buffer* argumentBuffer = nullptr;
    TEST_CHECK(CreateUploadBuffer(context, nri::BufferUsageBits::ARGUMENT, &indirectDesc, sizeof(indirectDesc), argumentBuffer));

    const bool hasIndirect = deviceDesc.tiers.rayTracing >= 2;

    for (uint32_t i = 0; i < (hasIndirect ? 2u : 1u); i++) {
        nri::CommandAllocator* commandAllocator = nullptr;
        nri::CommandBuffer* commandBuffer = nullptr;
        TEST_CHECK(context.CreateCommandObjects(*scene.queue, commandAllocator, commandBuffer));
        TEST_CHECK(context.core.BeginCommandBuffer(*commandBuffer, nullptr));
        {
            nri::TextureBarrierDesc textureBarrier = {};
            textureBarrier.texture = scene.output;
            textureBarrier.after = {nri::AccessBits::SHADER_RESOURCE_STORAGE, nri::Layout::SHADER_RESOURCE_STORAGE, nri::StageBits::RAY_TRACING_SHADERS};

            nri::BarrierDesc barrierDesc = {};
            barrierDesc.textures = &textureBarrier;
            barrierDesc.textureNum = 1;
            context.core.CmdBarrier(*commandBuffer, barrierDesc);

            context.core.CmdSetPipelineLayout(*commandBuffer, nri::BindPoint::RAY_TRACING, *scene.pipelineLayout);
            context.core.CmdSetPipeline(*commandBuffer, *pipeline);
            context.core.CmdSetDescriptorSet(*commandBuffer, {0, scene.descriptorSet});

            if (i == 0)
                objects.rayTracing.CmdDispatchRays(*commandBuffer, dispatchRaysDesc);
            else
                objects.rayTracing.CmdDispatchRaysIndirect(*commandBuffer, *argumentBuffer, 0);

            textureBarrier.before = textureBarrier.after;
            textureBarrier.after = {nri::AccessBits::COPY_SOURCE, nri::Layout::COPY_SOURCE, nri::StageBits::COPY};
            context.core.CmdBarrier(*commandBuffer, barrierDesc);

            const nri::TextureRegionDesc region = {0, 0, 0, WIDTH, HEIGHT, 1, 0, 0};
            context.core.CmdReadbackTextureToBuffer(*commandBuffer, *scene.readback, {0, ROW_PITCH, IMAGE_SIZE}, *scene.output, region);
        }
        TEST_CHECK(context.SubmitAndWait(*scene.queue, *commandBuffer));

        const uint8_t* data = (const uint8_t*)context.core.MapBuffer(*scene.readback, 0, IMAGE_SIZE);
        TEST_CHECK(data != nullptr);
        images[i].assign(data, data + IMAGE_SIZE);
        context.core.UnmapBuffer(*scene.readback);
    }

    if (!hasIndirect)
        images[1] = images[0];

    return true;
}

uint32_t GetMaxDifference(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    uint32_t maxDifference = 0;
    for (size_t i = 0; i < a.size(); i++)
        maxDifference = std::max(maxDifference, (uint32_t)std::abs(int32_t(a[i]) - int32_t(b[i])));

    return maxDifference;
}

bool IsNear(const uint8_t* pixel, uint8_t r, uint8_t g, uint8_t b, int32_t tolerance) {
    return std::abs(pixel[0] - r) <= tolerance && std::abs(pixel[1] - g) <= tolerance && std::abs(pixel[2] - b) <= tolerance;
}

// Spot checks: the miss color in a corner, the callable-shaded sphere, at least one shadowed and one lit triangle pixel, and stripes
bool CheckImage(const std::vector<uint8_t>& image) {
    auto pixel = [&](uint32_t x, uint32_t y) {
        return image.data() + y * ROW_PITCH + x * 4;
    };

    // Miss color, and the sphere near its center: "colorize(normal)" with a normal close to "-WorldRayDirection"
    TEST_CHECK(IsNear(pixel(0, 0), 102, 77, 89, 1));
    TEST_CHECK(IsNear(pixel(74, 36), 91, 128, 5, 12));

    uint32_t missNum = 0;
    uint32_t litNum = 0;
    uint32_t shadowedNum = 0;

    // The triangle's row through the shadow ("y = 0"), left of the sphere: gaps between stripes, lit and shadowed pixels
    for (uint32_t x = 30; x < 64; x++) {
        const uint8_t* p = pixel(x, 36);
        const uint32_t sum = p[0] + p[1] + p[2];

        if (IsNear(p, 102, 77, 89, 1))
            missNum++;
        else if (sum > 128)
            litNum++;
        else
            shadowedNum++;
    }

    TEST_CHECK(missNum && shadowedNum);
    TEST_CHECK(litNum || shadowedNum > 4);

    return true;
}

bool Run(test::Context& context, const test::Settings& settings) {
    if (!context.Initialize(settings) || context.skipped)
        return context.skipped;

    if (!context.deviceDesc->tiers.rayTracing)
        return context.Skip("Ray tracing is unsupported");

    RayTracingObjects objects;
    TEST_CHECK(nri::nriGetInterface(*context.device, NRI_INTERFACE(nri::RayTracingInterface), &objects.rayTracing));

    Scene scene;
    TEST_CHECK(context.core.GetQueue(*context.device, nri::QueueType::GRAPHICS, 0, scene.queue));
    TEST_CHECK(CreateScene(context, objects, scene));

    const bool isMetal = context.deviceDesc->graphicsAPI == nri::GraphicsAPI::METAL;
#if NRI_ENABLE_METAL_SHADER_CONVERTER
    const bool hasHLSL = true;
#else
    const bool hasHLSL = !isMetal;
#endif

    bool passed = true;
    std::vector<uint8_t> hlsl[2];
    std::vector<uint8_t> native[2];

    if (hasHLSL) {
        TEST_CHECK(Render(context, objects, scene, false, hlsl));
        passed &= test::Report("HLSL shaders", CheckImage(hlsl[0]));
        passed &= test::Report("HLSL shaders, indirect dispatch matches direct", hlsl[0] == hlsl[1]);
    }

    if (isMetal) {
        TEST_CHECK(Render(context, objects, scene, true, native));
        passed &= test::Report("native Metal shaders", CheckImage(native[0]));
        passed &= test::Report("native Metal shaders, indirect dispatch matches direct", native[0] == native[1]);

        if (hasHLSL) {
            const uint32_t maxDifference = GetMaxDifference(native[0], hlsl[0]);
            printf("      native vs HLSL: max difference %u\n", maxDifference);
            passed &= test::Report("native Metal shaders match HLSL shaders", maxDifference <= 2);
        }
    }

    return passed;
}

} // namespace

int main(int argc, char** argv) {
    return test::RunSample(argc, argv, Run);
}
