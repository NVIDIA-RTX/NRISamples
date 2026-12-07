// © 2026 NVIDIA Corporation

// Native Metal version of "RayTracingPipelineStages.rgen.hlsl" (see "NRI.metal")

#include "NRI.metal"

using namespace metal;

constant float3 SPHERE_CENTER = float3(0.6, 0.0, 0.0);
constant float SPHERE_RADIUS = 0.3;
constant float3 MISS_COLOR = float3(0.4, 0.3, 0.35);

// One descriptor set, ranges in declaration order
struct DescriptorSet0 {
    struct {
        ulong bufferAddress;
        texture2d<float, access::write> texture; // "u0", STORAGE_TEXTURE
        ulong metadata;
    } outputImage;

    struct {
        constant NriAccelerationStructureHeader* header; // "t1", ACCELERATION_STRUCTURE
        ulong resourceId;
        ulong metadata;
    } topLevelAS;
};

// No root constants or root descriptors: a pointer to the resource table of set 0, padded to 16 bytes
struct RootData {
    constant DescriptorSet0* set0;
    ulong padding;
};

struct Payload {
    float3 color;
};

struct ShadowPayload {
    uint isVisible;
};

// The same size as triangle barycentrics: "rayHitAttributeMaxSize" is 8 for both hit group types. Normal Z is negative (front faces)
struct SphereAttributes {
    float2 normalXY;
};

struct CallableData {
    float3 value;
};

static constant DescriptorSet0& GetSet0(thread NriRayContext& context) {
    return *((constant RootData*)context.rootData)->set0;
}

[[visible]] void raygen(thread NriRayContext& context, thread uchar*) {
    const uint2 index = context.dispatchIndex.xy;
    const uint2 dimensions = context.dispatchDimensions.xy;

    const float2 d = (float2(index) + 0.5) / float2(dimensions) * 2.0 - 1.0;
    const float aspectRatio = float(dimensions.x) / float(dimensions.y);

    raytracing::ray ray;
    ray.origin = float3(0.0, 0.0, -2.0);
    ray.direction = normalize(float3(d.x * aspectRatio, -d.y, 1.0));
    ray.min_distance = 0.001;
    ray.max_distance = 100.0;

    Payload payload = {};
    NriTraceRay(context, *GetSet0(context).topLevelAS.header, NRI_RAY_FLAG_NONE, 0xFF, 0, 1, 0, ray, (thread uchar*)&payload);

    GetSet0(context).outputImage.texture.write(float4(payload.color, 1.0), index);
}

[[visible]] void miss(thread NriRayContext&, thread uchar* payloadBytes) {
    ((thread Payload*)payloadBytes)->color = MISS_COLOR;
}

[[visible]] void shadow_miss(thread NriRayContext&, thread uchar* payloadBytes) {
    ((thread ShadowPayload*)payloadBytes)->isVisible = 1;
}

static void CutStripes(thread NriRayContext& context) {
    const float2 b = NriGetHitAttributes<float2>(context);
    if (fract((b.x + b.y) * 8.0) < 0.5)
        NriIgnoreHit(context);
}

[[visible]] void triangle_any_hit(thread NriRayContext& context, thread uchar*) {
    CutStripes(context);
}

[[visible]] void triangle_shadow_any_hit(thread NriRayContext& context, thread uchar*) {
    CutStripes(context);
}

[[visible]] void triangle_closest_hit(thread NriRayContext& context, thread uchar* payloadBytes) {
    const float2 b = NriGetHitAttributes<float2>(context);
    const float3 color = float3(1.0 - b.x - b.y, b.x, b.y);

    // Shadow ray towards the sphere: the hit groups after the primary ones, the second miss shader
    raytracing::ray ray;
    ray.origin = context.currentRay.origin + context.currentRay.direction * context.hit.distance;
    ray.direction = float3(1.0, 0.0, 0.0);
    ray.min_distance = 0.001;
    ray.max_distance = 100.0;

    ShadowPayload shadow = {};
    NriTraceRay(context, *GetSet0(context).topLevelAS.header, NRI_RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | NRI_RAY_FLAG_SKIP_CLOSEST_HIT_SHADER,
        0xFF, 2, 1, 1, ray, (thread uchar*)&shadow);

    ((thread Payload*)payloadBytes)->color = shadow.isVisible ? color : color * 0.25;
}

[[visible]] void sphere_intersection(thread NriRayContext& context, thread uchar*) {
    const float3 o = context.currentRay.origin - SPHERE_CENTER;
    const float3 d = context.currentRay.direction;

    const float b = dot(o, d);
    const float c = dot(o, o) - SPHERE_RADIUS * SPHERE_RADIUS;
    const float h = b * b - c;
    if (h < 0.0)
        return;

    const float t = -b - sqrt(h);

    SphereAttributes attributes;
    attributes.normalXY = normalize(o + t * d).xy;
    NriReportHit(context, t, 1, attributes);
}

[[visible]] void sphere_closest_hit(thread NriRayContext& context, thread uchar* payloadBytes) {
    CallableData data;
    const float2 normalXY = NriGetHitAttributes<SphereAttributes>(context).normalXY;
    data.value = float3(normalXY, -sqrt(saturate(1.0 - dot(normalXY, normalXY))));
    NriCallShader(context, 0, (thread uchar*)&data);

    ((thread Payload*)payloadBytes)->color = context.hit.hitKind == 1 ? data.value : float3(1.0, 0.0, 1.0);
}

[[visible]] void colorize(thread NriRayContext&, thread uchar* dataBytes) {
    thread CallableData& data = *(thread CallableData*)dataBytes;
    data.value = data.value * 0.5 + 0.5;
}
