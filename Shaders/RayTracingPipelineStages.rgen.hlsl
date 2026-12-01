// © 2026 NVIDIA Corporation

// All ray tracing pipeline stages: a non-opaque triangle cut into stripes by an any-hit shader, a sphere (AABB + intersection shader) shaded
// through a callable shader, and shadow rays traced from the triangle's closest-hit shader (recursion depth 2)

#include "NRI.hlsl"

NRI_FORMAT("rgba8") NRI_RESOURCE(RWTexture2D<float4>, outputImage, u, 0, 0);
NRI_RESOURCE(RaytracingAccelerationStructure, topLevelAS, t, 1, 0);

#define SPHERE_CENTER float3(0.6, 0.0, 0.0)
#define SPHERE_RADIUS 0.3
#define MISS_COLOR float3(0.4, 0.3, 0.35)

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

[shader("raygeneration")]
void raygen() {
    uint2 index = DispatchRaysIndex().xy;
    uint2 dimensions = DispatchRaysDimensions().xy;

    float2 d = (float2(index) + 0.5) / float2(dimensions) * 2.0 - 1.0;
    float aspectRatio = float(dimensions.x) / float(dimensions.y);

    RayDesc ray;
    ray.Origin = float3(0.0, 0.0, -2.0);
    ray.Direction = normalize(float3(d.x * aspectRatio, -d.y, 1.0));
    ray.TMin = 0.001;
    ray.TMax = 100.0;

    Payload payload = (Payload)0;
    TraceRay(topLevelAS, RAY_FLAG_NONE, 0xFF, 0, 1, 0, ray, payload);

    outputImage[index] = float4(payload.color, 1.0);
}

[shader("miss")]
void miss(inout Payload payload) {
    payload.color = MISS_COLOR;
}

[shader("miss")]
void shadow_miss(inout ShadowPayload payload) {
    payload.isVisible = 1;
}

[shader("anyhit")]
void triangle_any_hit(inout Payload payload, in BuiltInTriangleIntersectionAttributes attributes) {
    float2 b = attributes.barycentrics;
    if (frac((b.x + b.y) * 8.0) < 0.5)
        IgnoreHit();
}

[shader("anyhit")]
void triangle_shadow_any_hit(inout ShadowPayload payload, in BuiltInTriangleIntersectionAttributes attributes) {
    float2 b = attributes.barycentrics;
    if (frac((b.x + b.y) * 8.0) < 0.5)
        IgnoreHit();
}

[shader("closesthit")]
void triangle_closest_hit(inout Payload payload, in BuiltInTriangleIntersectionAttributes attributes) {
    float2 b = attributes.barycentrics;
    float3 color = float3(1.0 - b.x - b.y, b.x, b.y);

    // Shadow ray towards the sphere: the hit groups after the primary ones, the second miss shader
    RayDesc ray;
    ray.Origin = WorldRayOrigin() + WorldRayDirection() * RayTCurrent();
    ray.Direction = float3(1.0, 0.0, 0.0);
    ray.TMin = 0.001;
    ray.TMax = 100.0;

    ShadowPayload shadow = (ShadowPayload)0;
    TraceRay(topLevelAS, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER, 0xFF, 2, 1, 1, ray, shadow);

    payload.color = shadow.isVisible ? color : color * 0.25;
}

[shader("intersection")]
void sphere_intersection() {
    float3 o = WorldRayOrigin() - SPHERE_CENTER;
    float3 d = WorldRayDirection();

    float b = dot(o, d);
    float c = dot(o, o) - SPHERE_RADIUS * SPHERE_RADIUS;
    float h = b * b - c;
    if (h < 0.0)
        return;

    float t = -b - sqrt(h);

    SphereAttributes attributes;
    attributes.normalXY = normalize(o + t * d).xy;
    ReportHit(t, 1, attributes);
}

[shader("closesthit")]
void sphere_closest_hit(inout Payload payload, in SphereAttributes attributes) {
    CallableData data;
    data.value = float3(attributes.normalXY, -sqrt(saturate(1.0 - dot(attributes.normalXY, attributes.normalXY))));
    CallShader(0, data);

    payload.color = HitKind() == 1 ? data.value : float3(1.0, 0.0, 1.0);
}

[shader("callable")]
void colorize(inout CallableData data) {
    data.value = data.value * 0.5 + 0.5;
}
