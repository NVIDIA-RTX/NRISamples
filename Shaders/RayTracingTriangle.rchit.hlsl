// © 2021 NVIDIA Corporation

#include "NRI.hlsl"

struct ShaderRecord {
    float3 color;
};

NRI_SHADER_RECORD(ShaderRecord, g_Record, 0, 1);

struct Payload {
    float3 hitValue;
};

struct IntersectionAttributes {
    float2 barycentrics;
};

[shader("closesthit")]
void closest_hit(inout Payload payload : SV_RayPayload, in IntersectionAttributes intersectionAttributes : SV_IntersectionAttributes) {
    payload.hitValue = g_Record.color;
}
