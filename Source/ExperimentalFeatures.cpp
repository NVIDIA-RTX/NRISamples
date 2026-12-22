// © 2026 NVIDIA Corporation

// Create a device with experimental features and wrap its native D3D12 device

#include "NRIFramework.h"

#if (NRIF_PLATFORM == NRIF_WINDOWS)
#    undef APIENTRY // defined in GLFW
#    include <d3d12.h>
#    include "Extensions/NRIWrapperD3D12.h"

#    if NRI_ENABLE_AGILITY_SDK_SUPPORT
#        include "NRIAgilitySDK.h"
#    endif

static inline nri::Result CreateAndDestroy(const nri::DeviceCreationDesc& desc) {
    nri::Device* device = nullptr;
    nri::Result result = nri::nriCreateDevice(desc, device);
    nri::nriDestroyDevice(device);

    return result;
}
#endif

int main(int argc, char** argv) {
#if (NRIF_PLATFORM == NRIF_WINDOWS)
    nri::DeviceCreationDesc desc = {};
    desc.graphicsAPI = nri::GraphicsAPI::D3D12;

    for (int i = 1; i < argc; i++) {
        if (!strncmp(argv[i], "--api=", 6) && strcmp(argv[i], "--api=D3D12"))
            return NRIF_SKIP;
        else if (!strcmp(argv[i], "--debugAPI"))
            desc.enableGraphicsAPIValidation = true;
        else if (!strcmp(argv[i], "--debugNRI"))
            desc.enableNRIValidation = true;
    }

    // Select a D3D12 adapter
    nri::AdapterDesc adapter = {};
    uint32_t adapterNum = 1;
    nri::Result result = nri::nriEnumerateAdapters(&adapter, adapterNum, desc.graphicsAPI);
    if (result != nri::Result::SUCCESS || !(adapter.supportedGraphicsAPIs & desc.graphicsAPI))
        return NRIF_SKIP;

    desc.adapterDesc = &adapter;
    NRI_ABORT_ON_FAILURE(CreateAndDestroy(desc));

    // Empty requests ignore their configuration pointers
    nri::D3D12ExperimentalFeaturesDesc& featureDesc = desc.d3d12ExperimentalFeatures;
    uint32_t configurationSize = 0;
    featureDesc.configurationData = &configurationSize;
    NRI_ABORT_ON_FAILURE(CreateAndDestroy(desc));
    featureDesc.configurationData = nullptr;
    featureDesc.featureNum = 1;

#    if NRI_ENABLE_AGILITY_SDK_SUPPORT
    // Malformed requests are rejected before native creation
    NRI_ABORT_ON_FALSE(CreateAndDestroy(desc) == nri::Result::INVALID_ARGUMENT);

    GUID unknown = {};
    featureDesc.features = &unknown;
    featureDesc.configurationSizes = &configurationSize;
    NRI_ABORT_ON_FALSE(CreateAndDestroy(desc) == nri::Result::INVALID_ARGUMENT);
    featureDesc.configurationSizes = nullptr;
    featureDesc.configurationData = &configurationSize;
    NRI_ABORT_ON_FALSE(CreateAndDestroy(desc) == nri::Result::INVALID_ARGUMENT);
    featureDesc.configurationData = nullptr;
    NRI_ABORT_ON_FALSE(CreateAndDestroy(desc) == nri::Result::UNSUPPORTED);

    GUID batch[] = {D3D12ExperimentalShaderModels, unknown};
    featureDesc.features = batch;
    featureDesc.featureNum = 2;
    NRI_ABORT_ON_FALSE(CreateAndDestroy(desc) == nri::Result::UNSUPPORTED);
#    else
    NRI_ABORT_ON_FAILURE(CreateAndDestroy(desc));
#    endif

    // Other backends ignore D3D12-specific inputs, including malformed ones
    nri::DeviceCreationDesc otherDesc = {};
    otherDesc.graphicsAPI = nri::GraphicsAPI::NONE;

    nri::Result baseline = CreateAndDestroy(otherDesc);
    otherDesc.d3d12ExperimentalFeatures.featureNum = 1;
    NRI_ABORT_ON_FALSE(CreateAndDestroy(otherDesc) == baseline);

#    if NRI_ENABLE_AGILITY_SDK_SUPPORT
    // Explicit feature requests
    nri::Device* device = nullptr;
    featureDesc.features = &D3D12ExperimentalShaderModels;
    featureDesc.featureNum = 1;
    result = nri::nriCreateDevice(desc, device);

    if (result == nri::Result::UNSUPPORTED) {
        printf("Experimental shader models are unavailable in the selected runtime\n");

        return NRIF_SKIP;
    }

    NRI_ABORT_ON_FAILURE(result);

    nri::CoreInterface NRI = {};
    NRI_ABORT_ON_FAILURE(nri::nriGetInterface(*device, NRI_INTERFACE(nri::CoreInterface), &NRI));

    ID3D12Device* native = (ID3D12Device*)NRI.GetDeviceNativeObject(device);

    // Wrap the configured native device while its NRI owner remains alive
    nri::Device* wrapped = nullptr;
    nri::DeviceCreationD3D12Desc wrappedDesc = {};
    wrappedDesc.d3d12Device = native;
    wrappedDesc.enableNRIValidation = desc.enableNRIValidation;
    NRI_ABORT_ON_FAILURE(nri::nriCreateDeviceFromD3D12Device(wrappedDesc, wrapped));

    nri::CoreInterface wrappedNRI = {};
    NRI_ABORT_ON_FAILURE(nri::nriGetInterface(*wrapped, NRI_INTERFACE(nri::CoreInterface), &wrappedNRI));

    IUnknown* identity = nullptr;
    IUnknown* wrappedIdentity = nullptr;
    NRI_ABORT_ON_FALSE(SUCCEEDED(native->QueryInterface(IID_PPV_ARGS(&identity))));
    NRI_ABORT_ON_FALSE(SUCCEEDED(((IUnknown*)wrappedNRI.GetDeviceNativeObject(wrapped))->QueryInterface(IID_PPV_ARGS(&wrappedIdentity))));
    NRI_ABORT_ON_FALSE(identity == wrappedIdentity);
    wrappedIdentity->Release();
    identity->Release();
    nri::nriDestroyDevice(wrapped);

    // Ordinary devices and validation must not invalidate the experimental device
    nri::DeviceCreationDesc ordinaryDesc = desc;
    ordinaryDesc.d3d12ExperimentalFeatures = {};
    NRI_ABORT_ON_FAILURE(CreateAndDestroy(ordinaryDesc));
    desc.enableGraphicsAPIValidation = true;
    desc.enableD3D12GpuBasedValidation = true;
    desc.deviceLostInfoLevel = nri::DeviceLostInfoLevel::VERBOSE;
    NRI_ABORT_ON_FAILURE(CreateAndDestroy(desc));
    NRI_ABORT_ON_FALSE(native->GetDeviceRemovedReason() == S_OK);
    nri::nriDestroyDevice(device);

    desc.d3d12AgilitySdkPath = "<invalid>/";
    NRI_ABORT_ON_FAILURE(CreateAndDestroy(desc));
    printf("Experimental feature creation and native wrapping passed\n");

    return NRIF_OK;
#    else
    printf("Experimental feature descriptors are ignored without Agility SDK support\n");

    return NRIF_SKIP;
#    endif
#else
    (void)argc;
    (void)argv;
    printf("ExperimentalFeatures requires D3D12\n");

    return NRIF_SKIP;
#endif
}
