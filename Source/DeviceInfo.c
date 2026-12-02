// © 2021 NVIDIA Corporation

// Enumerate adapters and print their capabilities through the C interface.

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if _WIN32
#    include <malloc.h>
#    define alloca _alloca
#else
#    include <alloca.h>
#endif

#include "NRIFramework.h"
#include "NRI.h"

#include "Extensions/NRIDeviceCreation.h"
#include "Extensions/NRIHelper.h"

static const char* vendors[] = {
    "unknown",
    "NVIDIA",
    "AMD",
    "INTEL",
};

static const char* architectures[] = {
    "unknown",
    "SOFTWARE",
    "VIRTUAL",
    "INTEGRATED",
    "DISCRETE",
};

#define NRI_ABORT_ON_FAILURE(result) \
    if (result != NriResult_SUCCESS) \
        exit(NRIF_FAIL);

static inline void IgnoreMessage(NriMessage messageType, const char* file, uint32_t line, const char* message, void* userArg) {
    (void)messageType;
    (void)file;
    (void)line;
    (void)message;
    (void)userArg;
}

static inline void PrintSupportedGraphicsAPIs(NriGraphicsAPI supportedGraphicsAPIs) {
    static const NriGraphicsAPI graphicsAPIs[] = {
        NriGraphicsAPI_NONE,
        NriGraphicsAPI_D3D11,
        NriGraphicsAPI_D3D12,
        NriGraphicsAPI_VK,
        NriGraphicsAPI_METAL,
        NriGraphicsAPI_WGPU,
    };

    uint32_t isFirst = 1;
    for (uint32_t i = 0; i < sizeof(graphicsAPIs) / sizeof(graphicsAPIs[0]); i++) {
        if (supportedGraphicsAPIs & graphicsAPIs[i]) {
            printf("%s%s", isFirst ? "" : ", ", nriGetGraphicsAPIString(graphicsAPIs[i]));
            isFirst = 0;
        }
    }

    if (isFirst)
        printf("none");
}

int main(int argc, char** argv) {
    // Settings
#if (defined(__APPLE__) && NRI_ENABLE_METAL_SHADER_CONVERTER)
    NriGraphicsAPI graphicsAPI = NriGraphicsAPI_METAL;
#else
    NriGraphicsAPI graphicsAPI = NriGraphicsAPI_D3D11;
#endif

    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--api=D3D11"))
            graphicsAPI = NriGraphicsAPI_D3D11;
        else if (!strcmp(argv[i], "--api=D3D12"))
            graphicsAPI = NriGraphicsAPI_D3D12;
        else if (!strcmp(argv[i], "--api=VULKAN"))
            graphicsAPI = NriGraphicsAPI_VK;
        else if (!strcmp(argv[i], "--api=METAL"))
            graphicsAPI = NriGraphicsAPI_METAL;
        else if (!strcmp(argv[i], "--api=WGPU"))
            graphicsAPI = NriGraphicsAPI_WGPU;
    }

    // Query adapters number
    uint32_t adaptersNum = 0;
    NRI_ABORT_ON_FAILURE(nriEnumerateAdapters(
        NULL, &adaptersNum, NriGraphicsAPI_ALL));

    // Query adapters
    size_t bytes = adaptersNum * sizeof(NriAdapterDesc);
    NriAdapterDesc* adapterDescs = (NriAdapterDesc*)alloca(bytes);
    NRI_ABORT_ON_FAILURE(nriEnumerateAdapters(
        adapterDescs, &adaptersNum, NriGraphicsAPI_ALL));

    // Print adapters info
    printf("nriEnumerateAdapters: %u adapters reported\n", adaptersNum);

    for (uint32_t i = 0; i < adaptersNum; i++) {
        const NriAdapterDesc* adapterDesc = adapterDescs + i;

        printf("\nAdapter #%u\n", i + 1);
        printf("\tName                 : %s\n", adapterDesc->name);
        printf("\tVendor               : %s\n", vendors[adapterDesc->vendor]);
        printf("\tArchitecture         : %s\n", architectures[adapterDesc->architecture]);
        printf("\tVideo memory         : %" PRIu64 " Mb\n", adapterDesc->videoMemorySize >> 20);
        printf("\tShared system memory : %" PRIu64 " Mb\n", adapterDesc->sharedSystemMemorySize >> 20);
        printf("\tQueues               : {%u, %u, %u}\n", adapterDesc->queueNum[0], adapterDesc->queueNum[1], adapterDesc->queueNum[2]);
        printf("\tDeviceId             : 0x%08X\n", adapterDesc->deviceId);
        printf("\tDriverVersion        : 0x%08X\n", adapterDesc->driverVersion);
        printf("\tUID.low              : 0x%016" PRIX64 "\n", adapterDesc->uid.low);
        printf("\tUID.high             : 0x%016" PRIX64 "\n", adapterDesc->uid.high);
        printf("\tSupported GAPIs      : ");
        PrintSupportedGraphicsAPIs(adapterDesc->supportedGraphicsAPIs);
        printf("\n");

        // Print formats info
        if (!(adapterDesc->supportedGraphicsAPIs & graphicsAPI))
            continue;

        NriDevice* device = NULL;
        NriResult result = nriCreateDevice(
            &(NriDeviceCreationDesc){
                .graphicsAPI = graphicsAPI,
                .adapterDesc = adapterDesc,
                .callbackInterface.MessageCallback = IgnoreMessage,
            },
            &device);
        if (result != NriResult_SUCCESS) {
            printf("\n\t'%s' device creation failed\n", nriGetGraphicsAPIString(graphicsAPI));
            continue;
        }

        NriCoreInterface iCore = {0};
        NRI_ABORT_ON_FAILURE(nriGetInterface(
            device, NRI_INTERFACE(NriCoreInterface), &iCore));

        printf("\n");
        printf("%56.56s\n", "HOST_COPY");
        printf("%56.56s\n", "STORAGE_WRITE_WITHOUT_FORMAT |");
        printf("%56.56s\n", "STORAGE_READ_WITHOUT_FORMAT | |");
        printf("%56.56s\n", "VERTEX_BUFFER | | |");
        printf("%56.56s\n", "STORAGE_BUFFER_ATOMICS | | | |");
        printf("%56.56s\n", "STORAGE_BUFFER | | | | |");
        printf("%56.56s\n", "BUFFER | | | | | |");
        printf("%56.56s\n", "MULTISAMPLE_RESOLVE | | | | | | |");
        printf("%56.56s\n", "MULTISAMPLE_8X | | | | | | | |");
        printf("%56.56s\n", "MULTISAMPLE_4X | | | | | | | | |");
        printf("%56.56s\n", "MULTISAMPLE_2X | | | | | | | | | |");
        printf("%56.56s\n", "BLEND | | | | | | | | | | |");
        printf("%56.56s\n", "DEPTH_STENCIL_ATTACHMENT | | | | | | | | | | | |");
        printf("%56.56s\n", "COLOR_ATTACHMENT | | | | | | | | | | | | |");
        printf("%56.56s\n", "STORAGE_TEXTURE_ATOMICS | | | | | | | | | | | | | |");
        printf("%56.56s\n", "STORAGE_TEXTURE | | | | | | | | | | | | | | |");
        printf("%56.56s\n", "TEXTURE | | | | | | | | | | | | | | | |");
        printf("%56.56s\n", "| | | | | | | | | | | | | | | | |");

        for (uint32_t f = 0; f < NriFormat_MAX_NUM; f++) {
            const NriFormatProps* formatProps = nriGetFormatProps((NriFormat)f);
            NriFormatSupportBits formatSupportBits = iCore.GetFormatSupport(device, (NriFormat)f);

            printf("%20.20s   ", formatProps->name);

            for (uint32_t bit = 0; bit < 17; bit++) {
                if (formatSupportBits & (1u << bit))
                    printf("+ ");
                else
                    printf(". ");
            }

            printf("\n");
        }

        nriDestroyDevice(device);
    }

    return NRIF_OK;
}
