// © 2021 NVIDIA Corporation

// Standalone C example: copy, zero and read back buffers, including overlapping self-copies.

#include <inttypes.h>
#include <memory.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "NRIFramework.h"
#include "NRI.h"

#include "Extensions/NRIDeviceCreation.h"
#include "Extensions/NRIHelper.h"

#if NRI_ENABLE_AGILITY_SDK_SUPPORT
#    include "NRIAgilitySDK.h"
#endif

#define NRI_ABORT_ON_FAILURE(result) \
    if (result != NriResult_SUCCESS) \
        exit(NRIF_FAIL);

int main(int argc, char** argv) {
    // Settings
    bool useSelfCopies = true; // works only with barriers in-between
    const bool useBarriersBetweenSelfCopies = true;
    const uint32_t bufferZeroSize = 1024;
    const uint32_t bufferOneSize = 64 * 1024;
#if (defined(__APPLE__) && NRI_ENABLE_METAL_SHADER_CONVERTER)
    NriGraphicsAPI graphicsAPI = NriGraphicsAPI_METAL;
#else
    NriGraphicsAPI graphicsAPI = NriGraphicsAPI_VK;
#endif

    bool debugAPI = false;
    bool debugNRI = false;
    uint32_t adapterIndex = 0;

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
        else if (!strcmp(argv[i], "--debugAPI"))
            debugAPI = true;
        else if (!strcmp(argv[i], "--debugNRI"))
            debugNRI = true;
        else if (!strcmp(argv[i], "--adapter=1"))
            adapterIndex = 1;
    }

    // Create device
    NriDevice* device = NULL;
    {
        NriAdapterDesc adapterDescs[2] = {0};
        uint32_t adapterDescsNum = 2;
        NRI_ABORT_ON_FAILURE(nriEnumerateAdapters(adapterDescs, &adapterDescsNum, NriGraphicsAPI_ALL));

        const NriDeviceCreationDesc deviceCreationDesc = {
            .graphicsAPI = graphicsAPI,
            .enableGraphicsAPIValidation = debugAPI,
            .enableVKSynchronizationValidation = true,
            .enableNRIValidation = debugNRI,
            .adapterDesc = &adapterDescs[(adapterIndex < adapterDescsNum) ? adapterIndex : adapterDescsNum - 1],
        };

        if (!(deviceCreationDesc.adapterDesc->supportedGraphicsAPIs & graphicsAPI))
            return NRIF_SKIP;

        NRI_ABORT_ON_FAILURE(nriCreateDevice(&deviceCreationDesc, &device));
    }

    // Query interfaces
    NriCoreInterface iCore = {0};
    NriHelperInterface iHelper = {0};
    {
        NRI_ABORT_ON_FAILURE(nriGetInterface(device, NRI_INTERFACE(NriCoreInterface), &iCore));
        NRI_ABORT_ON_FAILURE(nriGetInterface(device, NRI_INTERFACE(NriHelperInterface), &iHelper));

        const NriDeviceDesc* deviceDesc = iCore.GetDeviceDesc(device);
        if (deviceDesc->graphicsAPI == NriGraphicsAPI_D3D11 || !deviceDesc->features.enhancedBarriers)
            useSelfCopies = false; // Vulkan or D3D12 with AgilitySDK required
    }

    // Create buffers
    NriBuffer* bufferZero = NULL;
    NriBuffer* bufferOne = NULL;
    NriBuffer* bufferReadback = NULL;
    {
        NRI_ABORT_ON_FAILURE(iCore.CreateCommittedBuffer(device,
            NriMemoryLocation_DEVICE, 0.0f,
            &(NriBufferDesc){
                .size = bufferZeroSize,
                .usage = NriBufferUsageBits_NONE,
            },
            &bufferZero));

        NRI_ABORT_ON_FAILURE(iCore.CreateCommittedBuffer(device,
            NriMemoryLocation_DEVICE, 0.0f,
            &(NriBufferDesc){
                .size = bufferOneSize,
                .usage = NriBufferUsageBits_NONE,
            },
            &bufferOne));

        NRI_ABORT_ON_FAILURE(iCore.CreateCommittedBuffer(device,
            NriMemoryLocation_HOST_READBACK, 0.0f,
            &(NriBufferDesc){
                .size = bufferOneSize,
                .usage = NriBufferUsageBits_NONE,
            },
            &bufferReadback));
    }

    // Fill buffers
    NriQueue* queue = NULL;
    {
        NRI_ABORT_ON_FAILURE(iCore.GetQueue(device, NriQueueType_GRAPHICS, 0, &queue));

        uint8_t* zeroData = (uint8_t*)malloc(bufferZeroSize);
        memset(zeroData, 0, bufferZeroSize);

        uint8_t* garbageData = (uint8_t*)malloc(bufferOneSize);
        memset(garbageData, 1, bufferOneSize);

        NriBufferUploadDesc bufferUploads[2] = {
            (NriBufferUploadDesc){
                // fill "bufferZero" with "0"
                .data = zeroData,
                .buffer = bufferZero,
                .after = (NriAccessStage){
                    .access = NriAccessBits_COPY_SOURCE,
                },
            },
            (NriBufferUploadDesc){
                // fill "bufferOne" with "1"
                .data = garbageData,
                .buffer = bufferOne,
                .after = (NriAccessStage){
                    .access = NriAccessBits_COPY_DESTINATION,
                },
            },
        };

        iHelper.UploadData(queue, NULL, 0, bufferUploads, 2);

        free(zeroData);
        free(garbageData);
    }

    // Main
    NriCommandAllocator* commandAllocator = NULL;
    NriCommandBuffer* commandBuffer = NULL;
    {
        NRI_ABORT_ON_FAILURE(iCore.CreateCommandAllocator(queue, &commandAllocator));
        NRI_ABORT_ON_FAILURE(iCore.CreateCommandBuffer(commandAllocator, &commandBuffer));
        iCore.BeginCommandBuffer(commandBuffer, NULL);
        {
            // Clear "bufferOne" using "bufferZero"
            uint32_t size = bufferOneSize;
            uint32_t offset = 0;

            if (useSelfCopies) {
                // Self copies
                uint32_t blockSize = size < bufferZeroSize ? size : bufferZeroSize;
                uint32_t offsetOrig = offset;

                iCore.CmdCopyBuffer(commandBuffer, bufferOne, offset, bufferZero, 0, blockSize);

                offset += blockSize;
                size -= blockSize;

                while (size >= blockSize) {
                    if (useBarriersBetweenSelfCopies) {
                        iCore.CmdBarrier(commandBuffer,
                            &(NriBarrierDesc){
                                .bufferNum = 1,
                                .buffers = &(NriBufferBarrierDesc){
                                    .buffer = bufferOne,
                                    .before = (NriAccessStage){
                                        .access = NriAccessBits_COPY_DESTINATION | NriAccessBits_COPY_SOURCE,
                                        .stages = NriStageBits_COPY,
                                    },
                                    .after = (NriAccessStage){
                                        .access = NriAccessBits_COPY_DESTINATION | NriAccessBits_COPY_SOURCE,
                                        .stages = NriStageBits_COPY,
                                    },
                                },
                            });
                    }

                    iCore.CmdCopyBuffer(commandBuffer, bufferOne, offset, bufferOne, offsetOrig, blockSize);

                    offset += blockSize;
                    size -= blockSize;

                    blockSize <<= 1;
                }

                if (size)
                    iCore.CmdCopyBuffer(commandBuffer, bufferOne, offset, bufferOne, offsetOrig, size);
            } else {
                // No self copies
                while (size) {
                    uint32_t blockSize = size < bufferZeroSize ? size : bufferZeroSize;

                    iCore.CmdCopyBuffer(commandBuffer, bufferOne, offset, bufferZero, 0, blockSize);

                    offset += blockSize;
                    size -= blockSize;
                }
            }

            // Copy to readback
            iCore.CmdBarrier(commandBuffer,
                &(NriBarrierDesc){
                    .bufferNum = 1,
                    .buffers = &(NriBufferBarrierDesc){
                        .buffer = bufferOne,
                        .before = (NriAccessStage){
                            .access = NriAccessBits_COPY_DESTINATION,
                        },
                        .after = (NriAccessStage){
                            .access = NriAccessBits_COPY_SOURCE,
                        },
                    },
                });

            iCore.CmdCopyBuffer(commandBuffer, bufferReadback, 0, bufferOne, 0, NRI_WHOLE_SIZE);
        }
        iCore.EndCommandBuffer(commandBuffer);

        // Submit
        iCore.QueueSubmit(queue,
            &(NriQueueSubmitDesc){
                .commandBufferNum = 1,
                .commandBuffers = (const NriCommandBuffer* const*)&commandBuffer,
            });

        // Wait for idle
        iCore.QueueWaitIdle(queue);
    }

    {
        // Print "device address"
        printf("Device address 1 = 0x%016" PRIX64 "\n", iCore.GetBufferDeviceAddress(bufferZero));
        printf("Device address 2 = 0x%016" PRIX64 "\n", iCore.GetBufferDeviceAddress(bufferOne));
    }

    { // Validate result
        const uint8_t* result = (uint8_t*)iCore.MapBuffer(bufferReadback, 0, NRI_WHOLE_SIZE);
        {
            uint32_t sum = 0;
            for (uint32_t i = 0; i < bufferOneSize; i++)
                sum += result[i];

            printf("Result = %u (0 expected)\n", sum);
        }
        iCore.UnmapBuffer(bufferReadback);
    }

    { // Cleanup
        iCore.DestroyCommandBuffer(commandBuffer);
        iCore.DestroyCommandAllocator(commandAllocator);
        iCore.DestroyBuffer(bufferZero);
        iCore.DestroyBuffer(bufferOne);
        iCore.DestroyBuffer(bufferReadback);

        nriDestroyDevice(device);
    }

    return NRIF_OK;
}
