// © 2026 NVIDIA Corporation

#if defined(_WIN32)
#    include <dxgi1_6.h>
#    include <windows.h>
#endif

#include "NRIFramework.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <thread>

struct QueuedFrame {
    nri::CommandAllocator* commandAllocator;
    nri::CommandBuffer* commandBuffer;
};

class Sample : public SampleBase {
public:
    ~Sample();

    void InitCmdLine(cmdline::parser& cmdLine) override;
    void ReadCmdLine(cmdline::parser& cmdLine) override;
    bool Initialize(nri::GraphicsAPI graphicsAPI, bool) override;
    bool AppShouldClose() override;
    int Finish();
    void LatencySleep(uint32_t frameIndex) override;
    void RenderFrame(uint32_t frameIndex) override;

private:
    void PollTimings();
    void WaitForTrackedPresent();
    void Fail(const char* reason);
    uint64_t GetCpuTimestamp();

    NRIInterface NRI = {};
    nri::Device* m_Device = nullptr;
    nri::SwapChain* m_SwapChain = nullptr;
    nri::Queue* m_GraphicsQueue = nullptr;
    nri::Fence* m_FrameFence = nullptr;

    std::vector<QueuedFrame> m_QueuedFrames = {};
    std::vector<SwapChainTexture> m_SwapChainTextures;
    uint64_t m_FirstCpuTime = 0;
    uint64_t m_LastWaitedId = 0;
    uint64_t m_WaitNum = 0;
    uint64_t m_LastSubmittedId = 0;
    uint64_t m_LastReportedId = 0;
    uint64_t m_LastDisplayTime = 0;
    uint64_t m_ReportNum = 0;
    uint64_t m_DisplayedNum = 0;
    uint64_t m_NotDisplayedNum = 0;
    uint64_t m_QueryNum = 0;
    double m_TicksPerSecond = 1e9;
    double m_MaxQueryMs = 0.0;
    double m_LastReportAgeMs = 0.0;
    uint64_t m_LastRefreshDuration = 0;
    uint32_t m_PollFrames = 4;
    uint32_t m_Capacity = 8;
    uint32_t m_DelayMs = 0;
    bool m_Supported = false;
    bool m_RequireTiming = false;
    bool m_Failed = false;
    bool m_SurfaceUnsupported = false;
    bool m_MoveWindow = false;
    bool m_NativeStats = false;
    bool m_IsD3D12 = false;
    bool m_ForceVisible = false;
    bool m_WaitableRequested = false;
    bool m_WaitOnly = false;
    bool m_RequireWaitable = false;
};

Sample::~Sample() {
    if (NRI.HasCore()) {
        NRI.DeviceWaitIdle(m_Device);

        for (QueuedFrame& queuedFrame : m_QueuedFrames) {
            NRI.DestroyCommandBuffer(queuedFrame.commandBuffer);
            NRI.DestroyCommandAllocator(queuedFrame.commandAllocator);
        }

        for (SwapChainTexture& swapChainTexture : m_SwapChainTextures) {
            NRI.DestroyFence(swapChainTexture.acquireSemaphore);
            NRI.DestroyFence(swapChainTexture.releaseSemaphore);
            NRI.DestroyDescriptor(swapChainTexture.colorAttachment);
        }

        NRI.DestroyFence(m_FrameFence);
    }

    if (NRI.HasSwapChain())
        NRI.DestroySwapChain(m_SwapChain);

    nri::nriDestroyDevice(m_Device);
}

void Sample::InitCmdLine(cmdline::parser& cmdLine) {
    cmdLine.add<uint32_t>("timingPollFrames", 0, "collect timing reports every N frames", false, m_PollFrames);
    cmdLine.add<uint32_t>("timingCapacity", 0, "timing report batch capacity [1; 64]", false, m_Capacity);
    cmdLine.add<uint32_t>("timingDelayMs", 0, "pause every 60 frames to exercise queued/delayed presentation", false, m_DelayMs);
    cmdLine.add("requireTiming", 0, "fail instead of skipping when timing is unavailable");
    cmdLine.add("timingMoveWindow", 0, "move the window to the next display every 120 frames");
    cmdLine.add("timingNativeStats", 0, "print native Windows D3D12 frame statistics every 60 frames");
    cmdLine.add("timingForceVisible", 0, "raise and focus the presentation window above other apps for scanout verification");
    cmdLine.add("timingWaitable", 0, "request WAITABLE and wait for each previously tracked presentation");
    cmdLine.add("waitOnly", 0, "test WAITABLE without PRESENT_TIMING; makes no displayed-timestamp claim");
    cmdLine.add("requireWaitable", 0, "fail instead of skipping when waitable presentation is unavailable");
}

void Sample::ReadCmdLine(cmdline::parser& cmdLine) {
    m_PollFrames = std::max(1u, cmdLine.get<uint32_t>("timingPollFrames"));
    m_Capacity = std::clamp(cmdLine.get<uint32_t>("timingCapacity"), 1u, 64u);
    m_DelayMs = cmdLine.get<uint32_t>("timingDelayMs");
    m_RequireTiming = cmdLine.exist("requireTiming");
    m_MoveWindow = cmdLine.exist("timingMoveWindow");
    m_NativeStats = cmdLine.exist("timingNativeStats");
    m_ForceVisible = cmdLine.exist("timingForceVisible");
    m_WaitOnly = cmdLine.exist("waitOnly");
    m_RequireWaitable = cmdLine.exist("requireWaitable");
    m_WaitableRequested = cmdLine.exist("timingWaitable") || m_WaitOnly || m_RequireWaitable;
}

bool Sample::AppShouldClose() {
    return !m_Supported || m_Failed || m_SurfaceUnsupported;
}

void Sample::Fail(const char* reason) {
    printf("FAIL  Present timing: %s\n", reason);
    m_Failed = true;
}

uint64_t Sample::GetCpuTimestamp() {
    uint64_t gpuTime = 0;
    uint64_t cpuTime = 0;
    NRI.GetCalibratedTimestamps(*m_GraphicsQueue, gpuTime, cpuTime);

    return cpuTime;
}

void Sample::PollTimings() {
    // Zero capacity must leave all available reports queued and accept a null pointer
    uint32_t zero = 0;
    nri::Result result = NRI.GetPresentTimings(*m_SwapChain, nullptr, zero);

    if (result == nri::Result::UNSUPPORTED) {
        printf("SKIP  Presentation timing is unsupported by this surface\n");
        m_SurfaceUnsupported = true;

        return;
    }

    if (result != nri::Result::SUCCESS || zero != 0) {
        Fail("zero-capacity query failed");

        return;
    }

    // Bound draining to keep the query nonblocking even while presentation continues
    for (uint32_t batch = 0; batch < 64; batch++) {
        nri::PresentTiming timings[64] = {};
        uint32_t num = m_Capacity;
        const auto queryStart = std::chrono::steady_clock::now();
        result = NRI.GetPresentTimings(*m_SwapChain, timings, num);
        const double queryMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - queryStart).count();
        m_MaxQueryMs = std::max(m_MaxQueryMs, queryMs);
        m_QueryNum++;

        if (result != nri::Result::SUCCESS || num > m_Capacity) {
            Fail("query failed or exceeded the supplied capacity");

            return;
        }

        const uint64_t now = GetCpuTimestamp();
        const uint64_t tolerance = uint64_t(m_TicksPerSecond * 0.5);

        for (uint32_t i = 0; i < num; i++) {
            const nri::PresentTiming& timing = timings[i];

            if (timing.presentId == 0 || (timing.presentId & 1) != 0 || timing.presentId > m_LastSubmittedId || (timing.presentId / 2 - 1) % 17 == 0) {
                Fail("report refers to an untracked or unsubmitted ID");

                return;
            }

            if (timing.presentId <= m_LastReportedId) {
                Fail("duplicate or out-of-order presentation report");

                return;
            }

            if (timing.refreshDuration > 1000000000ull) {
                Fail("refresh duration exceeds one second");

                return;
            }

            if (timing.displayTime) {
                if (timing.displayTime < m_FirstCpuTime || timing.displayTime > (now + tolerance)) {
                    printf("  presentId=%" PRIu64 ", displayTime=%" PRIu64 ", firstCPU=%" PRIu64 ", nowCPU=%" PRIu64 "\n", timing.presentId, timing.displayTime, m_FirstCpuTime, now);
                    Fail("display timestamp is outside the CPU clock interval");

                    return;
                }

                if (m_LastDisplayTime && timing.displayTime < m_LastDisplayTime) {
                    Fail("display timestamps moved backwards");

                    return;
                }

                m_LastDisplayTime = timing.displayTime;
                m_LastReportAgeMs = (double(now) - double(timing.displayTime)) * 1000.0 / m_TicksPerSecond;
                m_DisplayedNum++;
            } else
                m_NotDisplayedNum++;

            m_LastReportedId = timing.presentId;
            m_LastRefreshDuration = timing.refreshDuration;
            m_ReportNum++;
        }

        if (num == 0)
            break;
    }

    char title[256] = {};
    snprintf(title, sizeof(title), "PresentTiming | reports %" PRIu64 " | displayed %" PRIu64 " | last ID %" PRIu64 " | age %.2f ms | refresh %.3f ms", m_ReportNum, m_DisplayedNum, m_LastReportedId, m_LastReportAgeMs, double(m_LastRefreshDuration) / 1e6);
    glfwSetWindowTitle(m_Window, title);
}

void Sample::WaitForTrackedPresent() {
    if (!m_WaitableRequested || m_LastSubmittedId <= m_LastWaitedId || m_Failed || m_SurfaceUnsupported)
        return;

    const nri::Result result = NRI.WaitForPresent(*m_SwapChain, m_LastSubmittedId);

    if (result == nri::Result::UNSUPPORTED) {
        printf("SKIP  Waitable presentation is unsupported by this surface\n");
        m_SurfaceUnsupported = true;

        return;
    }

    if (result != nri::Result::SUCCESS) {
        printf("WaitForPresent returned %u for queued presentId=%" PRIu64 "\n", uint32_t(result), m_LastSubmittedId);
        Fail("waiting for a tracked presentation failed");

        return;
    }

    m_LastWaitedId = m_LastSubmittedId;
    m_WaitNum++;

    if (m_WaitOnly) {
        char title[128] = {};
        snprintf(title, sizeof(title), "PresentTiming wait-only | successful waits %" PRIu64 " | last ID %" PRIu64, m_WaitNum, m_LastWaitedId);
        glfwSetWindowTitle(m_Window, title);
    }
}

int Sample::Finish() {
    if (m_Supported && !m_SurfaceUnsupported && !m_Failed) {
        NRI.DeviceWaitIdle(m_Device);
        WaitForTrackedPresent();

        // GPU idle does not imply scanout completion
        for (uint32_t i = 0; i < 25 && !m_WaitOnly && !m_Failed && !m_SurfaceUnsupported; i++) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            PollTimings();
        }
    }

    if (!m_Supported || m_SurfaceUnsupported)
        return (m_RequireTiming || m_RequireWaitable) ? NRIF_FAIL : NRIF_SKIP;

    if (m_WaitableRequested && m_WaitNum == 0)
        Fail("no tracked presentation was successfully waited for");

    if (m_WaitOnly) {
        printf("%s  Wait-only presentation: successfulWaits=%" PRIu64 ", lastWaitedID=%" PRIu64 ", timingQueries=%" PRIu64 "; displayed timestamps were not tested\n", m_Failed ? "FAIL" : "PASS", m_WaitNum, m_LastWaitedId, m_QueryNum);

        return m_Failed ? NRIF_FAIL : NRIF_OK;
    }

    if (m_DisplayedNum == 0)
        Fail("no displayed presentation was reported; run for more frames with the window visible");

    printf("%s  Present timing: reports=%" PRIu64 ", displayed=%" PRIu64 ", notDisplayed=%" PRIu64 ", queries=%" PRIu64 ", successfulWaits=%" PRIu64 ", maxQuery=%.3f ms, lastID=%" PRIu64 ", refresh=%.3f ms\n", m_Failed ? "FAIL" : "PASS", m_ReportNum, m_DisplayedNum, m_NotDisplayedNum, m_QueryNum, m_WaitNum, m_MaxQueryMs, m_LastReportedId, double(m_LastRefreshDuration) / 1e6);

    return m_Failed ? NRIF_FAIL : NRIF_OK;
}

bool Sample::Initialize(nri::GraphicsAPI graphicsAPI, bool) {
    m_IsD3D12 = graphicsAPI == nri::GraphicsAPI::D3D12;

    // Adapters
    nri::AdapterDesc adapterDesc[16] = {};
    uint32_t adapterDescsNum = helper::GetCountOf(adapterDesc);
    NRI_ABORT_ON_FAILURE(nri::nriEnumerateAdapters(adapterDesc, adapterDescsNum, graphicsAPI));

    if (adapterDescsNum == 0)
        exit(NRIF_SKIP);

    // Device
    nri::DeviceCreationDesc deviceCreationDesc = {};
    deviceCreationDesc.graphicsAPI = graphicsAPI;
    deviceCreationDesc.enableGraphicsAPIValidation = m_DebugAPI;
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
    NRI_ABORT_ON_FAILURE(nri::nriGetInterface(*m_Device, NRI_INTERFACE(nri::SwapChainInterface), (nri::SwapChainInterface*)&NRI));
    NRI_ABORT_ON_FAILURE(nri::nriGetInterface(*m_Device, NRI_INTERFACE(nri::HelperInterface), (nri::HelperInterface*)&NRI));

    // Command queue
    NRI_ABORT_ON_FAILURE(NRI.GetQueue(*m_Device, nri::QueueType::GRAPHICS, 0, m_GraphicsQueue));

    const nri::DeviceDesc& deviceDesc = NRI.GetDeviceDesc(*m_Device);
    m_Supported = (m_WaitOnly || deviceDesc.features.presentTiming) && (!m_WaitableRequested || deviceDesc.features.waitableSwapChain);

    printf("Presentation test: mode=%s, presentTiming=%s, waitable=%s, poll every %u frames, capacity=%u, delay=%u ms\n", m_WaitOnly ? "wait-only (no timing queries)" : (m_WaitableRequested ? "timing+waitable" : "timing"), deviceDesc.features.presentTiming ? "supported" : "unsupported", deviceDesc.features.waitableSwapChain ? "supported" : "unsupported", m_PollFrames, m_Capacity, m_DelayMs);

    if (!m_Supported) {
        printf("SKIP  This backend/device does not support the requested presentation features\n");

        return true;
    }

    if (!m_WaitOnly && !deviceDesc.features.calibratedTimestamps) {
        Fail("CPU timestamp calibration is unavailable");

        return true;
    }

#if defined(_WIN32)
    LARGE_INTEGER frequency = {};
    QueryPerformanceFrequency(&frequency);
    m_TicksPerSecond = double(frequency.QuadPart);
#endif

    // Fences
    NRI_ABORT_ON_FAILURE(NRI.CreateFence(*m_Device, {}, m_FrameFence));

    { // Swap chain
        nri::SwapChainDesc swapChainDesc = {};
        swapChainDesc.window = GetWindow();
        swapChainDesc.queue = m_GraphicsQueue;
        swapChainDesc.format = nri::SwapChainFormat::BT709_G22_8BIT;
        swapChainDesc.flags = (m_Vsync ? nri::SwapChainBits::VSYNC : nri::SwapChainBits::NONE) | nri::SwapChainBits::ALLOW_TEARING;

        if (!m_WaitOnly)
            swapChainDesc.flags |= nri::SwapChainBits::PRESENT_TIMING;

        if (m_WaitableRequested)
            swapChainDesc.flags |= nri::SwapChainBits::WAITABLE;

        swapChainDesc.width = (uint16_t)GetOutputResolution().x;
        swapChainDesc.height = (uint16_t)GetOutputResolution().y;
        swapChainDesc.textureNum = GetOptimalSwapChainTextureNum();
        swapChainDesc.queuedFrameNum = GetQueuedFrameNum();
        const nri::Result result = NRI.CreateSwapChain(*m_Device, swapChainDesc, m_SwapChain);

        if (result == nri::Result::UNSUPPORTED) {
            printf("SKIP  The surface does not support the requested swap chain features\n");
            m_SurfaceUnsupported = true;

            return true;
        }

        NRI_ABORT_ON_FAILURE(result);

        uint32_t swapChainTextureNum;
        nri::Texture* const* swapChainTextures = NRI.GetSwapChainTextures(*m_SwapChain, swapChainTextureNum);

        nri::Format swapChainFormat = NRI.GetTextureDesc(*swapChainTextures[0]).format;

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

    m_FirstCpuTime = m_WaitOnly ? 0 : GetCpuTimestamp();

    // Queued frames
    m_QueuedFrames.resize(GetQueuedFrameNum());

    for (QueuedFrame& queuedFrame : m_QueuedFrames) {
        NRI_ABORT_ON_FAILURE(NRI.CreateCommandAllocator(*m_GraphicsQueue, queuedFrame.commandAllocator));
        NRI_ABORT_ON_FAILURE(NRI.CreateCommandBuffer(*queuedFrame.commandAllocator, queuedFrame.commandBuffer));
    }

    return true;
}

void Sample::LatencySleep(uint32_t frameIndex) {
    if (!m_Supported || m_Failed || m_SurfaceUnsupported)
        return;

    uint32_t queuedFrameIndex = frameIndex % GetQueuedFrameNum();
    const QueuedFrame& queuedFrame = m_QueuedFrames[queuedFrameIndex];

    NRI.Wait(*m_FrameFence, frameIndex >= GetQueuedFrameNum() ? 1 + frameIndex - GetQueuedFrameNum() : 0);
    WaitForTrackedPresent();
    NRI.ResetCommandAllocator(*queuedFrame.commandAllocator);
}

void Sample::RenderFrame(uint32_t frameIndex) {
    if (m_ForceVisible && frameIndex == 0) {
        printf("Scanout test: explicitly raising/focusing the presentation window above other apps\n");
        glfwSetWindowAttrib(m_Window, GLFW_FLOATING, GLFW_TRUE);
        glfwRestoreWindow(m_Window);
        glfwShowWindow(m_Window);
        glfwFocusWindow(m_Window);
    }

    uint32_t queuedFrameIndex = frameIndex % GetQueuedFrameNum();
    const QueuedFrame& queuedFrame = m_QueuedFrames[queuedFrameIndex];

    // Acquire a swap chain texture
    uint32_t recycledSemaphoreIndex = frameIndex % (uint32_t)m_SwapChainTextures.size();
    nri::Fence* swapChainAcquireSemaphore = m_SwapChainTextures[recycledSemaphoreIndex].acquireSemaphore;

    uint32_t currentSwapChainTextureIndex = 0;
    NRI_ABORT_ON_FAILURE(NRI.AcquireNextTexture(*m_SwapChain, *swapChainAcquireSemaphore, currentSwapChainTextureIndex));

    const SwapChainTexture& swapChainTexture = m_SwapChainTextures[currentSwapChainTextureIndex];

    // Record
    nri::CommandBuffer& commandBuffer = *queuedFrame.commandBuffer;
    NRI_ABORT_ON_FAILURE(NRI.BeginCommandBuffer(commandBuffer, nullptr));
    {
        nri::TextureBarrierDesc textureBarriers = {};
        textureBarriers.texture = swapChainTexture.texture;
        textureBarriers.after = {nri::AccessBits::COLOR_ATTACHMENT, nri::Layout::COLOR_ATTACHMENT};
        textureBarriers.layerNum = 1;
        textureBarriers.mipNum = 1;

        nri::BarrierDesc barrierDesc = {};
        barrierDesc.textureNum = 1;
        barrierDesc.textures = &textureBarriers;
        NRI.CmdBarrier(commandBuffer, barrierDesc);

        nri::AttachmentDesc colorAttachmentDesc = {};
        colorAttachmentDesc.descriptor = swapChainTexture.colorAttachment;
        colorAttachmentDesc.clearValue.color.f = {float(frameIndex % 120) / 120.0f, 0.1f, 0.25f, 1.0f};
        colorAttachmentDesc.loadOp = nri::LoadOp::CLEAR;

        nri::RenderingDesc renderingDesc = {};
        renderingDesc.colorNum = 1;
        renderingDesc.colors = &colorAttachmentDesc;

        NRI.CmdBeginRendering(commandBuffer, renderingDesc);
        NRI.CmdEndRendering(commandBuffer);

        textureBarriers.before = textureBarriers.after;
        textureBarriers.after = {nri::AccessBits::NONE, nri::Layout::PRESENT, nri::StageBits::NONE};

        NRI.CmdBarrier(commandBuffer, barrierDesc);
    }
    NRI_ABORT_ON_FAILURE(NRI.EndCommandBuffer(commandBuffer));

    { // Submit
        nri::FenceSubmitDesc textureAcquiredFence = {};
        textureAcquiredFence.fence = swapChainAcquireSemaphore;
        textureAcquiredFence.stages = nri::StageBits::COLOR_ATTACHMENT;

        nri::FenceSubmitDesc renderingFinishedFence = {};
        renderingFinishedFence.fence = swapChainTexture.releaseSemaphore;

        nri::QueueSubmitDesc queueSubmitDesc = {};
        queueSubmitDesc.waitFences = &textureAcquiredFence;
        queueSubmitDesc.waitFenceNum = 1;
        queueSubmitDesc.commandBuffers = &queuedFrame.commandBuffer;
        queueSubmitDesc.commandBufferNum = 1;
        queueSubmitDesc.signalFences = &renderingFinishedFence;
        queueSubmitDesc.signalFenceNum = 1;

        NRI_ABORT_ON_FAILURE(NRI.QueueSubmit(*m_GraphicsQueue, queueSubmitDesc));
    }

    // Sparse IDs and occasional untracked frames exercise both contracts
    uint64_t presentId = (frameIndex % 17 == 0) ? 0 : uint64_t(frameIndex + 1) * 2;
    NRI_ABORT_ON_FAILURE(NRI.QueuePresent(*m_SwapChain, *swapChainTexture.releaseSemaphore, presentId));

    if (presentId)
        m_LastSubmittedId = presentId;

    { // Signaling after "Present" improves D3D11 performance a bit
        nri::FenceSubmitDesc signalFence = {};
        signalFence.fence = m_FrameFence;
        signalFence.value = 1 + frameIndex;

        nri::QueueSubmitDesc queueSubmitDesc = {};
        queueSubmitDesc.signalFences = &signalFence;
        queueSubmitDesc.signalFenceNum = 1;

        NRI_ABORT_ON_FAILURE(NRI.QueueSubmit(*m_GraphicsQueue, queueSubmitDesc));
    }

#if defined(_WIN32)
    if (m_NativeStats && m_IsD3D12 && frameIndex % 60 == 0) {
        IDXGISwapChain* swapChain = (IDXGISwapChain*)NRI.GetSwapChainNativeObject(m_SwapChain);
        DXGI_SWAP_CHAIN_DESC swapChainDesc = {};
        swapChain->GetDesc(&swapChainDesc);

        DXGI_FRAME_STATISTICS stats = {};
        UINT lastPresent = 0;
        HRESULT statsResult = swapChain->GetFrameStatistics(&stats);
        HRESULT countResult = swapChain->GetLastPresentCount(&lastPresent);
        printf("DXGI frame=%u statsHR=0x%08X lastHR=0x%08X lastCount=%u presentCount=%u presentRefresh=%u syncRefresh=%u syncQPC=%" PRIu64 "\n", frameIndex, uint32_t(statsResult), uint32_t(countResult), lastPresent, stats.PresentCount, stats.PresentRefreshCount, stats.SyncRefreshCount, uint64_t(stats.SyncQPCTime.QuadPart));
        printf("  visible=%d iconic=%d\n", int(IsWindowVisible(swapChainDesc.OutputWindow)), int(IsIconic(swapChainDesc.OutputWindow)));
    }
#endif

    if (m_DelayMs && frameIndex != 0 && frameIndex % 60 == 0)
        std::this_thread::sleep_for(std::chrono::milliseconds(m_DelayMs));

    if (!m_WaitOnly && (frameIndex + 1) % m_PollFrames == 0)
        PollTimings();

    if (m_MoveWindow && frameIndex != 0 && frameIndex % 120 == 0) {
        int monitorNum = 0;
        GLFWmonitor** monitors = glfwGetMonitors(&monitorNum);

        if (monitorNum > 1) {
            const uint32_t monitorIndex = (frameIndex / 120) % uint32_t(monitorNum);
            int x = 0;
            int y = 0;
            glfwGetMonitorPos(monitors[monitorIndex], &x, &y);
            glfwSetWindowPos(m_Window, x + 32, y + 32);
            printf("Moved presentation window to display %u/%d to exercise timing-domain changes\n", monitorIndex + 1, monitorNum);
        } else if (frameIndex == 120)
            printf("SKIP  Display-move coverage needs at least two monitors\n");
    }
}

int main(int argc, char** argv) {
    SampleBase::EnableMemoryLeakDetection(0);
    Sample sample;

    if (!sample.Create(argc, argv, "PresentTiming"))
        return NRIF_FAIL;

    sample.RenderLoop();

    return sample.Finish();
}
