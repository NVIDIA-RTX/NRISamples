// © 2026 NVIDIA Corporation

#if defined(_WIN32)
#    include <windows.h>
#endif

#include "NRIFramework.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>

constexpr uint32_t PACING_FRAME_NUM = 3;
constexpr uint32_t PACING_HISTORY_NUM = 240;

enum class PacingMode : uint32_t {
    QUEUE,
    SLEEP,
    HYBRID,
    SPIN,
    PRESENT_WAIT,
    PRESENT_WAIT_CAP,
    DRIVER_CAP,
    LOW_LATENCY,
    LOW_LATENCY_BOOST,
    LOW_LATENCY_CAP,
    LOW_LATENCY_BOOST_CAP,
    NUM
};

enum class Presentation : uint32_t {
    TEARING,
    MAILBOX,
    VSYNC,
    ADAPTIVE,
    LATEST_READY,
    NUM
};

enum class CpuLimiter : uint32_t {
    NONE,
    SLEEP,
    HYBRID,
    SPIN
};

struct PacingPolicy {
    const char* name;
    const char* argument;
    const char* description;
    const char* benefit;
    const char* tradeoff;
    CpuLimiter cpuLimiter;
    bool waitPresent;
    bool driverSleep;
    bool lowLatency;
    bool boost;
    bool driverCap;
};

struct PacingConfig {
    PacingMode mode = PacingMode::HYBRID;
    Presentation presentation = Presentation::TEARING;
    uint32_t queueDepth = 2;
    float targetFps = 60.0f;
    float cpuWorkMs = 0.0f;
    float cpuJitterMs = 0.0f;
    uint32_t gpuPasses = 0;
    bool displayTiming = true;
};

struct PacingFrame {
    nri::CommandAllocator* allocator = nullptr;
    nri::CommandBuffer* commands = nullptr;
    nri::Fence* acquireSemaphore = nullptr;
    uint64_t fenceValue = 0;
};

struct PacingHistory {
    std::array<float, PACING_HISTORY_NUM> values = {};
    uint32_t count = 0;
    uint32_t next = 0;
};

struct PacingLatencyFrame {
    uint64_t presentId = 0;
    uint64_t cpuUpdateTicks = 0;
    uint32_t epoch = 0;
};

struct PacingLatencyHistory {
    PacingHistory history;
    uint64_t samples = 0;
    uint64_t unmatched = 0;
    uint64_t invalid = 0;
    uint64_t lastReportId = 0;
    uint64_t lastSkippedId = 0;
    double lastSampleTime = 0;
};

struct PacingMeasurement {
    double start = 0;
    double simulation = 0;
    double gpuWait = 0;
    double presentWait = 0;
    double limiterWait = 0;
    double driverWait = 0;
    double acquire = 0;
    double submit = 0;
    double present = 0;
    uint64_t cpuUpdateTicks = 0;
    uint32_t latencyEpoch = 0;
};

struct PacingCsvRow {
    PacingMeasurement measurement;
    uint64_t presentId;
    uint32_t epoch;
    PacingConfig config;
    double cpuInterval;
    double wallTime;
    double referenceTime;
};

class Sample : public SampleBase {
public:
    ~Sample();

    void InitCmdLine(cmdline::parser& cmdLine) override;
    void ReadCmdLine(cmdline::parser& cmdLine) override;
    bool Initialize(nri::GraphicsAPI graphicsAPI, bool) override;
    void LatencySleep(uint32_t frameIndex) override;
    void PrepareFrame(uint32_t frameIndex) override;
    void RenderFrame(uint32_t frameIndex) override;
    bool AppShouldClose() override;
    int Finish();

private:
    bool CreateSwapChain();
    void DestroySwapChain();
    void ApplyConfig();
    void ResetMeasurements();
    void PollPresentTimings();
    void DrawControls();
    void DrawAnimation();
    void DrawStatistics();
    void ResetLatencyMeasurements();
    uint64_t GetLatencyCpuTimestamp();
    const PacingLatencyFrame* FindLatencyFrame(uint64_t presentId) const;
    void RecordDisplayLatency(const nri::PresentTiming& timing);
    void PollDriverLatency();
    void DrawPacingStatistics();
    void DrawLatencyStatistics();
    void AdvanceMode();
    void PacingUnavailable(const char* operation, nri::Result result);

    NRIInterface NRI = {};
    nri::Device* m_Device = nullptr;
    nri::Queue* m_Queue = nullptr;
    nri::SwapChain* m_SwapChain = nullptr;
    nri::Fence* m_FrameFence = nullptr;
    nri::Streamer* m_Streamer = nullptr;
    std::array<PacingFrame, PACING_FRAME_NUM> m_Frames = {};
    std::vector<SwapChainTexture> m_Images;

    PacingConfig m_Requested;
    PacingConfig m_Active;
    PacingMeasurement m_Current;
    PacingMeasurement m_LastMeasurement;
    PacingHistory m_CpuHistory;
    PacingHistory m_GpuWaitHistory;
    PacingHistory m_PacerHistory;
    PacingHistory m_PresentHistory;
    PacingHistory m_DisplayHistory;
    std::array<PacingLatencyFrame, 2048> m_LatencyFrames = {};
    PacingLatencyHistory m_DisplayLatency;
    PacingLatencyHistory m_DriverLatency;
    uint32_t m_LatencyEpoch = 0;
    uint64_t m_LatencyStartId = 0;
    bool m_LatencyEnabled = false;
    bool m_LatencyClockSupported = false;
    nri::Result m_DriverLatencyResult = nri::Result::SUCCESS;
    std::array<uint64_t, (size_t)PacingMode::NUM> m_ModeFrames = {};

    uint64_t m_SubmittedNum = 0;
    uint64_t m_LastPresentId = 0;
    uint64_t m_LastDisplayTime = 0;
    uint64_t m_LastReportedId = 0;
    uint64_t m_ReportNum = 0;
    uint64_t m_ZeroTimeNum = 0;
    uint64_t m_ReportGaps = 0;
    uint64_t m_EpochStartFrame = 0;
    uint64_t m_ReferenceStep = 0;
    uint32_t m_Epoch = 0;
    uint32_t m_CycleFrames = 120;
    uint32_t m_CycleCount = 0;
    uint32_t m_CycledModes = 0;
    double m_EpochTime = 0;
    double m_ReferenceOffsetSeconds = 0;
    double m_LastSampleTime = 0;
    double m_LastReportTime = 0;
    double m_NextDeadline = 0;
    double m_HybridGuardMs = 0.5;
    double m_CpuTicksPerSecond = 1e9;
    float m_Speed = 260.0f;
    bool m_WaitSupported = false;
    bool m_LowLatencySupported = false;
    bool m_TimingSupported = false;
    bool m_LatestReadySupported = false;
    bool m_TimingActive = false;
    bool m_LowLatencyActive = false;
    bool m_Recreate = true;
    bool m_Inactive = false;
    bool m_Background = false;
    bool m_AutoCycle = false;
    bool m_CyclePresentation = false;
    bool m_CycleComplete = false;
    bool m_Failed = false;
    bool m_FramePrepared = false;
    bool m_ResetRequested = false;
    bool m_AlignMotionRequested = false;
    bool m_UnsupportedRequest = false;
    void* m_CpuTimer = nullptr;
    bool m_QueryRefreshInfo = true;
    bool m_IsWgpu = false;
    uint64_t m_NotReadyNum = 0;
    double m_LastRefreshPoll = 0;
    nri::DisplayRefreshInfo m_RefreshInfo = {};
    nri::Result m_RefreshInfoResult = nri::Result::UNSUPPORTED;
    std::string m_Status;
    std::string m_CsvPath;
    std::vector<PacingCsvRow> m_CsvRows;
    uint32_t m_CsvNext = 0;
};

static constexpr PacingPolicy PACING_POLICIES[] = {
    {"No extra pacing", "queue",
        "Start another frame when GPU resources are available.",
        "A useful baseline for throughput and workload comparisons.",
        "No FPS cap; workload and presentation determine the rhythm.",
        CpuLimiter::NONE, false, false, false, false, false},
    {"CPU cap: sleep", "sleep",
        "Sleep until the next CPU frame is due.",
        "Spends little CPU time waiting.",
        "The OS may wake the thread late, making frame spacing uneven.",
        CpuLimiter::SLEEP, false, false, false, false, false},
    {"CPU cap: hybrid", "hybrid",
        "Sleep for most of the interval, then yield near the deadline.",
        "Balances timing precision and CPU use.",
        "The finishing wait costs CPU time; scheduling can still delay a frame.",
        CpuLimiter::HYBRID, false, false, false, false, false},
    {"CPU cap: spin", "spin",
        "Keep checking the clock until the next CPU frame is due.",
        "Avoids the wake-up delay of sleeping.",
        "Can occupy a CPU core while waiting; the OS can still interrupt it.",
        CpuLimiter::SPIN, false, false, false, false, false},
    {"Presentation wait", "present",
        "Wait for presentation feedback before starting another frame.",
        "Limits how far the CPU runs ahead of presentation.",
        "No FPS cap; the wait's behavior depends on the backend.",
        CpuLimiter::NONE, true, false, false, false, false},
    {"Presentation wait + CPU cap", "present-cap",
        "Wait for presentation feedback, then apply the hybrid CPU cap.",
        "Combines presentation pacing with a chosen rate limit.",
        "May wait in both places; neither wait can make a late frame ready sooner.",
        CpuLimiter::HYBRID, true, false, false, false, false},
    {"Driver FPS cap", "driver-cap",
        "Ask the driver to delay frame starts to enforce a minimum interval.",
        "Uses the driver's FPS limiter.",
        "Requires driver support; low-latency scheduling is off in this mode.",
        CpuLimiter::NONE, false, true, false, false, true},
    {"Driver low latency", "low-latency",
        "Let the driver time frame starts before input and simulation.",
        "Can reduce the queue of unfinished frames.",
        "Does not request an FPS cap; driver and presentation may still limit the rate.",
        CpuLimiter::NONE, false, true, true, false, false},
    {"Driver low latency + Boost", "boost",
        "Use driver low-latency scheduling with a performance hint.",
        "May help maintain performance under light load.",
        "May increase power use; driver and presentation may still limit the rate.",
        CpuLimiter::NONE, false, true, true, true, false},
    {"Driver low latency + FPS cap", "low-latency-cap",
        "Combine driver low-latency scheduling with a minimum frame interval.",
        "Limits FPS while the driver times frame starts.",
        "Requires driver support; heavy work can still run below the cap.",
        CpuLimiter::NONE, false, true, true, false, true},
    {"Driver low latency + Boost + cap", "boost-cap",
        "Combine driver scheduling, an FPS cap and a performance hint.",
        "Adds an FPS limit and Boost to driver pacing.",
        "May increase power use; requires driver support.",
        CpuLimiter::NONE, false, true, true, true, true},
};

static_assert(helper::GetCountOf(PACING_POLICIES) == (uint32_t)PacingMode::NUM, "Pacing policy table");

static constexpr const char* PRESENTATION_NAMES[] = {
    "Tearing allowed",
    "No tearing preferred",
    "VSync",
    "Adaptive VSync",
    "Latest-ready VSync",
};

static constexpr const char* PRESENTATION_DESCRIPTIONS[] = {
    "Allow frames between refreshes. Can tear; VRR still depends on driver/display settings.",
    "Prefer uncapped presentation without tearing. The backend may use Mailbox or fall back to VSync.",
    "Queue frames for refresh boundaries. Avoids tearing, but may add waiting and latency.",
    "Use VSync when on time; allow tearing when late. Backend support varies.",
    "At a refresh boundary, prefer the newest ready frame. Older queued frames may be skipped.",
};

static constexpr float PACING_CONTROLS_WIDTH = 323.0f;
static constexpr float PACING_CONTENT_LEFT = PACING_CONTROLS_WIDTH + 50.0f;
static constexpr float PACING_ANIMATION_TOP = 100.0f;
static constexpr float PACING_LANE_HEIGHT = 130.0f;
static constexpr float PACING_LANE_GAP = 42.0f;
static constexpr float PACING_STATISTICS_TOP = 480.0f;
static constexpr ImU32 PACING_REAL_COLOR = IM_COL32(64, 215, 191, 255);
static constexpr ImU32 PACING_STEP_COLOR = IM_COL32(255, 184, 84, 255);

struct PacingRange {
    double average = 0;
    float minimum = 0;
    float maximum = 0;
};

static inline bool HasFullPacingView(const ImVec2& size) {
    return size.x >= 1920.0f && size.y >= 1080.0f;
}

static inline bool HasFpsCap(const PacingPolicy& policy) {
    return policy.cpuLimiter != CpuLimiter::NONE || policy.driverCap;
}

struct PacingWorkload {
    const char* name;
    const char* argument;
    const char* tooltip;
    float cpuIntervals;
    float jitterIntervals;
    uint32_t gpuPasses;
};

static constexpr PacingWorkload PACING_WORKLOADS[] = {
    {"Light", "light", "Remove added CPU and GPU work.", 0, 0, 0},
    {"CPU heavy", "cpu", "Add steady CPU work to every frame. Remove added GPU work.", 1.25f, 0, 0},
    {"GPU heavy", "gpu", "Clear the image 256 extra times per frame. Remove added CPU work.", 0, 0, 256},
    {"Uneven CPU", "uneven", "Add CPU work every other frame.", 0, 1.25f, 0},
    {"Mixed", "mixed", "Add both CPU work and GPU clear passes.", 0.5f, 0, 128},
};

static inline void ApplyWorkload(PacingConfig& config, const PacingWorkload& workload) {
    const float interval = 1000.0f / config.targetFps;
    config.cpuWorkMs = std::min(30.0f, interval * workload.cpuIntervals);
    config.cpuJitterMs = std::min(30.0f, interval * workload.jitterIntervals);
    config.gpuPasses = workload.gpuPasses;
}

static inline bool MatchesWorkload(const PacingConfig& config, const PacingWorkload& workload) {
    PacingConfig expected = config;
    ApplyWorkload(expected, workload);

    return config.cpuWorkMs == expected.cpuWorkMs && config.cpuJitterMs == expected.cpuJitterMs && config.gpuPasses == expected.gpuPasses;
}

static inline void ShowPacingTooltip(const char* text) {
    ImGui::BeginTooltip();
    ImGui::PushTextWrapPos(ImGui::GetFontSize() * 30.0f);
    ImGui::TextUnformatted(text);
    ImGui::PopTextWrapPos();
    ImGui::EndTooltip();
}

static inline void PacingTooltip(const char* text) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
        ShowPacingTooltip(text);
}

static inline void DrawDisplayRefreshRate(const nri::DisplayRefreshInfo& info, nri::Result result, bool enabled) {
    if (!enabled)
        ImGui::TextUnformatted("Display refresh: query off");
    else if (result != nri::Result::SUCCESS || (info.nominalRefreshRate == 0 && info.minRefreshRate == 0 && info.maxRefreshRate == 0))
        ImGui::TextUnformatted("Display refresh: unknown");
    else if (info.nominalRefreshRate > 0)
        ImGui::Text("Display refresh: %.2f Hz", info.nominalRefreshRate);
    else if (info.minRefreshRate > 0 && info.minRefreshRate == info.maxRefreshRate)
        ImGui::Text("Display refresh: %.2f Hz", info.maxRefreshRate);
    else if (info.minRefreshRate > 0 && info.maxRefreshRate > 0)
        ImGui::Text("Display refresh: %.2f - %.2f Hz", info.minRefreshRate, info.maxRefreshRate);
    else if (info.maxRefreshRate > 0)
        ImGui::Text("Display refresh: up to %.2f Hz", info.maxRefreshRate);
    else
        ImGui::Text("Display refresh: %.2f Hz minimum", info.minRefreshRate);
    PacingTooltip("Configured display refresh rate. VRR can vary the time between refreshes.");
}

static inline double PacingNowMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static inline void PushHistory(PacingHistory& history, double value) {
    history.values[history.next] = (float)value;
    history.next = (history.next + 1) % PACING_HISTORY_NUM;
    history.count = std::min(history.count + 1, PACING_HISTORY_NUM);
}

static inline float HistoryPercentile95(const PacingHistory& history) {
    if (!history.count)
        return 0;
    std::array<float, PACING_HISTORY_NUM> samples = history.values;
    const uint32_t index = (95 * history.count + 99) / 100 - 1;
    std::nth_element(samples.begin(), samples.begin() + index, samples.begin() + history.count);

    return samples[index];
}

static inline void AddLatencySample(PacingLatencyHistory& latency, double milliseconds, uint64_t presentId) {
    PushHistory(latency.history, milliseconds);
    latency.samples++;
    latency.lastReportId = presentId;
    latency.lastSampleTime = PacingNowMs();
}

static inline PacingRange GetHistoryRange(const PacingHistory& history) {
    PacingRange range = {};
    for (uint32_t i = 0; i < history.count; i++) {
        const float value = history.values[i];
        range.average += value;
        range.minimum = i ? std::min(range.minimum, value) : value;
        range.maximum = std::max(range.maximum, value);
    }

    if (history.count)
        range.average /= history.count;

    return range;
}

static inline void PlotHistory(const char* label, const PacingHistory& history, float maximum, float height, float reference, ImU32 color, bool latency = false) {
    ImGui::BeginGroup();

    const PacingRange range = GetHistoryRange(history);
    ImGui::TextUnformatted(label);
    ImGui::SameLine();

    if (latency)
        ImGui::TextDisabled("average %.2f ms | 95th percentile %.2f ms | %u samples | scale 0 - %.1f ms", range.average, HistoryPercentile95(history), history.count, maximum);
    else
        ImGui::TextDisabled("avg %.2f ms | range %.2f - %.2f ms | %u samples", range.average, range.minimum, range.maximum, history.count);

    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 size = ImVec2(std::max(1.0f, ImGui::GetContentRegionAvail().x), height);
    const float bottom = origin.y + size.y;
    const float right = origin.x + size.x;
    ImDrawList* draw = ImGui::GetWindowDrawList();
    ImGui::Dummy(size);
    draw->AddRectFilled(origin, ImVec2(right, bottom), IM_COL32(18, 25, 35, 255), 3.0f);

    for (uint32_t i = 1; i < 4; i++) {
        const float y = origin.y + size.y * float(i) / 4.0f;
        draw->AddLine(ImVec2(origin.x, y), ImVec2(right, y), IM_COL32(43, 54, 69, 180));
    }

    if (reference > 0.0f && reference < maximum) {
        const float y = bottom - reference / maximum * size.y;
        for (float x = origin.x; x < right; x += 12.0f)
            draw->AddLine(ImVec2(x, y), ImVec2(std::min(x + 6.0f, right), y), IM_COL32(220, 227, 237, 150));
    }

    ImVec2 previous = {};
    for (uint32_t i = 0; i < history.count; i++) {
        const uint32_t index = (history.next + PACING_HISTORY_NUM - history.count + i) % PACING_HISTORY_NUM;
        const float value = history.values[index];
        const float x = right - size.x * float(history.count - 1 - i) / float(PACING_HISTORY_NUM - 1);
        const ImVec2 point = ImVec2(x, bottom - std::clamp(value / maximum, 0.0f, 1.0f) * size.y);
        if (i)
            draw->AddLine(previous, point, color, 1.5f);

        if (value > maximum)
            draw->AddLine(ImVec2(x, origin.y), ImVec2(x, origin.y + 5.0f), IM_COL32(255, 112, 112, 255), 2.0f);
        previous = point;
    }

    if (history.count)
        draw->AddCircleFilled(previous, 2.5f, color);
    ImGui::EndGroup();
}

static inline float LastHistory(const PacingHistory& history) {
    return history.count ? history.values[(history.next + PACING_HISTORY_NUM - 1) % PACING_HISTORY_NUM] : 0.0f;
}

static inline bool SameConfig(const PacingConfig& a, const PacingConfig& b) {
    return a.mode == b.mode && a.presentation == b.presentation && a.queueDepth == b.queueDepth && a.targetFps == b.targetFps && a.cpuWorkMs == b.cpuWorkMs && a.cpuJitterMs == b.cpuJitterMs && a.gpuPasses == b.gpuPasses && a.displayTiming == b.displayTiming;
}

static inline bool SupportsPresentation(Presentation presentation, bool webGpu, bool latestReady) {
    if (presentation == Presentation::LATEST_READY)
        return latestReady;
    // WGPU exposes FIFO and uncapped preferences, but no FIFO_RELAXED equivalent
    return !webGpu || presentation != Presentation::ADAPTIVE;
}

static inline void WaitForCpuDeadline(double deadline, CpuLimiter limiter, void* timer, double& hybridGuardMs) {
#if !defined(_WIN32)
    (void)timer;
#endif
    for (;;) {
        double remaining = deadline - PacingNowMs();
        if (remaining <= 0.0)
            return;

        if (limiter == CpuLimiter::SLEEP)
            std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(remaining));
        else if (limiter == CpuLimiter::HYBRID) {
            if (remaining > hybridGuardMs + 0.2) {
                const double requested = remaining - hybridGuardMs;
                const double begin = PacingNowMs();
                bool waited = false;
#if defined(_WIN32)
                if (timer) {
                    LARGE_INTEGER due = {};
                    due.QuadPart = -(LONGLONG)(requested * 10000.0);

                    if (SetWaitableTimerEx((HANDLE)timer, &due, 0, nullptr, nullptr, nullptr, 0))
                        waited = WaitForSingleObject((HANDLE)timer, INFINITE) == WAIT_OBJECT_0;
                }
#endif
                if (!waited)
                    std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(requested));

                const double overshoot = std::max(0.0, PacingNowMs() - begin - requested);
                hybridGuardMs = std::max({0.25, hybridGuardMs * 0.99, overshoot + 0.2});
            } else
                std::this_thread::yield();
        }
    }
}

Sample::~Sample() {
    if (m_Device && NRI.HasCore()) {
        NRI.DeviceWaitIdle(m_Device);
        DestroySwapChain();

        for (PacingFrame& frame : m_Frames) {
            NRI.DestroyCommandBuffer(frame.commands);
            NRI.DestroyCommandAllocator(frame.allocator);
        }
        NRI.DestroyFence(m_FrameFence);
    }

    if (m_Streamer)
        NRI.DestroyStreamer(m_Streamer);
    DestroyImgui();
    nri::nriDestroyDevice(m_Device);
#if defined(_WIN32)
    if (m_CpuTimer)
        CloseHandle((HANDLE)m_CpuTimer);
#endif
}

void Sample::InitCmdLine(cmdline::parser& cmdLine) {
    cmdLine.add<std::string>("pacing", 0, "queue, sleep, hybrid, spin, present, present-cap, driver-cap, low-latency, boost, low-latency-cap, boost-cap", false, "hybrid");
    cmdLine.add<uint32_t>("presentation", 0, "preferred presentation: 0 tearing, 1 no tearing, 2 vsync, 3 adaptive, 4 latest-ready", false, 0);
    cmdLine.add<float>("targetFps", 0, "CPU/driver cap and frame-step reference rate [10; 1000]", false, 60.0f);
    cmdLine.add<uint32_t>("queueDepth", 0, "maximum queued GPU frames [1; 3]", false, 2);
    cmdLine.add<float>("cpuWorkMs", 0, "synthetic CPU work after input [0; 30] ms", false, 0.0f);
    cmdLine.add<float>("cpuJitterMs", 0, "extra CPU work on alternating frames [0; 30] ms", false, 0.0f);
    cmdLine.add<uint32_t>("gpuPasses", 0, "extra GPU attachment-clear passes [0; 256]", false, 0);
    cmdLine.add<std::string>("workload", 0, "light, cpu, gpu, uneven, mixed; explicit work options override the preset", false, "");
    cmdLine.add("latencyStats", 0, "collect and show optional latency statistics");
    cmdLine.add("noDisplayTiming", 0, "disable optional presentation timing queries");
    cmdLine.add("noRefreshInfo", 0, "disable optional display refresh-state queries");
    cmdLine.add("cycleModes", 0, "exercise every supported pacing policy, then close");
    cmdLine.add("cyclePresentation", 0, "also vary preferred presentation during the mode cycle");
    cmdLine.add<uint32_t>("cycleFrames", 0, "rendered frames per mode during automatic cycling", false, 120);
    cmdLine.add<std::string>("csv", 0, "optional bounded CPU measurement CSV written at shutdown", false, "");
}

void Sample::ReadCmdLine(cmdline::parser& cmdLine) {
    const std::string mode = cmdLine.get<std::string>("pacing");
    bool found = false;
    for (uint32_t i = 0; i < (uint32_t)PacingMode::NUM; i++) {
        if (mode == PACING_POLICIES[i].argument) {
            m_Requested.mode = (PacingMode)i;
            found = true;
        }
    }

    if (!found) {
        printf("Unknown pacing policy: %s\n", mode.c_str());
        exit(NRIF_FAIL);
    }
    m_Requested.presentation = (Presentation)std::min(cmdLine.get<uint32_t>("presentation"), (uint32_t)Presentation::NUM - 1);
    if (cmdLine.exist("vsync") && !cmdLine.exist("presentation"))
        m_Requested.presentation = Presentation::VSYNC;
    m_Requested.targetFps = cmdLine.get<float>("targetFps");
    m_Requested.cpuWorkMs = cmdLine.get<float>("cpuWorkMs");
    m_Requested.cpuJitterMs = cmdLine.get<float>("cpuJitterMs");
    if (!std::isfinite(m_Requested.targetFps) || !std::isfinite(m_Requested.cpuWorkMs) || !std::isfinite(m_Requested.cpuJitterMs)) {
        printf("Pacing rates and workloads must be finite\n");
        exit(NRIF_FAIL);
    }
    m_Requested.targetFps = std::clamp(m_Requested.targetFps, 10.0f, 1000.0f);
    m_Requested.cpuWorkMs = std::clamp(m_Requested.cpuWorkMs, 0.0f, 30.0f);
    m_Requested.cpuJitterMs = std::clamp(m_Requested.cpuJitterMs, 0.0f, 30.0f);
    m_Requested.queueDepth = std::clamp(cmdLine.get<uint32_t>("queueDepth"), 1u, PACING_FRAME_NUM);
    m_Requested.gpuPasses = std::min(cmdLine.get<uint32_t>("gpuPasses"), 256u);

    if (cmdLine.exist("workload")) {
        const std::string argument = cmdLine.get<std::string>("workload");
        const PacingConfig explicitConfig = m_Requested;
        bool foundWorkload = false;
        for (const PacingWorkload& workload : PACING_WORKLOADS) {
            if (argument == workload.argument) {
                ApplyWorkload(m_Requested, workload);
                foundWorkload = true;
                break;
            }
        }

        if (!foundWorkload) {
            printf("Unknown workload preset: %s\n", argument.c_str());
            exit(NRIF_FAIL);
        }

        if (cmdLine.exist("cpuWorkMs"))
            m_Requested.cpuWorkMs = explicitConfig.cpuWorkMs;
        if (cmdLine.exist("cpuJitterMs"))
            m_Requested.cpuJitterMs = explicitConfig.cpuJitterMs;
        if (cmdLine.exist("gpuPasses"))
            m_Requested.gpuPasses = explicitConfig.gpuPasses;
    }
    m_Requested.displayTiming = !cmdLine.exist("noDisplayTiming");
    m_QueryRefreshInfo = !cmdLine.exist("noRefreshInfo");
    m_LatencyEnabled = cmdLine.exist("latencyStats");
    m_Background = cmdLine.exist("noFocus");
    m_AutoCycle = cmdLine.exist("cycleModes");
    m_CyclePresentation = cmdLine.exist("cyclePresentation");
    m_CycleFrames = std::max(cmdLine.get<uint32_t>("cycleFrames"), 8u);
    m_CsvPath = cmdLine.get<std::string>("csv");

    if (!m_CsvPath.empty())
        m_CsvRows.reserve(8192);
}

bool Sample::Initialize(nri::GraphicsAPI graphicsAPI, bool) {
    nri::AdapterDesc adapters[2] = {};
    uint32_t adapterNum = helper::GetCountOf(adapters);
    NRI_ABORT_ON_FAILURE(nri::nriEnumerateAdapters(adapters, adapterNum));

    nri::DeviceCreationDesc desc = {};
    desc.graphicsAPI = graphicsAPI;
    desc.adapterDesc = &adapters[std::min(m_AdapterIndex, adapterNum - 1)];
    desc.enableNRIValidation = m_DebugNRI;
    desc.enableGraphicsAPIValidation = m_DebugAPI;
    desc.enableVKSynchronizationValidation = VK_ENABLE_SYNCHRONIZATION_VALIDATION;
    desc.enableD3D11CommandBufferEmulation = D3D11_ENABLE_COMMAND_BUFFER_EMULATION;
    desc.disableD3D12EnhancedBarriers = D3D12_DISABLE_ENHANCED_BARRIERS;
    desc.vkBindingOffsets = VK_BINDING_OFFSETS;
    desc.allocationCallbacks = m_AllocationCallbacks;
    if (!(desc.adapterDesc->supportedGraphicsAPIs & graphicsAPI))
        exit(NRIF_SKIP);
    NRI_ABORT_ON_FAILURE(nri::nriCreateDevice(desc, m_Device));
    NRI_ABORT_ON_FAILURE(nri::nriGetInterface(*m_Device, NRI_INTERFACE(nri::CoreInterface), (nri::CoreInterface*)&NRI));
    NRI_ABORT_ON_FAILURE(nri::nriGetInterface(*m_Device, NRI_INTERFACE(nri::HelperInterface), (nri::HelperInterface*)&NRI));
    NRI_ABORT_ON_FAILURE(nri::nriGetInterface(*m_Device, NRI_INTERFACE(nri::SwapChainInterface), (nri::SwapChainInterface*)&NRI));
    NRI_ABORT_ON_FAILURE(nri::nriGetInterface(*m_Device, NRI_INTERFACE(nri::StreamerInterface), (nri::StreamerInterface*)&NRI));
    m_IsWgpu = graphicsAPI == nri::GraphicsAPI::WGPU;
    const nri::DeviceDesc& device = NRI.GetDeviceDesc(*m_Device);
#if defined(_WIN32)
    m_LatencyClockSupported = true;
#else
    m_LatencyClockSupported = device.features.calibratedTimestamps;
#endif
    m_WaitSupported = device.features.waitableSwapChain;
    m_LowLatencySupported = device.features.lowLatency;
    m_TimingSupported = device.features.presentTiming;
    m_LatestReadySupported = device.features.latestReadySwapChain;

    if (m_LowLatencySupported)
        NRI_ABORT_ON_FAILURE(nri::nriGetInterface(*m_Device, NRI_INTERFACE(nri::LowLatencyInterface), (nri::LowLatencyInterface*)&NRI));

    const PacingPolicy& policy = PACING_POLICIES[(size_t)m_Requested.mode];
    if ((policy.waitPresent && !m_WaitSupported) || (policy.driverSleep && !m_LowLatencySupported) || !SupportsPresentation(m_Requested.presentation, m_IsWgpu, m_LatestReadySupported)) {
        printf("SKIP FramePacing: requested pacing or presentation feature is unavailable\n");
        exit(NRIF_SKIP);
    }
    NRI_ABORT_ON_FAILURE(NRI.GetQueue(*m_Device, nri::QueueType::GRAPHICS, 0, m_Queue));
    NRI_ABORT_ON_FAILURE(NRI.CreateFence(*m_Device, {}, m_FrameFence));

    for (PacingFrame& frame : m_Frames) {
        NRI_ABORT_ON_FAILURE(NRI.CreateCommandAllocator(*m_Queue, frame.allocator));
        NRI_ABORT_ON_FAILURE(NRI.CreateCommandBuffer(*frame.allocator, frame.commands));
    }

    nri::StreamerDesc streamer = {};
    streamer.dynamicBufferMemoryLocation = nri::MemoryLocation::HOST_UPLOAD;
    streamer.dynamicBufferDesc = {0, 0, nri::BufferUsageBits::VERTEX | nri::BufferUsageBits::INDEX};
    streamer.constantBufferMemoryLocation = nri::MemoryLocation::HOST_UPLOAD;
    streamer.queuedFrameNum = PACING_FRAME_NUM;
    streamer.hostDataCapacity = IMGUI_HOST_DATA_CAPACITY;
    NRI_ABORT_ON_FAILURE(NRI.CreateStreamer(*m_Device, streamer, m_Streamer));

    if (!InitImgui(*m_Device))
        return false;
    ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_NoMouseCursorChange;
#if defined(_WIN32)
    LARGE_INTEGER frequency = {};
    QueryPerformanceFrequency(&frequency);
    m_CpuTicksPerSecond = (double)frequency.QuadPart;
    m_CpuTimer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_MODIFY_STATE | SYNCHRONIZE);
#endif
    ApplyConfig();

    return !m_Failed;
}

void Sample::DestroySwapChain() {
    if (m_LowLatencyActive) {
        nri::LatencySleepMode disabled = {};
        NRI.SetLatencySleepMode(*m_SwapChain, disabled);
    }
    m_LowLatencyActive = false;

    for (SwapChainTexture& image : m_Images) {
        NRI.DestroyFence(image.releaseSemaphore);
        NRI.DestroyDescriptor(image.colorAttachment);
    }
    m_Images.clear();

    for (PacingFrame& frame : m_Frames) {
        if (frame.acquireSemaphore)
            NRI.DestroyFence(frame.acquireSemaphore);
        frame.acquireSemaphore = nullptr;
    }

    if (m_SwapChain)
        NRI.DestroySwapChain(m_SwapChain);
    m_SwapChain = nullptr;
    m_LastPresentId = 0;
    m_LastRefreshPoll = 0;
    m_RefreshInfo = {};
    m_RefreshInfoResult = nri::Result::UNSUPPORTED;
}

bool Sample::CreateSwapChain() {
    const PacingPolicy& policy = PACING_POLICIES[(size_t)m_Active.mode];
    nri::SwapChainDesc desc = {};
    desc.window = GetWindow();
    desc.queue = m_Queue;
    desc.width = (nri::Dim_t)GetOutputResolution().x;
    desc.height = (nri::Dim_t)GetOutputResolution().y;
    desc.textureNum = PACING_FRAME_NUM + 1;
    desc.queuedFrameNum = (uint8_t)m_Active.queueDepth;
    desc.format = nri::SwapChainFormat::BT709_G22_8BIT;
    if (m_Active.presentation == Presentation::TEARING)
        desc.flags = nri::SwapChainBits::ALLOW_TEARING;
    else if (m_Active.presentation == Presentation::VSYNC)
        desc.flags = nri::SwapChainBits::VSYNC;
    else if (m_Active.presentation == Presentation::ADAPTIVE)
        desc.flags = nri::SwapChainBits::VSYNC | nri::SwapChainBits::ALLOW_TEARING;
    else if (m_Active.presentation == Presentation::LATEST_READY)
        desc.flags = nri::SwapChainBits::VSYNC | nri::SwapChainBits::LATEST_READY;
    if (policy.waitPresent)
        desc.flags |= nri::SwapChainBits::WAITABLE;
    if (policy.driverSleep)
        desc.flags |= nri::SwapChainBits::ALLOW_LOW_LATENCY;
    if (m_Active.displayTiming && m_TimingSupported)
        desc.flags |= nri::SwapChainBits::PRESENT_TIMING;

    nri::Result result = NRI.CreateSwapChain(*m_Device, desc, m_SwapChain);
    if (result != nri::Result::SUCCESS) {
        PacingUnavailable("CreateSwapChain", result);

        return false;
    }

    uint32_t num = 0;
    nri::Texture* const* textures = NRI.GetSwapChainTextures(*m_SwapChain, num);

    for (uint32_t i = 0; i < num; i++) {
        SwapChainTexture image = {};
        image.texture = textures[i];
        image.attachmentFormat = NRI.GetTextureDesc(*textures[i]).format;

        nri::TextureViewDesc view = {textures[i], nri::TextureView::COLOR_ATTACHMENT, image.attachmentFormat};
        NRI_ABORT_ON_FAILURE(NRI.CreateTextureView(view, image.colorAttachment));
        NRI_ABORT_ON_FAILURE(NRI.CreateFence(*m_Device, {nri::SWAPCHAIN_SEMAPHORE}, image.releaseSemaphore));
        m_Images.push_back(image);
    }

    for (PacingFrame& frame : m_Frames)
        NRI_ABORT_ON_FAILURE(NRI.CreateFence(*m_Device, {nri::SWAPCHAIN_SEMAPHORE}, frame.acquireSemaphore));
    m_LowLatencyActive = policy.driverSleep;
    m_TimingActive = m_Active.displayTiming && m_TimingSupported;

    return true;
}

void Sample::ResetMeasurements() {
    m_LastMeasurement = {};
    m_CpuHistory = {};
    m_GpuWaitHistory = {};
    m_PacerHistory = {};
    m_PresentHistory = {};
    m_DisplayHistory = {};
    m_LastDisplayTime = 0;
    m_LastReportedId = 0;
    m_LastReportTime = 0;
    m_LastSampleTime = 0;
    m_ReportNum = 0;
    m_ZeroTimeNum = 0;
    m_ReportGaps = 0;
    m_NextDeadline = 0;
    m_HybridGuardMs = 0.5;
    m_ReferenceStep = 0;
    m_ReferenceOffsetSeconds = 0;
    m_AlignMotionRequested = false;
    m_EpochTime = PacingNowMs();
    m_EpochStartFrame = m_SubmittedNum;
    m_Epoch++;
    ResetLatencyMeasurements();
}

void Sample::ResetLatencyMeasurements() {
    m_LatencyEpoch++;
    m_LatencyStartId = m_SubmittedNum;
    m_DisplayLatency = {};
    m_DriverLatency = {};
    m_DriverLatencyResult = nri::Result::SUCCESS;
}

uint64_t Sample::GetLatencyCpuTimestamp() {
#if defined(_WIN32)
    LARGE_INTEGER timestamp = {};
    QueryPerformanceCounter(&timestamp);

    return (uint64_t)timestamp.QuadPart;
#else
    uint64_t gpuTimestamp = 0;
    uint64_t cpuTimestamp = 0;
    NRI.GetCalibratedTimestamps(*m_Queue, gpuTimestamp, cpuTimestamp);

    return cpuTimestamp;
#endif
}

const PacingLatencyFrame* Sample::FindLatencyFrame(uint64_t presentId) const {
    const PacingLatencyFrame& frame = m_LatencyFrames[presentId % m_LatencyFrames.size()];
    return (frame.presentId == presentId && frame.epoch == m_LatencyEpoch) ? &frame : nullptr;
}

void Sample::RecordDisplayLatency(const nri::PresentTiming& timing) {
    if (!m_LatencyEnabled || !m_LatencyClockSupported || timing.presentId <= m_LatencyStartId)
        return;
    const PacingLatencyFrame* frame = FindLatencyFrame(timing.presentId);
    if (!frame) {
        m_DisplayLatency.unmatched++;

        return;
    }

    if (!frame->cpuUpdateTicks || !timing.displayTime || timing.displayTime < frame->cpuUpdateTicks) {
        m_DisplayLatency.invalid++;

        return;
    }

    const double milliseconds = double(timing.displayTime - frame->cpuUpdateTicks) * 1000.0 / m_CpuTicksPerSecond;
    AddLatencySample(m_DisplayLatency, milliseconds, timing.presentId);
}

void Sample::PollDriverLatency() {
    if (!m_LatencyEnabled || !m_LowLatencyActive || m_DriverLatencyResult != nri::Result::SUCCESS)
        return;
    nri::LatencyReport report = {};
    m_DriverLatencyResult = NRI.GetLatencyReport(*m_SwapChain, report);

    if (m_DriverLatencyResult != nri::Result::SUCCESS) {
        printf("LATENCY driver reports unavailable, result=%u\n", (uint32_t)m_DriverLatencyResult);

        return;
    }

    if (report.presentId <= m_LatencyStartId || report.presentId <= m_DriverLatency.lastReportId)
        return;

    if (!FindLatencyFrame(report.presentId)) {
        if (report.presentId != m_DriverLatency.lastSkippedId)
            m_DriverLatency.unmatched++;
        m_DriverLatency.lastSkippedId = report.presentId;

        return;
    }

    if (!report.simulationStartTimeUs || !report.gpuRenderEndTimeUs || report.gpuRenderEndTimeUs < report.simulationStartTimeUs) {
        if (report.presentId != m_DriverLatency.lastSkippedId)
            m_DriverLatency.invalid++;
        m_DriverLatency.lastSkippedId = report.presentId;

        return;
    }

    const double milliseconds = double(report.gpuRenderEndTimeUs - report.simulationStartTimeUs) / 1000.0;
    AddLatencySample(m_DriverLatency, milliseconds, report.presentId);
}

void Sample::DrawLatencyStatistics() {
    const float height = 40.0f;
    ImGui::Spacing();

    if (m_DisplayLatency.history.count) {
        const float maximum = std::max(10.0f, GetHistoryRange(m_DisplayLatency.history).maximum * 1.15f);
        PlotHistory("CPU update to reported display", m_DisplayLatency.history, maximum, height, 0, PACING_STEP_COLOR, true);
        PacingTooltip("Time from the CPU update, after pacing, to the display timestamp for the same frame. Excludes panel response.");
        ImGui::Text("Last %.2f ms | Last new report %.2f s ago", LastHistory(m_DisplayLatency.history), (PacingNowMs() - m_DisplayLatency.lastSampleTime) / 1000.0);

        if (!m_TimingActive)
            ImGui::TextUnformatted("Display reports have stopped.");
    } else {
        ImGui::SeparatorText("CPU update to reported display");

        const char* message = !m_LatencyClockSupported ? "CPU-to-display timing is unavailable on this device." : (!m_TimingActive ? "Display reports are off or unavailable. See \"STATISTICS\"." : "Waiting for matching display reports.");
        ImGui::TextWrapped("%s", message);
    }
    ImGui::TextDisabled("Matched %llu | Skipped %llu reports", (unsigned long long)m_DisplayLatency.samples, (unsigned long long)(m_DisplayLatency.unmatched + m_DisplayLatency.invalid));
    PacingTooltip("Only frames with a matching ID and valid timestamps are included. Skipped reports are not dropped frames.");
    ImGui::Spacing();

    if (m_DriverLatency.history.count) {
        const float maximum = std::max(10.0f, GetHistoryRange(m_DriverLatency.history).maximum * 1.15f);
        PlotHistory("Driver: CPU update to GPU done", m_DriverLatency.history, maximum, height, 0, IM_COL32(192, 150, 255, 255), true);
        PacingTooltip("Driver-reported time from the simulation-start marker to GPU completion. Display time is not included.");
        ImGui::Text("Last %.2f ms | Last new report %.2f s ago", LastHistory(m_DriverLatency.history), (PacingNowMs() - m_DriverLatency.lastSampleTime) / 1000.0);

        if (m_DriverLatencyResult != nri::Result::SUCCESS)
            ImGui::TextUnformatted("Driver reports have stopped.");
    } else {
        ImGui::SeparatorText("Driver: CPU update to GPU done");

        const char* message = "Waiting for driver reports. Warm-up can take about 90 frames.";
        if (!m_LowLatencySupported || m_DriverLatencyResult != nri::Result::SUCCESS)
            message = "Driver reports are unavailable on this device or API.";
        else if (!m_LowLatencyActive)
            message = "Choose a driver pacing strategy to collect driver reports.";
        ImGui::TextWrapped("%s", message);
    }
    ImGui::TextDisabled("Matched %llu | Skipped %llu reports", (unsigned long long)m_DriverLatency.samples, (unsigned long long)(m_DriverLatency.unmatched + m_DriverLatency.invalid));
    PacingTooltip("Driver frame IDs must belong to the current run. Repeated reports are counted once.");
}

void Sample::ApplyConfig() {
    if (!m_Recreate && SameConfig(m_Requested, m_Active))
        return;
    const PacingPolicy& oldPolicy = PACING_POLICIES[(size_t)m_Active.mode];
    const PacingPolicy& newPolicy = PACING_POLICIES[(size_t)m_Requested.mode];
    const bool recreate = m_Recreate || m_Active.presentation != m_Requested.presentation || m_Active.queueDepth != m_Requested.queueDepth || m_Active.displayTiming != m_Requested.displayTiming || oldPolicy.waitPresent != newPolicy.waitPresent || oldPolicy.driverSleep != newPolicy.driverSleep;
    // An epoch begins with all old submissions retired, even for compatible policy changes
    NRI_ABORT_ON_FAILURE(NRI.DeviceWaitIdle(m_Device));

    if (recreate)
        DestroySwapChain();
    m_Active = m_Requested;
    m_Recreate = false;

    if (recreate && !CreateSwapChain())
        return;

    if (newPolicy.driverSleep) {
        nri::LatencySleepMode sleep = {};
        sleep.lowLatencyMode = newPolicy.lowLatency;
        sleep.lowLatencyBoost = newPolicy.boost;
        sleep.minIntervalUs = newPolicy.driverCap ? (uint32_t)std::ceil(1e6 / m_Active.targetFps) : 0;

        const nri::Result result = NRI.SetLatencySleepMode(*m_SwapChain, sleep);
        if (result != nri::Result::SUCCESS) {
            PacingUnavailable("SetLatencySleepMode", result);

            return;
        }
    }
    ResetMeasurements();
    printf("PACING epoch=%u mode=%s presentation=%u queue=%u target=%.2f images=%zu waitable=%u lowLatency=%u timing=%u cpuWorkMs=%.3f cpuJitterMs=%.3f gpuPasses=%u\n", m_Epoch, newPolicy.argument, (uint32_t)m_Active.presentation, m_Active.queueDepth, m_Active.targetFps, m_Images.size(), newPolicy.waitPresent, newPolicy.driverSleep, m_TimingActive, m_Active.cpuWorkMs, m_Active.cpuJitterMs, m_Active.gpuPasses);
}

void Sample::PacingUnavailable(const char* operation, nri::Result result) {
    char status[192] = {};
    snprintf(status, sizeof(status), "%s returned %u; requested pacing could not be applied.", operation, (uint32_t)result);
    m_Status = status;
    printf("%s\n", status);

    if (result == nri::Result::UNSUPPORTED) {
        const PacingPolicy& policy = PACING_POLICIES[(size_t)m_Active.mode];
        m_UnsupportedRequest = true;
        // Falling back is bounded: it must actually remove an optional pacing feature
        if (!policy.waitPresent && !policy.driverSleep) {
            m_Failed = true;

            return;
        }

        if (policy.waitPresent)
            m_WaitSupported = false;

        if (policy.driverSleep)
            m_LowLatencySupported = false;
        m_Requested.mode = PacingMode::QUEUE;
        m_Recreate = true;
    } else
        m_Failed = true;
}

bool Sample::AppShouldClose() {
    return m_Failed || m_CycleComplete;
}

// Pacing occurs before the framework polls input, followed by simulation and rendering
void Sample::LatencySleep(uint32_t) {
    // The framework can discard a prepared frame when focus changes during event polling.
    // A low-latency sleep must not be issued twice between presents on the same swap chain
    if (m_FramePrepared && m_LowLatencyActive)
        m_Recreate = true;
    m_FramePrepared = false;
    m_Current = {};

    if (!m_AlwaysActive && (!glfwGetWindowAttrib(m_Window, GLFW_FOCUSED) || glfwGetWindowAttrib(m_Window, GLFW_ICONIFIED))) {
        m_Inactive = true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));

        return;
    }

    if (m_Inactive) {
        m_Inactive = false;
        m_NextDeadline = 0;
        m_LastSampleTime = 0;
    }

    if (m_AutoCycle && m_SubmittedNum - m_EpochStartFrame >= m_CycleFrames)
        AdvanceMode();

    if (m_CycleComplete || m_Failed)
        return;
    ApplyConfig();

    if (m_Recreate || m_Failed || !m_SwapChain)
        return;

    if (m_QueryRefreshInfo && PacingNowMs() - m_LastRefreshPoll >= 1000.0) {
        m_LastRefreshPoll = PacingNowMs();
        nri::DisplayRefreshInfo info = {};
        const nri::Result result = NRI.GetDisplayRefreshInfo(*m_SwapChain, info);
        if (result != m_RefreshInfoResult || info.variableRefreshSupport != m_RefreshInfo.variableRefreshSupport || info.refreshMode != m_RefreshInfo.refreshMode || info.minRefreshRate != m_RefreshInfo.minRefreshRate || info.maxRefreshRate != m_RefreshInfo.maxRefreshRate || info.nominalRefreshRate != m_RefreshInfo.nominalRefreshRate)
            printf("REFRESH result=%u support=%u mode=%u minHz=%.3f maxHz=%.3f nominalHz=%.3f\n", (uint32_t)result, (uint32_t)info.variableRefreshSupport, (uint32_t)info.refreshMode, info.minRefreshRate, info.maxRefreshRate, info.nominalRefreshRate);
        m_RefreshInfo = info;
        m_RefreshInfoResult = result;
    }

    if (m_ResetRequested) {
        ResetMeasurements();
        m_ResetRequested = false;
    }
    m_Current.start = PacingNowMs();

    PacingFrame& frame = m_Frames[m_SubmittedNum % PACING_FRAME_NUM];
    const uint64_t queueTail = m_SubmittedNum >= m_Active.queueDepth ? m_SubmittedNum + 1 - m_Active.queueDepth : 0;
    // The per-slot fence also protects its acquire semaphore, independently of image count
    NRI.Wait(*m_FrameFence, std::max(queueTail, frame.fenceValue));
    m_Current.gpuWait = PacingNowMs() - m_Current.start;
    NRI.ResetCommandAllocator(*frame.allocator);
    PollPresentTimings();
    PollDriverLatency();

    const PacingPolicy& policy = PACING_POLICIES[(size_t)m_Active.mode];
    if (policy.waitPresent && m_LastPresentId) {
        const double begin = PacingNowMs();
        const nri::Result result = NRI.WaitForPresent(*m_SwapChain, m_LastPresentId);
        m_Current.presentWait = PacingNowMs() - begin;

        if (result != nri::Result::SUCCESS) {
            if (result == nri::Result::OUT_OF_DATE)
                m_Recreate = true;
            else
                PacingUnavailable("WaitForPresent", result);

            return;
        }
    }

    if (policy.cpuLimiter != CpuLimiter::NONE) {
        const double begin = PacingNowMs();
        const double period = 1000.0 / m_Active.targetFps;
        // Decay even when no sleep occurs; a scheduling spike must not cause
        // permanent full-frame yielding in hybrid mode
        m_HybridGuardMs = std::clamp(m_HybridGuardMs * 0.98, 0.25, std::max(0.25, std::min(2.0, period * 0.5)));

        if (m_NextDeadline == 0 || begin > m_NextDeadline)
            m_NextDeadline = begin;
        WaitForCpuDeadline(m_NextDeadline, policy.cpuLimiter, m_CpuTimer, m_HybridGuardMs);

        const double now = PacingNowMs();
        m_Current.limiterWait = now - begin;
        // Rebase after a substantial miss instead of producing a burst of catch-up frames
        m_NextDeadline = (now - m_NextDeadline > period * 0.25) ? now + period : m_NextDeadline + period;
    }

    const uint64_t presentId = m_SubmittedNum + 1;
    if (m_LowLatencyActive) {
        const double begin = PacingNowMs();
        nri::Result result = NRI.LatencySleep(*m_SwapChain, presentId);
        m_Current.driverWait = PacingNowMs() - begin;

        if (result != nri::Result::SUCCESS) {
            PacingUnavailable("LatencySleep", result);

            return;
        }
        NRI_ABORT_ON_FAILURE(NRI.SetLatencyMarker(*m_SwapChain, presentId, nri::LatencyMarker::SIMULATION_START));
        NRI_ABORT_ON_FAILURE(NRI.SetLatencyMarker(*m_SwapChain, presentId, nri::LatencyMarker::INPUT_SAMPLE));
    }
    m_Current.simulation = PacingNowMs();
    if (m_LatencyEnabled) {
        m_Current.latencyEpoch = m_LatencyEpoch;
        if (m_TimingActive && m_LatencyClockSupported)
            m_Current.cpuUpdateTicks = GetLatencyCpuTimestamp();
    }

    if (m_ReferenceStep == 0)
        m_EpochTime = m_Current.simulation;
    m_FramePrepared = true;
}

void Sample::AdvanceMode() {
    m_CycledModes |= 1u << (uint32_t)m_Active.mode;
    m_CycleCount++;
    uint32_t next = (uint32_t)m_Active.mode;
    bool found = false;
    for (uint32_t attempt = 0; attempt < (uint32_t)PacingMode::NUM; attempt++) {
        next = (next + 1) % (uint32_t)PacingMode::NUM;
        const PacingPolicy& policy = PACING_POLICIES[next];
        if (!(m_CycledModes & (1u << next)) && (!policy.waitPresent || m_WaitSupported) && (!policy.driverSleep || m_LowLatencySupported)) {
            found = true;
            break;
        }
    }

    if (!found) {
        m_CycleComplete = true;

        return;
    }
    m_Requested.mode = (PacingMode)next;
    m_Requested.queueDepth = 1 + m_CycleCount % PACING_FRAME_NUM;

    if (m_CyclePresentation) {
        uint32_t nextPresentation = (uint32_t)m_Active.presentation;
        do {
            nextPresentation = (nextPresentation + 1) % (uint32_t)Presentation::NUM;
        } while (!SupportsPresentation((Presentation)nextPresentation, m_IsWgpu, m_LatestReadySupported));
        m_Requested.presentation = (Presentation)nextPresentation;
    }
}

void Sample::PollPresentTimings() {
    if (!m_TimingActive)
        return;

    for (uint32_t batch = 0; batch < 2; batch++) {
        nri::PresentTiming timings[64] = {};
        uint32_t count = helper::GetCountOf(timings);
        const nri::Result result = NRI.GetPresentTimings(*m_SwapChain, timings, count);
        if (result != nri::Result::SUCCESS) {
            m_TimingActive = false;
            m_Status = "Display timing unavailable for this surface; CPU pacing remains available.";
            printf("TIMING unavailable result=%u\n", (uint32_t)result);

            return;
        }

        if (count == 0)
            break;

        for (uint32_t i = 0; i < count; i++) {
            const nri::PresentTiming& timing = timings[i];
            // Old-epoch reports may still arrive after a compatible policy change
            if (timing.presentId <= m_EpochStartFrame || timing.presentId <= m_LastReportedId)
                continue;

            if (m_LastReportedId && timing.presentId > m_LastReportedId + 1)
                m_ReportGaps += timing.presentId - m_LastReportedId - 1;
            m_LastReportedId = timing.presentId;
            m_ReportNum++;
            RecordDisplayLatency(timing);
            m_LastReportTime = PacingNowMs();

            if (timing.displayTime == 0) {
                m_ZeroTimeNum++;
                continue;
            }

            if (m_LastDisplayTime && timing.displayTime > m_LastDisplayTime)
                PushHistory(m_DisplayHistory, double(timing.displayTime - m_LastDisplayTime) * 1000.0 / m_CpuTicksPerSecond);
            m_LastDisplayTime = timing.displayTime;
        }
    }
}

void Sample::PrepareFrame(uint32_t) {
    if (m_Recreate || m_Failed || !m_SwapChain || !m_FramePrepared)
        return;
    const double workMs = m_Active.cpuWorkMs + ((m_SubmittedNum & 1) ? m_Active.cpuJitterMs : 0.0f);
    const double workEnd = PacingNowMs() + workMs;
    while (PacingNowMs() < workEnd)
        std::this_thread::yield();

    if (m_LowLatencyActive)
        NRI_ABORT_ON_FAILURE(NRI.SetLatencyMarker(*m_SwapChain, m_SubmittedNum + 1, nri::LatencyMarker::SIMULATION_END));
    ImGui::NewFrame();
    ImGui::PushStyleColor(ImGuiCol_TextDisabled, ImVec4(0.65f, 0.70f, 0.77f, 1.0f));
    DrawAnimation();
    DrawControls();
    DrawStatistics();
    ImGui::PopStyleColor();
    ImGui::Render();
}

void Sample::DrawControls() {
    const ImVec2 output = ImGui::GetIO().DisplaySize;
    ImGui::SetNextWindowPos(ImVec2(20.0f, 20.0f), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(std::max(1.0f, std::min(PACING_CONTROLS_WIDTH, output.x - 40.0f)), std::max(1.0f, output.y - 40.0f)), ImGuiCond_Always);
    ImGui::Begin("Frame pacing", nullptr, ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove);
    ImGui::TextWrapped("Compare pacing methods under different CPU and GPU loads.");

    if (!HasFullPacingView(output))
        ImGui::TextWrapped("Use a 1920 x 1080 or larger window to see the motion and timing graphs.");
    ImGui::SeparatorText("PACING");
    ImGui::SetNextItemWidth(-1.0f);

    if (ImGui::BeginCombo("##pacing", PACING_POLICIES[(size_t)m_Requested.mode].name)) {
        for (uint32_t i = 0; i < (uint32_t)PacingMode::NUM; i++) {
            const PacingPolicy& policy = PACING_POLICIES[i];
            const bool supported = (!policy.waitPresent || m_WaitSupported) && (!policy.driverSleep || m_LowLatencySupported);
            ImGui::BeginDisabled(!supported);

            if (ImGui::Selectable(policy.name, m_Requested.mode == (PacingMode)i))
                m_Requested.mode = (PacingMode)i;
            ImGui::EndDisabled();
            PacingTooltip(supported ? policy.description : (policy.waitPresent ? "Presentation waits are unavailable on this device/backend." : "Driver-controlled pacing is unavailable on this device/backend."));
        }
        ImGui::EndCombo();
    }

    const PacingPolicy& selected = PACING_POLICIES[(size_t)m_Requested.mode];
    char policyHelp[640] = {};
    snprintf(policyHelp, sizeof(policyHelp), "%s\nBenefit: %s\nTradeoff: %s", selected.description, selected.benefit, selected.tradeoff);
    PacingTooltip(policyHelp);
    ImGui::TextWrapped("%s", selected.description);
    PacingTooltip(policyHelp);
    ImGui::Spacing();
    ImGui::TextUnformatted(HasFpsCap(selected) ? "FPS cap / motion reference" : "Motion reference FPS");
    ImGui::SetNextItemWidth(-1.0f);
    ImGui::SliderFloat("##rate", &m_Requested.targetFps, 10.0f, 1000.0f, "%.1f FPS", ImGuiSliderFlags_NoInput | ImGuiSliderFlags_Logarithmic);
    PacingTooltip(HasFpsCap(selected) ? "Set the FPS limit and the lower bar's reference FPS." : "Set the lower bar's reference FPS. This strategy does not request an FPS limit.");

    const float fpsButtonHeight = ImGui::GetFrameHeight() + 4.0f;
    if (ImGui::Button("30 FPS", ImVec2(0.0f, fpsButtonHeight)))
        m_Requested.targetFps = 30.0f;
    PacingTooltip("Use a 30 FPS reference and cap, if the strategy has one.");
    ImGui::SameLine();

    if (ImGui::Button("60 FPS", ImVec2(0.0f, fpsButtonHeight)))
        m_Requested.targetFps = 60.0f;
    PacingTooltip("Use a 60 FPS reference and cap, if the strategy has one.");
    ImGui::SameLine();

    if (ImGui::Button("120 FPS", ImVec2(0.0f, fpsButtonHeight)))
        m_Requested.targetFps = 120.0f;
    PacingTooltip("Use a 120 FPS reference and cap, if the strategy has one.");
    ImGui::SameLine();

    if (ImGui::Button("240 FPS", ImVec2(0.0f, fpsButtonHeight)))
        m_Requested.targetFps = 240.0f;
    PacingTooltip("Use a 240 FPS reference and cap, if the strategy has one.");
    ImGui::SeparatorText("WORKLOAD");
    PacingTooltip("Change the load without changing pacing or FPS. CPU loads use the FPS setting when clicked.");

    bool matched = false;
    for (uint32_t i = 0; i < helper::GetCountOf(PACING_WORKLOADS); i++) {
        const PacingWorkload& workload = PACING_WORKLOADS[i];
        const bool active = MatchesWorkload(m_Requested, workload);
        matched |= active;

        if (i % 3)
            ImGui::SameLine();

        if (active)
            ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));

        if (ImGui::Button(workload.name)) {
            ApplyWorkload(m_Requested, workload);

            if (SameConfig(m_Requested, m_Active))
                m_ResetRequested = true;
        }

        if (active)
            ImGui::PopStyleColor();
        PacingTooltip(workload.tooltip);
    }

    if (!matched)
        ImGui::TextDisabled("Custom load");
    ImGui::Text("CPU %.2f ms / +%.2f every other frame", m_Requested.cpuWorkMs, m_Requested.cpuJitterMs);
    PacingTooltip("Time spent preparing each frame, plus extra work every other frame.");
    ImGui::Text("GPU %u clear passes", m_Requested.gpuPasses);
    PacingTooltip("How many extra times the GPU clears the image each frame.");

    const bool customize = ImGui::CollapsingHeader("Custom workload and motion");
    PacingTooltip("Adjust the load by hand or change the bars' speed.");

    if (customize) {
        ImGui::SetNextItemWidth(120.0f);
        ImGui::SliderFloat("CPU work (ms)", &m_Requested.cpuWorkMs, 0.0f, 30.0f, "%.2f", ImGuiSliderFlags_NoInput);
        PacingTooltip("Spend this much extra CPU time on every frame.");
        ImGui::SetNextItemWidth(120.0f);
        ImGui::SliderFloat("Extra CPU every other frame", &m_Requested.cpuJitterMs, 0.0f, 30.0f, "%.2f ms", ImGuiSliderFlags_NoInput);
        PacingTooltip("Spend this much extra CPU time on every other frame.");

        int passes = (int)m_Requested.gpuPasses;
        ImGui::SetNextItemWidth(120.0f);

        if (ImGui::SliderInt("GPU clear passes", &passes, 0, 256))
            m_Requested.gpuPasses = (uint32_t)passes;
        PacingTooltip("Clear the image this many extra times per frame. Cost varies by GPU and API.");
        ImGui::SetNextItemWidth(120.0f);

        if (ImGui::SliderFloat("Motion speed (pixels/sec)", &m_Speed, 40.0f, 900.0f, "%.0f", ImGuiSliderFlags_NoInput))
            m_ResetRequested = true;
        PacingTooltip("Set the bars' speed. The lower bar assumes the chosen reference FPS.");
    }
    ImGui::SeparatorText("PRESENTATION");
    ImGui::SetNextItemWidth(-1.0f);

    if (ImGui::BeginCombo("##presentation", PRESENTATION_NAMES[(size_t)m_Requested.presentation])) {
        for (uint32_t i = 0; i < (uint32_t)Presentation::NUM; i++) {
            const bool supported = SupportsPresentation((Presentation)i, m_IsWgpu, m_LatestReadySupported);
            ImGui::BeginDisabled(!supported);

            if (ImGui::Selectable(PRESENTATION_NAMES[i], m_Requested.presentation == (Presentation)i))
                m_Requested.presentation = (Presentation)i;
            ImGui::EndDisabled();
            PacingTooltip(supported ? PRESENTATION_DESCRIPTIONS[i] : "Unavailable on this device/backend.");
        }
        ImGui::EndCombo();
    }
    PacingTooltip(PRESENTATION_DESCRIPTIONS[(size_t)m_Requested.presentation]);

    int depth = (int)m_Requested.queueDepth;
    ImGui::SetNextItemWidth(120.0f);

    if (ImGui::SliderInt("Max queued GPU frames", &depth, 1, PACING_FRAME_NUM))
        m_Requested.queueDepth = (uint32_t)depth;
    PacingTooltip(m_IsWgpu ? "Limit GPU work queued by the app. WebGPU controls surface buffering separately." : "Limit GPU frames in flight. More buffering allows the CPU to run further ahead.");
    ImGui::SeparatorText("STATISTICS");
    ImGui::BeginDisabled(!m_TimingSupported);
    ImGui::Checkbox("Collect display timestamps", &m_Requested.displayTiming);
    ImGui::EndDisabled();
    PacingTooltip(m_TimingSupported ? "Collect reports for the display-spacing graph." : "Display timing reports are unavailable on this device or API.");

    if (ImGui::Checkbox("Latency stats", &m_LatencyEnabled))
        ResetLatencyMeasurements();
    PacingTooltip("Show latency below the pacing graphs. Extra queries can affect timing.");

    const bool details = ImGui::CollapsingHeader("Run details");
    PacingTooltip("Show current settings, frame counts and the CSV file path.");

    if (details) {
        ImGui::TextWrapped("Active strategy: %s", PACING_POLICIES[(size_t)m_Active.mode].name);
        PacingTooltip("The strategy in use now. Changes take effect on the next frame.");
        ImGui::Text("Reference: %.2f FPS / %.3f ms", m_Active.targetFps, 1000.0f / m_Active.targetFps);
        PacingTooltip("The chosen FPS and the time allowed for one frame.");
        ImGui::Text("Run: %u   Submitted frames: %llu", m_Epoch, (unsigned long long)m_SubmittedNum);
        PacingTooltip("A new run starts when settings change or you restart the comparison.");
        ImGui::Text("Window: %s", glfwGetWindowAttrib(m_Window, GLFW_FOCUSED) ? "focused" : "background");
        PacingTooltip("Background windows can use a different presentation path.");

        if (m_NotReadyNum) {
            ImGui::Text("Surface retries: %llu", (unsigned long long)m_NotReadyNum);
            PacingTooltip("Image acquisition was temporarily unavailable; no frame was submitted on those attempts.");
        }
        ImGui::SeparatorText("Timing reports");
        ImGui::Text("Reports: %llu", (unsigned long long)m_ReportNum);
        PacingTooltip("Display timing reports received during this run.");
        ImGui::Text("No timestamp: %llu", (unsigned long long)m_ZeroTimeNum);
        PacingTooltip("Reports that did not include a display timestamp.");
        ImGui::Text("Missing IDs: %llu", (unsigned long long)m_ReportGaps);
        PacingTooltip("Gaps in reported frame IDs. These are not a dropped-frame count.");

        if (m_LastReportTime) {
            ImGui::Text("Last report: %.2f s ago", (PacingNowMs() - m_LastReportTime) / 1000.0);
            PacingTooltip("How long since the last display report arrived.");
        }

        if (!m_CsvPath.empty()) {
            ImGui::TextWrapped("CSV at exit: %s (latest 8192 frames)", m_CsvPath.c_str());
            PacingTooltip("Write recent CPU timings and settings to this file on exit.");
        }
    }
    ImGui::Spacing();

    if (ImGui::Button("Align graph"))
        m_AlignMotionRequested = true;
    PacingTooltip("Line up the two moving bars. Keep all timing and latency history.");
    ImGui::SameLine();

    if (ImGui::Button("Restart motion and graphs"))
        m_ResetRequested = true;
    PacingTooltip("Reset both motion clocks and timing history; keep current settings.");

    if (!SameConfig(m_Active, m_Requested))
        ImGui::TextWrapped("Applying settings for the next frame...");

    if (!m_Status.empty()) {
        ImGui::Separator();
        ImGui::TextWrapped("%s", m_Status.c_str());

        if (ImGui::SmallButton("Dismiss"))
            m_Status.clear();
        PacingTooltip("Hide this message.");
    }
    ImGui::Spacing();

    const bool display = ImGui::CollapsingHeader("Display information");
    PacingTooltip("Reported refresh rate and VRR support.");

    if (display) {
        DrawDisplayRefreshRate(m_RefreshInfo, m_RefreshInfoResult, m_QueryRefreshInfo);

        if (m_QueryRefreshInfo && m_RefreshInfoResult == nri::Result::SUCCESS) {
            const char* support[] = {"unknown", "unsupported", "supported"};
            const char* modes[] = {"unknown", "fixed", "variable"};
            ImGui::Text("VRR support: %s", support[(size_t)m_RefreshInfo.variableRefreshSupport]);
            PacingTooltip("Whether variable refresh is supported. It may still be turned off.");
            ImGui::Text("Refresh mode: %s", modes[(size_t)m_RefreshInfo.refreshMode]);
            PacingTooltip("Whether refresh is fixed or variable. The API may not report this.");
        }
    }
    ImGui::End();
}

void Sample::DrawAnimation() {
    const ImVec2 output = ImGui::GetIO().DisplaySize;
    if (!HasFullPacingView(output))
        return;
    const float left = PACING_CONTENT_LEFT;
    const float right = output.x - 30.0f;
    const float width = right - left;
    ImDrawList* draw = ImGui::GetBackgroundDrawList();
    const double wallSeconds = std::max(0.0, m_Current.simulation - m_EpochTime) / 1000.0;
    const double referenceSeconds = double(m_ReferenceStep) / m_Active.targetFps;
    if (m_AlignMotionRequested) {
        m_ReferenceOffsetSeconds = wallSeconds - referenceSeconds;
        m_AlignMotionRequested = false;
    }

    const char* labels[] = {"REAL TIME  /  position follows elapsed time", "FIXED STEP  /  same distance per rendered frame"};
    const ImU32 colors[] = {PACING_REAL_COLOR, PACING_STEP_COLOR};
    const double times[] = {wallSeconds, referenceSeconds + m_ReferenceOffsetSeconds};
    draw->AddText(ImVec2(left, 22.0f), IM_COL32(235, 239, 245, 255), "Two ways to move the same bar");
    draw->AddText(ImVec2(left, 46.0f), IM_COL32(174, 186, 202, 255), "Watch the motion, then use the graphs to explain uneven steps.");

    for (uint32_t lane = 0; lane < 2; lane++) {
        const float y = PACING_ANIMATION_TOP + lane * (PACING_LANE_HEIGHT + PACING_LANE_GAP);
        draw->AddText(ImVec2(left, y - 24.0f), colors[lane], labels[lane]);
        draw->AddRectFilled(ImVec2(left, y), ImVec2(right, y + PACING_LANE_HEIGHT), IM_COL32(21, 28, 39, 255), 6.0f);

        for (uint32_t tick = 1; tick < 16; tick++) {
            const float x = left + width * float(tick) / 16.0f;
            draw->AddLine(ImVec2(x, y + 10.0f), ImVec2(x, y + PACING_LANE_HEIGHT - 10.0f), IM_COL32(43, 54, 69, 255));
        }

        const float phase = (float)fmod(times[lane] * m_Speed, double(width));
        draw->PushClipRect(ImVec2(left, y), ImVec2(right, y + PACING_LANE_HEIGHT), true);

        for (int copy = -1; copy <= 0; copy++) {
            const float x = left + phase + copy * width;
            draw->AddRectFilled(ImVec2(x, y + 12.0f), ImVec2(x + 36.0f, y + PACING_LANE_HEIGHT - 12.0f), colors[lane], 4.0f);
            draw->AddLine(ImVec2(x + 18.0f, y + 12.0f), ImVec2(x + 18.0f, y + PACING_LANE_HEIGHT - 12.0f), IM_COL32(245, 250, 255, 220), 2.0f);
        }
        draw->PopClipRect();

        if (ImGui::IsMouseHoveringRect(ImVec2(left, y), ImVec2(right, y + PACING_LANE_HEIGHT), false))
            ShowPacingTooltip(lane ? "Fixed distance per rendered frame. Faster or slower rendering changes its apparent speed." : "Position follows elapsed CPU time. Uneven frame updates produce uneven position steps.");
    }

    char note[256] = {};
    snprintf(note, sizeof(note), "Reference: %.1f FPS  |  Fixed step: %.2f pixels per rendered frame\nAt that rate both bars have the same average speed. Both are redrawn per frame and loop at the edges.", m_Active.targetFps, m_Speed / m_Active.targetFps);

    const float noteY = PACING_ANIMATION_TOP + 2.0f * PACING_LANE_HEIGHT + PACING_LANE_GAP + 12.0f;
    draw->AddText(nullptr, 0.0f, ImVec2(left, noteY), IM_COL32(174, 186, 202, 255), note, nullptr, width);
}

void Sample::DrawStatistics() {
    const ImVec2 output = ImGui::GetIO().DisplaySize;
    if (!HasFullPacingView(output))
        return;
    ImGui::SetNextWindowPos(ImVec2(PACING_CONTENT_LEFT, PACING_STATISTICS_TOP), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(output.x - PACING_CONTENT_LEFT - 30.0f, output.y - PACING_STATISTICS_TOP - 20.0f), ImGuiCond_Always);
    ImGui::Begin("Frame timing", nullptr, ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize);
    DrawPacingStatistics();

    if (m_LatencyEnabled) {
        ImGui::Spacing();
        ImGui::SeparatorText("Latency");
        PacingTooltip("App timings exclude input and panel response. Display and driver reports can cover different frames. The 95th percentile includes 95% of recent samples.");
        DrawLatencyStatistics();
    }
    ImGui::End();
}

void Sample::DrawPacingStatistics() {
    const ImVec2 output = ImGui::GetIO().DisplaySize;
    const float reference = 1000.0f / m_Active.targetFps;
    const float maximum = std::max(25.0f, reference * 2.5f);
    const PacingRange cpu = GetHistoryRange(m_CpuHistory);
    if (cpu.average > 0) {
        const double fps = 1000.0 / cpu.average;
        ImGui::Text("CPU updates: %.1f FPS  |  Fixed-step speed: %.2fx real-time speed (recent average)", fps, fps / m_Active.targetFps);
        PacingTooltip("Average CPU update rate. The speed ratio compares the fixed-step bar with real-time motion.");
    } else
        ImGui::TextUnformatted("Waiting for CPU frame samples...");
    ImGui::Text("Dashed line: %.2f ms %s  |  Graph scale: 0 - %.1f ms", reference, HasFpsCap(PACING_POLICIES[(size_t)m_Active.mode]) ? "cap interval" : "motion reference", maximum);
    PacingTooltip("The dashed line marks one reference interval, not a measured screen refresh.");
    ImGui::TextDisabled("Newest samples are on the right. Red marks exceed the scale. CPU and display graphs use separate samples.");

    const float height = std::clamp((output.y - PACING_STATISTICS_TOP - 240.0f) / 4.0f, 28.0f, 64.0f);
    ImGui::Spacing();
    PlotHistory("CPU frame spacing", m_CpuHistory, maximum, height, reference, PACING_REAL_COLOR);
    PacingTooltip("Time between CPU frame updates. Spikes mean a late update, not necessarily a late screen refresh.");
    ImGui::Spacing();
    PlotHistory("Extra pacing wait", m_PacerHistory, maximum, height, 0, IM_COL32(110, 177, 255, 255));
    PacingTooltip("Time spent waiting to pace frames. Larger waits are normal when limiting FPS.");
    ImGui::TextDisabled("Last: presentation %.2f + CPU cap %.2f + driver %.2f ms  |  CPU waiting for GPU %.2f ms", m_LastMeasurement.presentWait, m_LastMeasurement.limiterWait, m_LastMeasurement.driverWait, LastHistory(m_GpuWaitHistory));
    PacingTooltip("The last frame's pacing waits. GPU resource waiting is separate from these waits.");
    ImGui::Spacing();
    PlotHistory("Time inside Present", m_PresentHistory, maximum, height, 0, IM_COL32(192, 150, 255, 255));
    PacingTooltip("CPU time inside the presentation call. A spike means the call took longer to return.");
    ImGui::Spacing();

    if (m_DisplayHistory.count) {
        PlotHistory("Reported display spacing", m_DisplayHistory, maximum, height, reference, PACING_STEP_COLOR);
        PacingTooltip("Time between reported screen updates. Missing reports can make a gap span several frames.");
        ImGui::TextDisabled("Spacing between reported timestamps; sparse reports may span several displayed frames.");
    } else {
        ImGui::SeparatorText("Display timestamps");

        const char* status = m_TimingActive ? "Waiting for usable display timestamps." : (m_Active.displayTiming ? "Unavailable on this device/display. CPU graphs remain useful." : "Collection is off. Enable it under \"STATISTICS\".");
        ImGui::TextWrapped("%s", status);
    }
}

void Sample::RenderFrame(uint32_t) {
    if (m_Recreate || m_Failed || !m_SwapChain || !m_FramePrepared)
        return;
    m_FramePrepared = false;
#if defined(_WIN32)
    if (m_Background && m_SubmittedNum == 0)
        SetWindowPos((HWND)GetWindow().windows.hwnd, HWND_BOTTOM, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
#endif
    PacingFrame& frame = m_Frames[m_SubmittedNum % PACING_FRAME_NUM];
    uint32_t imageIndex = 0;
    double begin = PacingNowMs();
    const nri::Result acquireResult = NRI.AcquireNextTexture(*m_SwapChain, *frame.acquireSemaphore, imageIndex);
    m_Current.acquire = PacingNowMs() - begin;

    if (acquireResult != nri::Result::SUCCESS) {
        if (acquireResult == nri::Result::NOT_READY) {
            // Occlusion/timeouts do not acquire an image. Keep all submission, streamer,
            // reference-clock and CSV state unchanged, and let the framework process events
            m_NotReadyNum++;
            std::this_thread::sleep_for(std::chrono::milliseconds(4));
        } else if (acquireResult == nri::Result::OUT_OF_DATE)
            m_Recreate = true;
        else
            PacingUnavailable("AcquireNextTexture", acquireResult);

        return;
    }

    const SwapChainTexture& image = m_Images[imageIndex];
    nri::CommandBuffer& commands = *frame.commands;
    NRI_ABORT_ON_FAILURE(NRI.BeginCommandBuffer(commands, nullptr));

    nri::TextureBarrierDesc textureBarrier = {};
    textureBarrier.texture = image.texture;
    textureBarrier.after = {nri::AccessBits::COLOR_ATTACHMENT, nri::Layout::COLOR_ATTACHMENT};

    nri::BarrierDesc barrier = {};
    barrier.textures = &textureBarrier;
    barrier.textureNum = 1;
    NRI.CmdBarrier(commands, barrier);

    const nri::ImguiRenderData ui = CmdCopyImguiData(commands, *m_Streamer);
    nri::AttachmentDesc attachment = {};
    attachment.descriptor = image.colorAttachment;
    attachment.loadOp = nri::LoadOp::CLEAR;
    attachment.clearValue.color.f = {0.028f, 0.039f, 0.058f, 1.0f};

    nri::RenderingDesc rendering = {};
    rendering.colors = &attachment;
    rendering.colorNum = 1;
    NRI.CmdBeginRendering(commands, rendering);

    const nri::Dim_t width = (nri::Dim_t)GetOutputResolution().x;
    const nri::Dim_t height = (nri::Dim_t)GetOutputResolution().y;
    const nri::Rect loadRects[2] = {{0, 0, (nri::Dim_t)(width / 2), height}, {(int16_t)(width / 2), 0, (nri::Dim_t)(width - width / 2), height}};
    nri::ClearAttachmentDesc clear = {};
    clear.planes = nri::PlaneBits::COLOR;

    for (uint32_t pass = 0; pass < m_Active.gpuPasses; pass++) {
        clear.value.color.f = {(pass & 1) ? 0.03f : 0.06f, 0.039f, 0.058f, 1.0f};
        NRI.CmdClearAttachments(commands, &clear, 1, loadRects, 2);
    }
    clear.value.color.f = attachment.clearValue.color.f;
    NRI.CmdClearAttachments(commands, &clear, 1, nullptr, 0);
    CmdDrawImgui(commands, ui, image.attachmentFormat, 1.0f, true);
    NRI.CmdEndRendering(commands);
    textureBarrier.before = textureBarrier.after;
    textureBarrier.after = {nri::AccessBits::NONE, nri::Layout::PRESENT, nri::StageBits::NONE};
    NRI.CmdBarrier(commands, barrier);
    NRI_ABORT_ON_FAILURE(NRI.EndCommandBuffer(commands));

    const uint64_t presentId = m_SubmittedNum + 1;
    nri::FenceSubmitDesc acquired = {};
    acquired.fence = frame.acquireSemaphore;
    acquired.stages = nri::StageBits::COLOR_ATTACHMENT;

    nri::FenceSubmitDesc signals[2] = {};
    signals[0].fence = image.releaseSemaphore;
    signals[1].fence = m_FrameFence;
    signals[1].value = presentId;

    nri::QueueSubmitDesc submit = {};
    submit.waitFences = &acquired;
    submit.waitFenceNum = 1;
    submit.commandBuffers = &frame.commands;
    submit.commandBufferNum = 1;
    submit.signalFences = signals;
    submit.signalFenceNum = helper::GetCountOf(signals);
    if (m_LowLatencyActive) {
        submit.swapChain = m_SwapChain;
        submit.presentId = presentId;
        NRI_ABORT_ON_FAILURE(NRI.SetLatencyMarker(*m_SwapChain, presentId, nri::LatencyMarker::RENDER_SUBMIT_START));
    }
    begin = PacingNowMs();
    NRI_ABORT_ON_FAILURE(NRI.QueueSubmit(*m_Queue, submit));
    m_Current.submit = PacingNowMs() - begin;

    if (m_LowLatencyActive)
        NRI_ABORT_ON_FAILURE(NRI.SetLatencyMarker(*m_SwapChain, presentId, nri::LatencyMarker::RENDER_SUBMIT_END));
    frame.fenceValue = presentId;
    NRI.EndStreamerFrame(*m_Streamer);
    begin = PacingNowMs();
    const nri::Result presentResult = NRI.QueuePresent(*m_SwapChain, *image.releaseSemaphore, presentId);
    m_Current.present = PacingNowMs() - begin;

    if (presentResult == nri::Result::OUT_OF_DATE)
        m_Recreate = true;
    else if (presentResult != nri::Result::SUCCESS)
        PacingUnavailable("QueuePresent", presentResult);
    else {
        if (!m_LastPresentId)
            m_LastRefreshPoll = 0;
        m_LastPresentId = presentId;

        if (m_LatencyEnabled && m_Current.latencyEpoch == m_LatencyEpoch)
            m_LatencyFrames[presentId % m_LatencyFrames.size()] = {presentId, m_Current.cpuUpdateTicks, m_LatencyEpoch};
    }

    const double interval = m_LastSampleTime ? m_Current.simulation - m_LastSampleTime : 0.0;
    if (m_LastSampleTime)
        PushHistory(m_CpuHistory, interval);
    m_LastSampleTime = m_Current.simulation;
    PushHistory(m_GpuWaitHistory, m_Current.gpuWait);
    PushHistory(m_PacerHistory, m_Current.presentWait + m_Current.limiterWait + m_Current.driverWait);
    PushHistory(m_PresentHistory, m_Current.present);
    m_LastMeasurement = m_Current;

    if (!m_CsvPath.empty()) {
        PacingCsvRow row = {m_Current, presentId, m_Epoch, m_Active, interval, m_Current.simulation - m_EpochTime, double(m_ReferenceStep) * 1000.0 / m_Active.targetFps};
        if (m_CsvRows.size() < 8192)
            m_CsvRows.push_back(row);
        else {
            m_CsvRows[m_CsvNext] = row;
            m_CsvNext = (m_CsvNext + 1) % 8192;
        }
    }
    m_ModeFrames[(size_t)m_Active.mode]++;
    m_SubmittedNum++;
    m_ReferenceStep++;
}

int Sample::Finish() {
    if (m_SubmittedNum == 0 && !m_Failed) {
        printf("SKIP: no surface images were submitted (%llu acquisition retries)\n", (unsigned long long)m_NotReadyNum);

        return NRIF_SKIP;
    }

    if (m_AutoCycle && !m_CycleComplete) {
        printf("FAIL: automatic pacing cycle did not complete\n");
        m_Failed = true;
    }

    for (uint32_t i = 0; i < (uint32_t)PacingMode::NUM; i++) {
        if (m_ModeFrames[i])
            printf("  %s: %llu frames\n", PACING_POLICIES[i].argument, (unsigned long long)m_ModeFrames[i]);
    }

    if (!m_CsvPath.empty()) {
        FILE* file = fopen(m_CsvPath.c_str(), "w");
        if (!file) {
            printf("FAIL: cannot open CSV output %s\n", m_CsvPath.c_str());

            return NRIF_FAIL;
        }
        fprintf(file, "present_id,epoch,mode,presentation,queue_depth,target_fps,start_ms,simulation_ms,cpu_interval_ms,gpu_wait_ms,present_wait_ms,cpu_limiter_ms,driver_wait_ms,acquire_ms,submit_ms,present_ms,wall_time_ms,reference_time_ms\n");

        for (size_t i = 0; i < m_CsvRows.size(); i++) {
            const PacingCsvRow& row = m_CsvRows[(m_CsvNext + i) % m_CsvRows.size()];
            const PacingMeasurement& r = row.measurement;
            fprintf(file, "%llu,%u,%s,%u,%u,%.3f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", (unsigned long long)row.presentId, row.epoch, PACING_POLICIES[(size_t)row.config.mode].argument, (uint32_t)row.config.presentation, row.config.queueDepth, row.config.targetFps, r.start, r.simulation, row.cpuInterval, r.gpuWait, r.presentWait, r.limiterWait, r.driverWait, r.acquire, r.submit, r.present, row.wallTime, row.referenceTime);
        }

        if (fclose(file) != 0)
            return NRIF_FAIL;
        printf("CSV: %zu most recent submitted frames\n", m_CsvRows.size());
    }

    if (m_LatencyEnabled) {
        for (uint32_t source = 0; source < 2; source++) {
            const PacingLatencyHistory& latency = source ? m_DriverLatency : m_DisplayLatency;
            const PacingRange range = GetHistoryRange(latency.history);
            printf("LATENCY source=%s samples=%llu recent=%u unmatched=%llu invalid=%llu averageMs=%.3f p95Ms=%.3f minMs=%.3f maxMs=%.3f\n",
                source ? "driver-gpu" : "cpu-display", (unsigned long long)latency.samples, latency.history.count,
                (unsigned long long)latency.unmatched, (unsigned long long)latency.invalid, range.average,
                HistoryPercentile95(latency.history), range.minimum, range.maximum);
        }
    }

    const char* result = m_Failed ? "FAIL" : (m_UnsupportedRequest ? "SKIP (requested feature unavailable)" : "PASS");
    printf("FramePacing: %s, submitted=%llu, epochs=%u\n", result, (unsigned long long)m_SubmittedNum, m_Epoch);

    return m_Failed ? NRIF_FAIL : (m_UnsupportedRequest ? NRIF_SKIP : NRIF_OK);
}

int main(int argc, char** argv) {
    SampleBase::EnableMemoryLeakDetection(0);

    auto sample = std::make_unique<Sample>();
    if (!sample->Create(argc, argv, "FramePacing"))
        return NRIF_FAIL;
    sample->RenderLoop();

    return sample->Finish();
}
