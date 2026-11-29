// pixrecords: the indirect records of a PIX GPU capture, read through Microsoft's PIX API
// (C:\Program Files\Microsoft PIX\<version>\include, PixApi.lib, pixapi.dll), so a frame recorded
// once is replayed on the card and on the software renderer and the argument buffers' words are
// compared event by event (lane W, w-r3q; build.cmd builds it).
//
//   pixrecords <capture.wpix> list
//       the capture's queues and every ExecuteIndirect event (queue, index, the call as PIX
//       records it), and the analysis adapters this machine offers.
//   pixrecords <capture.wpix> dump <adapter> <out dir>
//       replays on the adapter whose name holds <adapter> ("Basic Render" is WARP) and, for
//       every ExecuteIndirect event, writes the argument buffer's bytes as they were just
//       before it: <out dir>\q<queue>-e<index>.bin, listed in <out dir>\index.tsv.
//   pixrecords <capture.wpix> watch <adapter> <resource id> <queue> <from> <to> <out dir>
//       the bytes of one buffer after each event <from>..<to> of a queue (where a word first
//       goes wrong between two indirect calls).
//
// Option --window=N (dump): keep N bytes of each argument buffer from the call's
// ArgumentBufferOffset (default 4096: a game's argument buffer can be megabytes, and a frame has
// thousands of calls); 0 keeps the whole buffer. index.tsv names the offset kept from.
// Option --no-gpuva: the replay does not recreate heaps and buffers at their capture-time GPU
// addresses (records that hold addresses then point elsewhere; for an adapter that cannot).
// Option --capture-time-args (dump/watch): ExecuteIndirect consumes the argument buffers PIX
// snapped at capture time (the card's own values), not the ones the replay computes; default:
// the replay's (PIX_ANALYSIS_USE_REPLAY_ARGUMENT_BUFFERS), which is what a replay must explain.

#define _CRT_SECURE_NO_WARNINGS
#include <windows.h>
#include <d3d12.h>
#include <wrl/client.h>
#include <wrl/implements.h>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <map>
#include "pixlite.h"

using Microsoft::WRL::ComPtr;

/// PIX's own messages (why an analysis did not start), on stderr.
class Log : public Microsoft::WRL::RuntimeClass<Microsoft::WRL::RuntimeClassFlags<Microsoft::WRL::ClassicCom>, IPixLogging> {
public:
    void STDMETHODCALLTYPE ReportLog(PIX_LOGGING_MESSAGE m) override {
        int n = WideCharToMultiByte(CP_UTF8, 0, m.Message ? m.Message : L"", -1, nullptr, 0, nullptr, nullptr);
        std::string s(n > 0 ? n - 1 : 0, '\0');
        if (n > 1) WideCharToMultiByte(CP_UTF8, 0, m.Message, -1, s.data(), n, nullptr, nullptr);
        fprintf(stderr, "pix: [%d] %s\n", (int)m.Severity, s.c_str());
    }
};
static ComPtr<IPixLogging> logger;

/// The analysis's status, progress and an incompatible device, on stderr.
class Notes : public Microsoft::WRL::RuntimeClass<Microsoft::WRL::RuntimeClassFlags<Microsoft::WRL::ClassicCom>, IPixGpuCaptureAnalysisNotifications, IPixProgressNotifications> {
public:
    void STDMETHODCALLTYPE OnStatus(LPCWSTR s) override { fwprintf(stderr, L"pix status: %s\n", s ? s : L""); }
    void STDMETHODCALLTYPE OnProgress(float) override {}
    void STDMETHODCALLTYPE OnIncompatibleDevice(LPCWSTR s) override { fwprintf(stderr, L"pix: incompatible device: %s\n", s ? s : L""); }
};
static bool noGpuva = false;
static int rawFlags = -1; // --flags=N: PIX_ANALYSIS_FLAGS as given
static size_t window = 4096; // --window=N: bytes kept from each call's ArgumentBufferOffset (0: the whole buffer)

static void check(HRESULT hr, const char* what) {
    if (FAILED(hr)) {
        fprintf(stderr, "pixrecords: %s failed: 0x%08lx\n", what, (unsigned long)hr);
        exit(2);
    }
}

static std::string narrow(LPCWSTR w) {
    if (!w) return "";
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    std::string s(n > 0 ? n - 1 : 0, '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    return s;
}

static std::wstring widen(const char* s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    std::wstring w(n > 0 ? n - 1 : 0, L'\0');
    if (n > 1) MultiByteToWideChar(CP_UTF8, 0, s, -1, w.data(), n);
    return w;
}

struct Event {
    UINT32 queue;
    UINT32 index;
    PIX_EVENT_INFO info;
    std::string name, call;
};

static std::vector<Event> events(IPixGpuCaptureDocument* doc, bool indirectOnly) {
    ComPtr<IPixCollection> queues;
    check(doc->GetQueues(IID_PPV_ARGS(queues.GetAddressOf())), "GetQueues");
    std::vector<Event> out;
    for (UINT64 q = 0; q < queues->GetCount(); q++) {
        ComPtr<IPixGpuCaptureQueueInfo> qi;
        check(queues->Get(q, IID_PPV_ARGS(qi.GetAddressOf())), "a queue");
        for (UINT32 i = 0; i < qi->GetEventCount(); i++) {
            Event e{qi->GetId(), i, {}, "", ""};
            if (FAILED(qi->GetEvent(i, &e.info))) continue;
            e.name = e.info.Name ? e.info.Name : "";
            e.call = e.info.ApiCallData ? e.info.ApiCallData : "";
            if (!indirectOnly || e.name.find("ExecuteIndirect") != std::string::npos || e.call.find("ExecuteIndirect") != std::string::npos)
                out.push_back(e);
        }
    }
    return out;
}

static ComPtr<IPixGpuCaptureDocument> open(IPixFactory* f, const char* file) {
    ComPtr<IPixGpuCaptureDocument> doc;
    check(f->OpenGpuCaptureDocument(widen(file).c_str(), nullptr, logger.Get(), IID_PPV_ARGS(doc.GetAddressOf())), "OpenGpuCaptureDocument");
    return doc;
}

static ComPtr<IPixGpuCaptureAnalysis> analysis(IPixGpuCaptureDocument* doc, const char* adapter, bool captureTimeArgs, bool listOnly) {
    ComPtr<IPixGpuCaptureAnalysis> a;
    check(doc->GetAnalysis(IID_PPV_ARGS(a.GetAddressOf())), "GetAnalysis");
    PIX_CONNECTION_DESC_LOCAL local = {};
    PIX_CONNECTION_DESC desc = {};
    desc.Type = PIX_CONNECTION_TYPE_LOCAL;
    desc.pLocal = &local;
    check(a->Connect(&desc, nullptr), "Connect");
    ComPtr<IPixAdapters> adapters;
    check(a->GetAdapters(IID_PPV_ARGS(adapters.GetAddressOf())), "GetAdapters");
    PIX_ADAPTER_ID chosen = PIX_ADAPTER_ID_DEFAULT;
    bool found = false;
    for (UINT64 i = 0; i < adapters->GetCount(); i++) {
        PIX_ADAPTER ad = {};
        if (FAILED(adapters->GetAdapter(i, &ad))) continue;
        std::string n = narrow(ad.Name);
        if (listOnly) printf("adapter\t%llu\t%s\n", (unsigned long long)ad.Id, n.c_str());
        if (adapter && !found && n.find(adapter) != std::string::npos) {
            chosen = ad.Id;
            found = true;
            fprintf(stderr, "pixrecords: replaying on %s\n", n.c_str());
        }
    }
    if (listOnly) return a;
    if (!found) {
        fprintf(stderr, "pixrecords: no analysis adapter's name holds \"%s\" (pixrecords <file> list shows them)\n", adapter);
        exit(2);
    }
    PIX_ANALYSIS_PARAMS p = {};
    p.Adapter = chosen;
    p.Flags = (PIX_ANALYSIS_FLAGS)(PIX_ANALYSIS_FLAG_IGNORE_INCOMPATIBILITIES | (noGpuva ? 0 : PIX_ANALYSIS_ENABLE_RECREATE_AT_GPUVA) | (captureTimeArgs ? 0 : PIX_ANALYSIS_USE_REPLAY_ARGUMENT_BUFFERS));
    auto notes = Microsoft::WRL::Make<Notes>();
    if (rawFlags >= 0) p.Flags = (PIX_ANALYSIS_FLAGS)rawFlags;
    fprintf(stderr, "pixrecords: analysis flags %#x\n", (unsigned)p.Flags);
    HRESULT started = a->StartAnalysis(&p, notes.Get(), nullptr);
    if (FAILED(started)) {
        // PIX's samples: starting an analysis needs Windows Developer Mode
        // (E_PIX_DEVELOPER_MODE_NOT_ENABLED); read the switch Windows keeps for it.
        DWORD on = 0, size = sizeof(on);
        bool dev = RegGetValueW(HKEY_LOCAL_MACHINE, L"SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\AppModelUnlock", L"AllowDevelopmentWithoutDevLicense", RRF_RT_REG_DWORD, nullptr, &on, &size) == ERROR_SUCCESS && on;
        if (!dev) fprintf(stderr, "pixrecords: Windows Developer Mode is off; PIX's analysis needs it (Settings > System > For developers)\n");
    }
    check(started, "StartAnalysis");
    return a;
}

/// The capture's buffers by API object id.
static std::map<PIX_API_OBJECT_ID, ComPtr<IPixD3D12Resource>> buffers(IPixGpuCaptureDocument* doc) {
    ComPtr<IPixD3D12Resources> rs;
    check(doc->GetD3D12Resources(IID_PPV_ARGS(rs.GetAddressOf())), "GetD3D12Resources");
    std::map<PIX_API_OBJECT_ID, ComPtr<IPixD3D12Resource>> out;
    for (UINT32 i = 0; i < rs->GetCount(); i++) {
        ComPtr<IPixD3D12Resource> r;
        if (FAILED(rs->GetD3D12Resource(i, IID_PPV_ARGS(r.GetAddressOf())))) continue;
        out[r->GetApiObjectId()] = r;
    }
    return out;
}

/// The argument buffer an ExecuteIndirect call names, from PIX's text of the call: the object id
/// that follows "pArgumentBuffer" (the first run of digits after it).
static bool argumentBuffer(const std::string& call, PIX_API_OBJECT_ID* id) {
    size_t at = call.find("pArgumentBuffer");
    if (at == std::string::npos) return false;
    at = call.find_first_of("0123456789", at + 15);
    if (at == std::string::npos) return false;
    *id = (PIX_API_OBJECT_ID)strtoull(call.c_str() + at, nullptr, 10);
    return true;
}

/// A number PIX writes in a call's text as <tag>number</tag>; 0 if absent.
static unsigned long long field(const std::string& call, const char* tag) {
    std::string open = std::string("<") + tag + ">";
    size_t at = call.find(open);
    return at == std::string::npos ? 0 : strtoull(call.c_str() + at + open.size(), nullptr, 0);
}

static std::vector<BYTE> bytes(IPixGpuCaptureAnalysis* a, IPixD3D12Resource* r, const PIX_EVENT_INFO& e, bool before) {
    PIX_GET_BUFFER_BYTES_PARAMETERS p = {before, FALSE};
    ComPtr<IPixBlob> b;
    if (FAILED(a->GetBufferBytesFromResource(r, &e, &p, IID_PPV_ARGS(b.GetAddressOf())))) return {};
    std::vector<BYTE> v((size_t)b->GetSizeBytes());
    if (FAILED(b->GetData(v.size(), v.data()))) return {};
    return v;
}

static void write(const std::string& path, const std::vector<BYTE>& v) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "pixrecords: cannot write %s\n", path.c_str()); exit(2); }
    fwrite(v.data(), 1, v.size(), f);
    fclose(f);
}

int main(int argc, char** argv) {
    std::vector<std::string> args;
    bool captureTime = false;
    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--capture-time-args") captureTime = true;
        else if (std::string(argv[i]) == "--no-gpuva") noGpuva = true;
        else if (std::string(argv[i]).rfind("--flags=", 0) == 0) rawFlags = atoi(argv[i] + 8);
        else if (std::string(argv[i]).rfind("--window=", 0) == 0) window = (size_t)strtoull(argv[i] + 9, nullptr, 0);
        else args.push_back(argv[i]);
    }
    if (args.size() < 2) {
        fprintf(stderr, "usage: pixrecords <capture.wpix> list | dump <adapter> <dir> | watch <adapter> <resource id> <queue> <from> <to> <dir>\n");
        return 1;
    }
    check(CoInitializeEx(nullptr, COINIT_MULTITHREADED), "CoInitializeEx");
    ComPtr<IPixFactory> f;
    check(PixCreateFactory(IID_PPV_ARGS(f.GetAddressOf())), "PixCreateFactory");
    logger = Microsoft::WRL::Make<Log>();
    f->SetLogger(logger.Get());
    auto doc = open(f.Get(), args[0].c_str());
    const std::string& mode = args[1];
    if (mode == "list") {
        ComPtr<IPixCollection> queues;
        check(doc->GetQueues(IID_PPV_ARGS(queues.GetAddressOf())), "GetQueues");
        for (UINT64 q = 0; q < queues->GetCount(); q++) {
            ComPtr<IPixGpuCaptureQueueInfo> qi;
            check(queues->Get(q, IID_PPV_ARGS(qi.GetAddressOf())), "a queue");
            printf("queue\t%u\t%s\ttype %d\t%u events\t%s\n", qi->GetId(), narrow(qi->GetName()).c_str(), (int)qi->GetType(), qi->GetEventCount(), narrow(qi->GetAdapterName()).c_str());
        }
        auto bs = buffers(doc.Get());
        printf("resources\t%zu\n", bs.size());
        for (auto& [id, r] : bs)
            printf("resource\t%llu\ttype %d\t%s\n", (unsigned long long)id, (int)r->GetType(), narrow(r->GetName()).c_str());
        for (auto& e : events(doc.Get(), true)) {
            PIX_API_OBJECT_ID id{};
            bool named = argumentBuffer(e.call, &id);
            printf("indirect\tq%u\te%u\tgpu id %u\targument buffer %s%llu\t%s\t%s\n", e.queue, e.index, e.info.GpuId, named ? "" : "(not found) ", (unsigned long long)id, e.name.c_str(), e.call.c_str());
        }
        analysis(doc.Get(), nullptr, false, true);
        return 0;
    }
    if (mode == "dump" && args.size() >= 4) {
        auto a = analysis(doc.Get(), args[2].c_str(), captureTime, false);
        auto bs = buffers(doc.Get());
        CreateDirectoryA(args[3].c_str(), nullptr);
        FILE* index = fopen((args[3] + "\\index.tsv").c_str(), "w");
        if (!index) { fprintf(stderr, "pixrecords: cannot write the index\n"); return 2; }
        fprintf(index, "queue\tevent\tgpu id\tbuffer\toffset\tbytes\tfile\tcall\n");
        size_t n = 0, missing = 0;
        for (auto& e : events(doc.Get(), true)) {
            PIX_API_OBJECT_ID id{};
            auto r = argumentBuffer(e.call, &id) ? bs.find(id) : bs.end();
            if (r == bs.end()) { missing++; continue; }
            auto v = bytes(a.Get(), r->second.Get(), e.info, true);
            // The records the call reads start at its offset; keep a window from there.
            size_t off = (size_t)field(e.call, "ArgumentBufferOffset");
            if (window) v = off < v.size() ? std::vector<BYTE>(v.begin() + off, v.begin() + (std::min)(v.size(), off + window)) : std::vector<BYTE>();
            std::string file = "q" + std::to_string(e.queue) + "-e" + std::to_string(e.index) + ".bin";
            write(args[3] + "\\" + file, v);
            fprintf(index, "%u\t%u\t%u\t%llu\t%zu\t%zu\t%s\t%s\n", e.queue, e.index, e.info.GpuId, (unsigned long long)id, window ? off : 0, v.size(), file.c_str(), e.call.c_str());
            n++;
        }
        fclose(index);
        fprintf(stderr, "pixrecords: %zu argument buffers written, %zu calls whose buffer was not found\n", n, missing);
        a->StopAnalysis();
        return 0;
    }
    if (mode == "watch" && args.size() >= 8) {
        auto a = analysis(doc.Get(), args[2].c_str(), captureTime, false);
        auto bs = buffers(doc.Get());
        auto r = bs.find((PIX_API_OBJECT_ID)strtoull(args[3].c_str(), nullptr, 10));
        if (r == bs.end()) { fprintf(stderr, "pixrecords: no resource %s\n", args[3].c_str()); return 2; }
        UINT32 queue = (UINT32)atoi(args[4].c_str()), from = (UINT32)atoi(args[5].c_str()), to = (UINT32)atoi(args[6].c_str());
        CreateDirectoryA(args[7].c_str(), nullptr);
        // The same index as a dump's, so compare.py diffs two watches (the card's and WARP's).
        FILE* index = fopen((args[7] + "\\index.tsv").c_str(), "w");
        if (!index) { fprintf(stderr, "pixrecords: cannot write the index\n"); return 2; }
        fprintf(index, "queue\tevent\tgpu id\tbuffer\toffset\tbytes\tfile\tcall\n");
        for (auto& e : events(doc.Get(), false)) {
            if (e.queue != queue || e.index < from || e.index > to) continue;
            auto v = bytes(a.Get(), r->second.Get(), e.info, false);
            std::string file = "e" + std::to_string(e.index) + ".bin";
            write(args[7] + "\\" + file, v);
            fprintf(index, "%u\t%u\t%u\t%s\t0\t%zu\t%s\t%s\n", e.queue, e.index, e.info.GpuId, args[3].c_str(), v.size(), file.c_str(), e.name.c_str());
            printf("e%u\t%zu bytes\t%s\n", e.index, v.size(), e.name.c_str());
        }
        fclose(index);
        a->StopAnalysis();
        return 0;
    }
    fprintf(stderr, "pixrecords: unknown mode or missing arguments\n");
    return 1;
}
