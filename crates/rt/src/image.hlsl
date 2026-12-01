// Native ray tracing's images (VICTORY_NATIVE_RT=1): the console-form structures the host writes
// at each destination in the game's memory, so the game's own walks read them (layouts:
// xlate::nativert). One root signature with the patch pass: b0 constants, t0-t2, u0-u3.
cbuffer C : register(b0) { uint k0, k1, k2, k3, k4, k5, k6, k7, k8, k9, k10, k11; };
ByteAddressBuffer t0 : register(t0);
ByteAddressBuffer t1 : register(t1);
ByteAddressBuffer t2 : register(t2);
RWByteAddressBuffer u0 : register(u0);
RWByteAddressBuffer u1 : register(u1);

// Bytes made on the processor (t0) to the image (u0): k0 16-byte rows.
[numthreads(64, 1, 1)]
void copy(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x + id.y * 65535 * 64;
    if (i >= k0) return;
    u0.Store4(16 * i, t0.Load4(16 * i));
}

uint ld16(ByteAddressBuffer b, uint a) { return (b.Load(a & ~3u) >> ((a & 2u) * 8u)) & 0xffffu; }
uint ld8(ByteAddressBuffer b, uint a) { return (b.Load(a & ~3u) >> ((a & 3u) * 8u)) & 0xffu; }
float sn16(uint x) { return max(float(int(x << 16) >> 16) / 32767.0, -1.0); }
float sn8(uint x) { return max(float(int(x << 24) >> 24) / 127.0, -1.0); }

// One vertex of format k2 at byte a of the vertex buffer (t0): Direct3D 12's build formats.
// Root SRVs have no hardware bounds check: branch on k2 so FXC never speculatively issues wider
// loads (e.g. Load3 on a narrower format) past the end of the vertex buffer.
float3 vertex(uint a)
{
    [branch] switch (k2) {
    case 6: return asfloat(t0.Load3(a));                          // R32G32B32_FLOAT
    case 16: return float3(asfloat(t0.Load2(a)), 0);              // R32G32_FLOAT
    case 10: return float3(f16tof32(ld16(t0, a)), f16tof32(ld16(t0, a + 2)), f16tof32(ld16(t0, a + 4))); // R16G16B16A16_FLOAT
    case 34: return float3(f16tof32(ld16(t0, a)), f16tof32(ld16(t0, a + 2)), 0);                        // R16G16_FLOAT
    case 13: return float3(sn16(ld16(t0, a)), sn16(ld16(t0, a + 2)), sn16(ld16(t0, a + 4)));             // R16G16B16A16_SNORM
    case 37: return float3(sn16(ld16(t0, a)), sn16(ld16(t0, a + 2)), 0);                                 // R16G16_SNORM
    case 11: return float3(ld16(t0, a), ld16(t0, a + 2), ld16(t0, a + 4)) / 65535.0;                     // R16G16B16A16_UNORM
    case 35: return float3(ld16(t0, a) / 65535.0, ld16(t0, a + 2) / 65535.0, 0);                         // R16G16_UNORM
    case 24: { uint w = t0.Load(a); return float3(w & 1023, (w >> 10) & 1023, (w >> 20) & 1023) / 1023.0; } // R10G10B10A2_UNORM
    case 28: return float3(ld8(t0, a), ld8(t0, a + 1), ld8(t0, a + 2)) / 255.0;                          // R8G8B8A8_UNORM
    case 49: return float3(ld8(t0, a) / 255.0, ld8(t0, a + 1) / 255.0, 0);                               // R8G8_UNORM
    case 31: return float3(sn8(ld8(t0, a)), sn8(ld8(t0, a + 1)), sn8(ld8(t0, a + 2)));                   // R8G8B8A8_SNORM
    case 51: return float3(sn8(ld8(t0, a)), sn8(ld8(t0, a + 1)), 0);                                     // R8G8_SNORM
    default: return 0;
    }
}

// One geometry's triangle nodes, one thread a primitive: its three vertices (after the
// geometry's transform, as the structure holds them) at 0, 12, 24, then the node's words.
// k0 primitives, k1 vertex stride, k2 vertex format, k3 index bytes (0 none, 2, 4), k4 / k5 the
// vertex / index buffer's byte past t0 / t1, k6 a transform in t2, k7 the first node's byte in u0,
// k8 geometry index << 8 | flags, k9 vertex count, k10 whether the geometry's memory was found.
[numthreads(64, 1, 1)]
void vertices(uint3 id : SV_DispatchThreadID)
{
    uint p = id.x + id.y * 65535 * 64;
    if (p >= k0) return;
    // Root SRVs (t0/t1/t2) have no hardware bounds check: branch explicitly on uniform selectors
    // (k10, k3, k6) and on the index bounds check (`ok`) so FXC never flattens a ternary into
    // speculative out-of-bounds reads (e.g. a 32-bit index load past the end of a 16-bit buffer).
    uint idx[3] = { 0, 0, 0 };
    bool ok = k10 != 0;
    [branch] if (ok) {
        [branch] if (k3 == 2) {
            [unroll] for (uint c = 0; c < 3; c++) {
                idx[c] = ld16(t1, k5 + 2 * (3 * p + c));
                ok = ok && idx[c] < k9;
            }
        } else [branch] if (k3 == 4) {
            [unroll] for (uint c = 0; c < 3; c++) {
                idx[c] = t1.Load(k5 + 4 * (3 * p + c));
                ok = ok && idx[c] < k9;
            }
        } else {
            [unroll] for (uint c = 0; c < 3; c++) {
                idx[c] = 3 * p + c;
                ok = ok && idx[c] < k9;
            }
        }
    }
    uint at = k7 + 64 * p;
    float3 vtx[3] = { float3(0, 0, 0), float3(0, 0, 0), float3(0, 0, 0) };
    [branch] if (ok) {
        [unroll] for (uint v = 0; v < 3; v++) {
            vtx[v] = vertex(k4 + idx[v] * k1);
        }
        [branch] if (k6 != 0) {
            float4 r0 = asfloat(t2.Load4(0));
            float4 r1 = asfloat(t2.Load4(16));
            float4 r2 = asfloat(t2.Load4(32));
            [unroll] for (uint v = 0; v < 3; v++) {
                float4 h = float4(vtx[v], 1);
                vtx[v] = float3(dot(r0, h), dot(r1, h), dot(r2, h));
            }
        }
    }
    [unroll] for (uint v = 0; v < 3; v++) {
        u0.Store3(at + 12 * v, asuint(vtx[v]));
    }
    u0.Store4(at + 36, uint4(0x544E5256, 0x8A3C5E71, 0, k8));
    u0.Store3(at + 52, uint3(p, 0xffffffff, 9));
}

// The compacted size the game is told (u0, 8 bytes): the larger of the driver's (ours, in u1 at
// qword k0) and the image's (k1, k2).
[numthreads(1, 1, 1)]
void compacted(uint3 id : SV_DispatchThreadID)
{
    uint2 d = u1.Load2(8 * k0);
    bool img = k2 > d.y || (k2 == d.y && k1 > d.x);
    u0.Store2(0, img ? uint2(k1, k2) : d);
}
