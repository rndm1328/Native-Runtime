// Top-level build inputs: the game's instance descriptions name each bottom-level structure by
// the game's own destination address. This pass copies them into ours with the address of our
// structure, and writes the per-instance table the converted walks read after a hit. An instance
// naming an address we never built gets our empty structure and mask 0 (never hit), counted in
// post[0]. (A null structure address is legal Direct3D 12, but WARP faults on it.)
// With `records` (native ray tracing's images, VICTORY_NATIVE_RT=1) it also writes each
// instance's 128-byte console record into the image (xlate::nativert::instance_record's
// formula), and our descriptions drop FRONT_COUNTERCLOCKWISE, so a ray query reports the
// triangle's raw winding (the records keep the game's flags: its walks cull with them).
cbuffer C : register(b0) { uint count; uint entries; uint2 empty; uint records; };
ByteAddressBuffer src : register(t0);   // the game's instance descriptions, 64 bytes each
ByteAddressBuffer keys : register(t1);  // sorted: game address, our address, geometry base (32 bytes)
RWByteAddressBuffer dst : register(u0); // ours, 64 bytes each
RWByteAddressBuffer table : register(u1); // per instance, 80 bytes
RWByteAddressBuffer post : register(u2);  // [0]: instances whose structure was not found
RWByteAddressBuffer rec : register(u3);   // the image's instance records, 128 bytes each

// The inverse of a row-major 3x4 affine transform (zeros if singular), in the console record's
// order: the translation column, then the 3x3 by rows.
void packed_inverse(float4 m[3], out float w[12])
{
    float3x3 a = float3x3(m[0].xyz, m[1].xyz, m[2].xyz);
    float det = determinant(a);
    [unroll] for (uint k = 0; k < 12; k++) w[k] = 0;
    if (det == 0 || !isfinite(det)) return;
    float3x3 inv;
    inv[0] = cross(a[1], a[2]) / det;
    inv[1] = cross(a[2], a[0]) / det;
    inv[2] = cross(a[0], a[1]) / det;
    inv = transpose(inv);
    float3 t = float3(m[0].w, m[1].w, m[2].w);
    [unroll] for (uint r = 0; r < 3; r++) {
        w[r] = -dot(inv[r], t);
        w[3 + 3 * r] = inv[r].x;
        w[4 + 3 * r] = inv[r].y;
        w[5 + 3 * r] = inv[r].z;
    }
}

bool less(uint2 a, uint2 b) { return a.y < b.y || (a.y == b.y && a.x < b.x); }

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= count) return;
    uint o = i * 64;
    uint4 r0 = src.Load4(o), r1 = src.Load4(o + 16), r2 = src.Load4(o + 32), r3 = src.Load4(o + 48);
    uint2 want = r3.zw;
    uint lo = 0, hi = entries;
    [loop] while (lo < hi) {
        uint mid = (lo + hi) / 2;
        if (less(keys.Load2(mid * 32), want)) lo = mid + 1; else hi = mid;
    }
    uint4 hit = uint4(empty, 0, 0); // our address, geometry base, found
    uint img_sh8 = (r3.z >> 8) | (r3.w << 24);
    [branch] if (lo < entries) {
        uint4 e = keys.Load4(lo * 32);
        [branch] if (e.x == want.x && e.y == want.y) {
            uint3 meta = keys.Load3(lo * 32 + 16);
            hit = uint4(e.zw, meta.x, 1);
            if (meta.z != 0) img_sh8 = meta.z;
        }
    }
    [branch] if (hit.w == 0 && (want.x | want.y) != 0) { uint old; post.InterlockedAdd(0, 1, old); }
    dst.Store4(o, r0);
    dst.Store4(o + 16, r1);
    dst.Store4(o + 32, r2);
    // Instance flags: the four documented bits only.
    uint idmask = hit.w != 0 ? r3.x : (r3.x & 0x00ffffff);
    uint flags = (r3.y & 0x00ffffff) | (r3.y & (records != 0 ? 0x0d000000 : 0x0f000000));
    dst.Store4(o + 48, uint4(idmask, flags, hit.xy));
    [branch] if (records != 0) {
        uint q = i * 128;
        float4 m[3] = { asfloat(r0), asfloat(r1), asfloat(r2) };
        float w[12];
        packed_inverse(m, w);
        rec.Store4(q, r0);
        rec.Store4(q + 16, r1);
        rec.Store4(q + 32, r2);
        // +56 the BLAS root (V_B), +60 the BLAS image's title address >> 8.
        rec.Store4(q + 48, uint4(r3.x, r3.y, 5, img_sh8));
        rec.Store4(q + 64, asuint(float4(w[0], w[1], w[2], w[3])));
        rec.Store4(q + 80, asuint(float4(w[4], w[5], w[6], w[7])));
        rec.Store4(q + 96, asuint(float4(w[8], w[9], w[10], w[11])));
        // +112 the index, +116 ParentNode: R next (xlate::nativert::NEXT_POINTER, slot 4 kind 5).
        rec.Store4(q + 112, uint4(i, 37, 0, 0));
    }
    uint t = i * 80;
    table.Store4(t, r0);
    table.Store4(t + 16, r1);
    table.Store4(t + 32, r2);
    table.Store4(t + 48, r3);
    table.Store4(t + 64, uint4(hit.z, hit.w, 0, 0));
}
