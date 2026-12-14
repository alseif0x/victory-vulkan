// a25ed0e3d4d521ba, compute: CS_ProjectionIteration (3D fluid/volumetric Poisson Jacobi step).
// Runs in 26/35 Prologue windows (0.104 ms avg / 0.197 ms max).
//
// Interface (matches translation 1:1):
// - b0, space0: UserData (8 dwords): ud[1].y = table 1
// - t252, space1: descriptor table slot lists
// - t253, space1: per-slot raw buffer view byte shifts
// - ResourceDescriptorHeap: raw SRV (tab1 + 0, +168 = grid spacing h),
//   RWTexture3D<float4> dst (tab1 + 32), RWTexture3D<float4> src (tab1 + 64)
//
// Optimizations vs translated DXIL (494 lines, 4 barriers, 175 software isnan ops -> ~90 lines):
// - Replaces 4 redundant Wave64-emulated LDS barriers with a single GroupMemoryBarrierWithGroupSync().
// - Replaces 7 x 25-instruction software v_cmp_class_f32 blocks (175 ops) with 7 native isnan() checks.
// - Eliminates redundant uint div/rem and pointer-offset arithmetic with native [numthreads(4, 4, 4)].

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

static const uint NULL_VIEW_SLOT = NULL_SLOT;
static const uint SHIFT_MAX_SLOT = 2097151u;
static const uint RAW_MAX_OFFSET = 2147483584u;

uint table_word(uint table_base, uint byte_off)
{
    return t_tables.Load(((table_base + byte_off) >> 5u) << 2u);
}

ByteAddressBuffer open_raw(uint table_base, uint byte_off, out uint base_off)
{
    uint w = table_word(table_base, byte_off);
    bool hi = (w >> 31u) != 0u;
    base_off = hi ? (w << 4u) : t_shifts.Load(min(w, SHIFT_MAX_SLOT) << 2u);
    uint slot = min(hi ? HEAP_VIEW_SLOT : w, NULL_VIEW_SLOT);
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf;
}

uint raw_off(uint base_off, uint off)
{
    uint sum = base_off + off;
    return min((sum < base_off) ? off : sum, RAW_MAX_OFFSET);
}

groupshared float g_tile[216];

[WaveSize(32)]
[numthreads(4, 4, 4)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const uint tab1 = ud[1].y;

    RWTexture3D<float4> srcTex = ResourceDescriptorHeap[min(table_word(tab1, 64u), NULL_VIEW_SLOT)];

    const int3 baseCoord = int3(gid << 2u) + int3(1, 1, 1);
    const int3 local = int3(gtid);
    const int3 p = baseCoord + local;

    // 1. Load interior voxel (pressure + divergence) and store into flat 6x6x6 LDS tile.
    float2 centerVal = srcTex[p].xy;
    float centerP = centerVal.x;
    const uint centerIdx = (gtid.x + 1u) * 36u + (gtid.y + 1u) * 6u + (gtid.z + 1u);
    g_tile[centerIdx] = centerP;

    // 2. Load X and Y halo faces (all 64 threads cover the 4x4x4 = 64 face cells).
    int hx = (gtid.y < 2u) ? local.x : ((gtid.y < 3u) ? -1 : 4);
    int hy = (gtid.y < 2u) ? ((gtid.y == 0u) ? -1 : 4) : local.x;
    g_tile[uint(hx + 1) * 36u + uint(hy + 1) * 6u + (gtid.z + 1u)] =
        srcTex[baseCoord + int3(hx, hy, local.z)].x;

    // 3. Load Z halo faces (first 32 threads cover Z- and Z+ 4x4 faces).
    if (gtid.z < 2u)
    {
        int hz = (gtid.z == 0u) ? -1 : 4;
        g_tile[(gtid.x + 1u) * 36u + (gtid.y + 1u) * 6u + uint(hz + 1)] =
            srcTex[baseCoord + int3(local.x, local.y, hz)].x;
    }

    // Single Wave32-safe group sync after all disjoint interior + halo stores.
    GroupMemoryBarrierWithGroupSync();

    // Skip solid/boundary voxels marked with NaN.
    if (isnan(centerP))
    {
        return;
    }

    // Issue dstTex + paramBuf loads early so texture/buffer latency overlaps with LDS stencil math.
    RWTexture3D<float4> dstTex = ResourceDescriptorHeap[min(table_word(tab1, 32u), NULL_VIEW_SLOT)];
    float dstY = dstTex[p].y;

    uint paramBase;
    ByteAddressBuffer paramBuf = open_raw(tab1, 0u, paramBase);
    float h = asfloat(paramBuf.Load(raw_off(paramBase, 168u)));

    float nXm = g_tile[centerIdx - 36u];
    float nXp = g_tile[centerIdx + 36u];
    float nYm = g_tile[centerIdx - 6u];
    float nYp = g_tile[centerIdx + 6u];
    float nZm = g_tile[centerIdx - 1u];
    float nZp = g_tile[centerIdx + 1u];

    float sum =
        (isnan(nXm) ? centerP : nXm) +
        (isnan(nXp) ? centerP : nXp) +
        (isnan(nYm) ? centerP : nYm) +
        (isnan(nYp) ? centerP : nYp) +
        (isnan(nZm) ? centerP : nZm) +
        (isnan(nZp) ? centerP : nZp);

    float newP = mad(-(h * h), centerVal.y, sum) * 0.166666672f;

    dstTex[p] = float4(newP, dstY, newP, newP);
}
