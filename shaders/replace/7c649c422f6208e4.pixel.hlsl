// 7c649c422f6208e4, pixel: Final full-screen post-process pass (1 fullscreen triangle from VS 7affbd5bbaa830f3,
// no depth test, no blend, writes SV_Target0).
//
// Interface (matches translation 1:1):
// - b0, space0: UserData (12 dwords): ud[2].x = slot 0 table (A), ud[2].y = slot 1 table (B)
// - t252, space1: descriptor table slot lists
// - t253, space1: per-slot raw buffer view byte shifts
// - s0, s1, s2, space0: immediate static samplers
// - ISG1: SV_Position0 (reg 0, xyzw, noperspective, xy used), TEXCOORD0 (reg 1, xyzw, linear, xyz used),
//         TEXCOORD1 (reg 2, x, linear, x used)
// - OSG1: SV_Target0 (reg 0, xyzw)
//
// Sprint 6 optimizations vs Sprint 5 SPIRV-Cross baseline (2,485 DXIL lines / 1,874 IR insts):
// - Eliminates all 50 v_mul_legacy_f32 5-inst select emulations (preserving NaN-safe p == 0 guard in pow).
// - Eliminates all 11 med3 NaN-check emulations, 13 max_zero selects, 4 manual sign bit-hacks, and 18 (-0.0f) negs.
// - Eliminates duplicate blue-noise 2D-array textureLoad (shared between bloom jitter and final output dither).
// - Sinks the entire legacy auto-exposure block (180 lines, full-screen tex sample, 2x 1D LUT samples, 6 CBV loads)
//   into the uniform `!useTonemap3D` branch where its result is exclusively consumed.
// - Sinks full-res depth texture sample + linearization into the uniform `useTonemap3D && toneCount >= 1` branch
//   where linear depth is exclusively consumed.
// - Collapses 160 lines of nested 1D LUT RGB control flow into a clean helper, merges duplicate uniform branches,
//   and narrows/combines CBV loads (Load2/Load3, single Load4 at cb500+44 for sRGB params).

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[3];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

SamplerState s0 : register(s0, space0);
SamplerState s1 : register(s1, space0);
SamplerState s2 : register(s2, space0);

static const uint NULL_VIEW_SLOT = NULL_SLOT;
static const uint SHIFT_MAX_SLOT = 2097151u;
static const uint RAW_MAX_OFFSET = 2147483584u;

uint table_word(uint table_base, uint byte_off)
{
    return t_tables.Load(((table_base + byte_off) >> 5u) << 2u);
}

uint view_slot(uint table_base, uint byte_off)
{
    return min(table_word(table_base, byte_off), NULL_VIEW_SLOT);
}

ByteAddressBuffer open_cbv(uint table_base, uint byte_off, out uint base_off)
{
    uint w = table_word(table_base, byte_off);
    bool hi = (w >> 31u) != 0u;
    base_off = hi ? (w << 4u) : 0u;
    uint slot = min(hi ? HEAP_VIEW_SLOT : w, NULL_VIEW_SLOT);
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf;
}

uint raw_shift(uint word)
{
    return t_shifts.Load(min(word, SHIFT_MAX_SLOT) << 2u);
}

#define CB4(off) asfloat(cb.Load4(min(cbBase + (off##u), RAW_MAX_OFFSET)))
#define CB3(off) asfloat(cb.Load3(min(cbBase + (off##u), RAW_MAX_OFFSET)))
#define CB2(off) asfloat(cb.Load2(min(cbBase + (off##u), RAW_MAX_OFFSET)))
#define CB1(off) asfloat(cb.Load(min(cbBase + (off##u), RAW_MAX_OFFSET)))

float med3(float x, float a, float b)
{
    return clamp(x, min(a, b), max(a, b));
}

float3 safe_log2(float3 x)
{
    float3 result = select((x > 0.0f) & isfinite(x), log2(x), -126.0f);
    return select(isfinite(result), result, -126.0f);
}

float eval_lut1d(float x, float4 p, float2 slopes, float2 lutUV, Texture1D<float4> lut)
{
    if (x < p.x)
    {
        return mad(slopes.x, x - p.x, p.z);
    }
    if (x > p.y)
    {
        return mad(slopes.y, x - p.y, p.w);
    }
    return lut.SampleLevel(s1, mad(lutUV.x, x, lutUV.y), 0.0f).x;
}

struct PSInput
{
    noperspective float4 svPos : SV_Position; // reg 0: xyzw (xy used)
    linear        float4 tc0   : TEXCOORD0;   // reg 1: xyzw (xyz used)
    linear        float  tc1   : TEXCOORD1;   // reg 2: x
};

float4 main(PSInput inp) : SV_Target0
{
    const uint tabA = ud[2].x;
    const uint tabB = ud[2].y;
    const float2 uv = inp.tc0.xy;

    // Main post-process constant buffer (table B + 0x540).
    uint cbBase;
    ByteAddressBuffer cb = open_cbv(tabB, 1344u, cbBase);

    const float4 r510 = CB4(1296); // 0x510: .y = useTonemap3D, .w = power curve exponent
    const bool useTonemap3D = (asuint(r510.y) != 0u);

    // Spatial vertical & horizontal 3-stop grading gradients (rows 0x290..0x320 + texels (2,0) & (3,0) of B + 0x80).
    const float4 r310  = CB4(784);
    const float4 r290  = CB4(656);
    const float4 r2a0  = CB4(672);
    const float4 r2b0  = CB4(688);
    const float4 r2c0  = CB4(704);
    const float4 r2d0  = CB4(720);
    const float4 r2e0  = CB4(736);
    const float4 r2f0  = CB4(752);
    const float4 r300  = CB4(768);
    const float  cb320 = CB1(800);

    Texture2D<float4> sceneTex = ResourceDescriptorHeap[view_slot(tabB, 1216u)];
    float3 sceneRGB = sceneTex.Sample(s1, uv).rgb;

    Texture2D<float4> lutParamTex = ResourceDescriptorHeap[view_slot(tabB, 128u)];
    float3 t20 = lutParamTex.Load(int3(2, 0, 0)).rgb;
    float3 t30 = lutParamTex.Load(int3(3, 0, 0)).rgb;

    float tY0 = saturate(r290.w + saturate(r2c0.y * uv.y));
    float tY1 = saturate(saturate(r2c0.x * saturate(uv.y - r2a0.w)) - r2b0.w);
    float3 yA = max(cb320, mad(r2c0.z, t20.x, r290.xyz));
    float3 yB = max(cb320, mad(r2c0.w, t20.y, r2a0.xyz));
    float3 yC = max(cb320, mad(r2d0.x, t20.z, r2b0.xyz));
    float3 yMid  = mad(r310.z, mad(yC + yA, 0.5f, -yB), yB);
    float3 yLow  = mad(yMid - yA, tY0, yA);
    float3 yHigh = mad(yC - yMid, tY1, yMid);
    float3 gradY = mad(yHigh - yLow, uv.y, yLow);

    float tX0 = saturate(r2e0.x + saturate(r300.z * uv.x));
    float tX1 = saturate(saturate(r300.y * saturate(uv.x - r2f0.x)) - r300.x);
    float3 xA = max(cb320, mad(r300.w, t30.x, r2d0.yzw));
    float3 xB = max(cb320, mad(r310.x, t30.y, r2e0.yzw));
    float3 xC = max(cb320, mad(r310.y, t30.z, r2f0.yzw));
    float3 xMid  = mad(r310.w, mad(xC + xA, 0.5f, -xB), xB);
    float3 xLow  = mad(xMid - xA, tX0, xA);
    float3 xHigh = mad(xC - xMid, tX1, xMid);
    float3 gradX = mad(xHigh - xLow, uv.x, xLow);

    float3 color = (gradY * sceneRGB) * gradX;

    // Vignette falloff (row 0x260) and optional blur/bloom pre-blend (row 0x50).
    const float2 r050 = CB2(80);
    const float4 r260 = CB4(608);
    float vigWeight = 0.0f;
    [branch]
    if (asuint(r260.w) != 0u)
    {
        float4 r250 = CB4(592);
        float4 r270 = CB4(624);
        float4 r280 = CB4(640);
        float2 d = uv - r250.xy;
        float vx = r250.z * mad(r270.y, d.y, r270.x * d.x);
        float vy = r250.w * mad(r270.w, d.y, r270.z * d.x);
        float dist = max(r280.w * mad(vx, vx, mad(vy, vy, -r280.x)), 0.0f);
        float falloff;
        if (dist < 1.0f)
        {
            falloff = 1.0f - exp2(-10.0f * dist);
        }
        else
        {
            falloff = 0.9980499744415283203125f + ((dist > 1.0f) ? exp2(10.0f * (dist - 2.0f)) : 0.0f);
        }
        vigWeight = r260.w * falloff;
    }

    [branch]
    if (asuint(r050.x) != 0u)
    {
        float blendT = saturate(mad(saturate(vigWeight), r050.y, r050.x));
        Texture2D<float4> blurTex = ResourceDescriptorHeap[view_slot(tabB, 1152u)];
        float3 blurRGB = blurTex.Sample(s1, uv).rgb;
        color = mad(blurRGB - color, blendT, color);
    }

    // Pre-exposure scale (table A + 0x80) and scene luminance.
    uint expWord = table_word(tabA, 128u);
    ByteAddressBuffer expBuf = ResourceDescriptorHeap[min(expWord, NULL_VIEW_SLOT)];
    const float expScale = asfloat(expBuf.Load(raw_shift(expWord)));
    color *= expScale;

    const float luma = mad(0.07209999859333038330078125f, color.b,
                           mad(0.2125000059604644775390625f, color.r,
                               0.7153999805450439453125f * color.g));
    const float lumaTerm = 0.039999999105930328369140625f * rcp(0.039999999105930328369140625f + luma);

    // Apply vignette color tint.
    [branch]
    if (asuint(r260.w) != 0u)
    {
        color = mad(mad(r260.xyz, color, -color), vigWeight, color);
    }

    // Blue-noise 2D array (table A + 0x2a0) & temporal slice (table A + 0xc0, +0x5f0).
    // Sample (ix, iy) ONCE here and reuse for both bloom jitter and final output dither.
    uint frmWord = table_word(tabA, 192u);
    ByteAddressBuffer frmBuf = ResourceDescriptorHeap[min(frmWord, NULL_VIEW_SLOT)];
    const uint noiseLayer = frmBuf.Load(1520u + raw_shift(frmWord)) & 31u;
    Texture2DArray<float4> noiseTex = ResourceDescriptorHeap[view_slot(tabA, 672u)];
    const uint ix = uint(inp.svPos.x) & 63u;
    const uint iy = uint(inp.svPos.y) & 63u;
    const float noiseA = mad(noiseTex.Load(int4(ix, iy, noiseLayer, 0)).x, 2.0f, -1.0f);

    // Tonemapping path: 3D-LUT filmic pipeline vs legacy analytic curve.
    [branch]
    if (useTonemap3D)
    {
        // Local exposure bilateral grid (row 0x3c0).
        float localExp = 1.0f;
        float4 r3c0 = CB4(960);
        [branch]
        if (asuint(r3c0.x) != 0u)
        {
            float4 t40 = lutParamTex.Load(int3(4, 0, 0));
            const float EPS8 = 9.9999999392252902907785028219223e-09f;
            float logExp  = log2(inp.tc0.z);
            float logLuma = log2(EPS8 + luma);
            float logMin  = log2(EPS8 + t40.y);
            float logMax  = log2(EPS8 + t40.z);
            float logSum  = logExp + logLuma;
            float gridZ   = mad(0.96875f * (logLuma - logMin), rcp(max(EPS8, logMax - logMin)), 0.015625f);

            Texture3D<float4> gridTex = ResourceDescriptorHeap[view_slot(tabB, 1184u)];
            float2 grid = gridTex.Sample(s1, float3(uv, gridZ)).xy;
            Texture2D<float4> avgTex  = ResourceDescriptorHeap[view_slot(tabB, 928u)];
            float avgLog = avgTex.Sample(s1, uv).x;

            float bilat = (grid.y < 0.001000000047497451305389404296875f) ? avgLog : (grid.x * rcp(grid.y));
            float baseLog = mad(CB1(976), avgLog - bilat, bilat + logExp);
            float t1 = 2.4739310741424560546875f + baseLog;
            localExp = exp2(mad((t1 > 0.0f) ? r3c0.z : r3c0.y, t1,
                                mad(r3c0.w, logSum - baseLog, -2.4739310741424560546875f - logSum)));
        }

        // Bloom composite with blue-noise UV jitter.
        float2 r040 = CB2(64);
        float3 r520 = CB3(1312);

        uint cb520Base;
        ByteAddressBuffer cb520 = open_cbv(tabB, 1312u, cb520Base);
        float2 jitterScale = asfloat(cb520.Load2(min(cb520Base + 64u, RAW_MAX_OFFSET)));
        float noiseB = mad(noiseTex.Load(int4(iy, ix, noiseLayer, 0)).x, 2.0f, -1.0f);
        float2 bloomUV = mad(jitterScale * r040.y, float2(noiseA, noiseB), uv);

        Texture2D<float4> bloomTex = ResourceDescriptorHeap[view_slot(tabB, 1248u)];
        float3 bloomRGB = bloomTex.Sample(s2, bloomUV).rgb;

        color = mad(r040.x, expScale * bloomRGB, localExp * color);
        color = max(color * inp.tc0.z, 0.0f);

        // Optional pivot power curve (r520.y != 0).
        [branch]
        if (asuint(r520.y) != 0u)
        {
            float p = r510.w;
            [branch]
            if (p == 0.0f)
            {
                color = r520.xxx;
            }
            else
            {
                color = r520.x * exp2(p * log2(color * rcp(r520.x)));
            }
        }

        // Optional per-channel 1D pre-tonemap LUT (row 0x500).
        float3 r500 = CB3(1280);
        [branch]
        if (asuint(r500.x) != 0u)
        {
            float4 r530 = CB4(1328);
            float2 r540 = CB2(1344);
            Texture1D<float4> lut1d = ResourceDescriptorHeap[view_slot(tabB, 704u)];
            color.r = eval_lut1d(color.r, r530, r540, r500.yz, lut1d);
            color.g = eval_lut1d(color.g, r530, r540, r500.yz, lut1d);
            color.b = eval_lut1d(color.b, r530, r540, r500.yz, lut1d);
        }

        // Primary 3D color-grading LUT (table B + 0x240).
        float3 lutInput = select(isfinite(color), color, 0.0f);
        precise float3 lutLogInput = lutInput + 0.00310505204834043979644775390625f;
        float3 lutCoord1 = mad(0.069264076650142669677734375f,
                               safe_log2(lutLogInput),
                               0.5922052860260009765625f);
        Texture3D<float4> lut3d1 = ResourceDescriptorHeap[view_slot(tabB, 576u)];
        color = lut3d1.SampleLevel(s1, lutCoord1, 0.0f).rgb;

        // Optional depth-graded secondary & tertiary 3D LUTs (table B + 0x60).
        uint toneWord = table_word(tabB, 96u);
        uint toneShift = raw_shift(toneWord);
        ByteAddressBuffer toneBuf = ResourceDescriptorHeap[min(toneWord, NULL_VIEW_SLOT)];
        [branch]
        if (int(toneBuf.Load(toneShift)) >= 1)
        {
            // Linear depth is exclusively used inside this branch.
            float2 depthProj = CB2(8);
            Texture2D<float4> depthTex = ResourceDescriptorHeap[view_slot(tabB, 1024u)];
            float rawDepth = depthTex.SampleLevel(s0, uv, 0.0f).x;
            float linDepth = depthProj.x * rcp((depthProj.y + 1.0f) - rawDepth);

            Texture3D<float4> lut3d2 = ResourceDescriptorHeap[view_slot(tabB, 768u)];
            float3 lut2 = lut3d2.SampleLevel(s1, mad(0.96969699859619140625f, color, 0.01515151560306549072265625f), 0.0f).rgb;

            float4 toneFirst  = asfloat(toneBuf.Load4(16u + toneShift));
            float4 toneSecond = asfloat(toneBuf.Load4(32u + toneShift));
            float2 toneTail   = asfloat(toneBuf.Load2(48u + toneShift));

            float w1 = saturate(((linDepth < toneFirst.z)
                                 ? saturate((linDepth - toneFirst.x) * toneFirst.y)
                                 : saturate(mad(-toneFirst.w, linDepth - toneFirst.z, 1.0f)))
                                + toneSecond.x);
            color = mad(lut2 - color, w1, color);

            Texture2D<float4> maskTex = ResourceDescriptorHeap[view_slot(tabB, 1120u)];
            float3 maskRGB = maskTex.Sample(s1, uv).rgb;
            Texture3D<float4> lut3d3 = ResourceDescriptorHeap[view_slot(tabB, 192u)];
            float3 lut3 = lut3d3.SampleLevel(s1, mad(0.96969699859619140625f, color, 0.01515151560306549072265625f), 0.0f).rgb;

            float w2 = saturate(((linDepth < toneSecond.w)
                                 ? saturate((linDepth - toneSecond.y) * toneSecond.z)
                                 : saturate(mad(-toneTail.x, linDepth - toneSecond.w, 1.0f)))
                                + toneTail.y);
            float maskLuma = mad(0.072200000286102294921875f, maskRGB.b,
                                 mad(0.2125999927520751953125f, maskRGB.r,
                                     0.715200006961822509765625f * maskRGB.g));
            color = mad((lut3 - color) * w2, maskLuma, color);
        }

        // Final display 3D LUT (table B + 0x3e0).
        float invDim   = rcp(r520.z);
        float lutScale = (r520.z - 1.0f) * invDim;
        float lutBias  = 0.5f * invDim;
        float3 lutCoordF = mad(lutScale,
                               mad(0.071428574621677398681640625f,
                                   log2(mad(0.180000007152557373046875f,
                                            exp2(14.0f * (color - 0.4183773100376129150390625f)),
                                            1.0000000116860974230803549289703e-07f)),
                                   0.59508669376373291015625f),
                               lutBias);
        Texture3D<float4> lut3dF = ResourceDescriptorHeap[view_slot(tabB, 992u)];
        color = lut3dF.SampleLevel(s1, lutCoordF, 0.0f).rgb;
    }
    else
    {
        // Legacy auto-exposure computation (sunk here since autoExp is only used in !useTonemap3D).
        bool useAutoExpLut = (cb.Load(min(cbBase + 1040u, RAW_MAX_OFFSET)) != 0u);
        float2 expWeights;
        [branch]
        if (useAutoExpLut)
        {
            Buffer<float4> b0 = ResourceDescriptorHeap[view_slot(tabB, 0u)];
            expWeights = b0.Load(0u).xy;
        }
        else
        {
            expWeights = CB2(1000); // row 0x3e0 .zw
        }
        expWeights = saturate(expWeights);

        float autoExp = inp.tc0.z;
        [branch]
        if ((asuint(expWeights.x) | asuint(expWeights.y)) != 0u)
        {
            Texture2D<float4> avgTex = ResourceDescriptorHeap[view_slot(tabB, 256u)];
            float3 avgRGB = avgTex.Sample(s1, uv).rgb * expScale;
            float avgLuma = mad(0.07209999859333038330078125f, avgRGB.b,
                                mad(0.2125000059604644775390625f, avgRGB.r,
                                    0.7153999805450439453125f * avgRGB.g));
            float2 r430yz = CB2(1076);
            avgLuma = med3(avgLuma, r430yz.x, r430yz.y);

            float logAvg;
            float logPix;
            [branch]
            if (useAutoExpLut)
            {
                float4 r400 = CB4(1024);
                float logA = log2(r400.x * rcp(max(9.9999999747524270787835121154785e-07f, avgLuma)));
                float logP = log2(r400.x * rcp(max(9.9999999747524270787835121154785e-07f, luma)));
                [branch]
                if (asuint(r400.w) == 0u)
                {
                    float4 r3f0 = CB4(1008);
                    float invRange = rcp(r3f0.y - r3f0.x);
                    Texture1D<float4> lut1c0 = ResourceDescriptorHeap[view_slot(tabB, 448u)];
                    float lutA = med3(lut1c0.SampleLevel(s1, (med3(logA, r3f0.x, r3f0.y) - r3f0.x) * invRange, 0.0f).x, r3f0.z, r3f0.w);
                    float lutP = med3(lut1c0.SampleLevel(s1, (med3(logP, r3f0.x, r3f0.y) - r3f0.x) * invRange, 0.0f).x, r3f0.z, r3f0.w);
                    logAvg = mad(r400.y, lutA, logA);
                    logPix = mad(r400.y, lutP, logP);
                }
                else
                {
                    logAvg = mad(r400.y, r400.z, logA);
                    logPix = mad(r400.y, r400.z, logP);
                }
            }
            else
            {
                float4 r380 = CB4(896);
                float  r390 = CB1(912);
                logAvg = mad(r380.y, 0.693147182464599609375f * log2(r380.w + avgLuma), r380.z + mad(r390, avgLuma, -10.0f));
                logPix = mad(r380.y, 0.693147182464599609375f * log2(r380.w + luma),    r380.z + mad(r390, luma,    -10.0f));
            }

            float4 r420 = CB4(1056);
            float lo = min(r420.x, r420.y);
            float hi = max(r420.x, r420.y);
            float cA = clamp(logAvg, lo, hi);
            cA = clamp(r420.z + mad(r420.w, cA, cA), lo, hi);
            float e1 = mad(expWeights.x, cA - inp.tc1, inp.tc1);
            float cP = clamp(logPix, lo, hi);
            cP = clamp(r420.z + mad(r420.w, cP, cP), lo, hi);
            autoExp = exp2(mad(expWeights.y, cP - e1, e1));
        }

        // Legacy rational filmic curve (table B + 0x20).
        Buffer<float4> filmBuf = ResourceDescriptorHeap[view_slot(tabB, 32u)];
        float3 b0 = filmBuf.Load(0u).xyz;
        float4 b1 = filmBuf.Load(1u);
        float3 c = max(color * autoExp, 0.0f);
        float3 num = mad(mad(c, b0.x, b1.x), c, b1.y);
        float3 den = mad(mad(c, b0.x, b0.y), c, b1.z);
        color = saturate(mad(num, rcp(den), -b1.w) * b0.z);
    }

    // Secondary vignette / color overlay (row 0x220).
    const float4 r220 = CB4(544);
    [branch]
    if (asuint(r220.w) != 0u)
    {
        float4 r210 = CB4(528);
        float4 r230 = CB4(560);
        float4 r240 = CB4(576);
        float2 d = uv - r210.xy;
        float vx = r210.z * mad(r230.y, d.y, r230.x * d.x);
        float vy = r210.w * mad(r230.w, d.y, r230.z * d.x);
        float rad = saturate(mad(vx, vx, mad(vy, vy, -r240.x)) * r240.w);

        Texture1D<float4> vigTex = ResourceDescriptorHeap[view_slot(tabB, 160u)];
        float vigW = r220.w * vigTex.Sample(s1, rad).w;

        [branch]
        if (r240.z > 1.0f)
        {
            float3 c = color * rcp(r240.z + color);
            c = mad(clamp(r220.xyz, 0.0f, 0.5f) - c, vigW, c);
            color = (r240.z * c) * rcp(max(9.9999999747524270787835121154785e-07f, 1.0f - c));
        }
        else
        {
            color = mad(r220.xyz - color, vigW, color);
        }
    }

    // Output transfer CBV (table B + 0x500): optional sRGB encode when !useTonemap3D, plus SDR clamp flag at +0x0c.
    uint cb500Base;
    ByteAddressBuffer cb500 = open_cbv(tabB, 1280u, cb500Base);
    [branch]
    if (!useTonemap3D)
    {
        // Bytes +44..+59: .x = linSlope (0x2c), .y = gammaExp (0x30), .z = gammaScale (0x34), .w = gammaBias (0x38).
        float4 srgb = asfloat(cb500.Load4(min(cb500Base + 44u, RAW_MAX_OFFSET)));
        float3 linPart = srgb.x * color;
        float3 powPart = mad(exp2(srgb.y * log2(color)), srgb.z, -srgb.w);
        color = select(color < 0.003130800090730190277099609375f, linPart, powPart);
    }

    // Scotopic / low-light desaturation tint (rows 0x450, 0x460).
    const float2 r460 = CB2(1120);
    const float scotW = saturate(mad(lumaTerm, r460.x, r460.y));
    [branch]
    if (scotW > 0.0f)
    {
        const float4 r450 = CB4(1104);
        float lmsX = mad(0.1606999933719635009765625f, color.b,
                         mad(0.324400007724761962890625f, color.g, 0.514900028705596923828125f * color.r));
        float lmsY = max(mad(0.06419999897480010986328125f, color.b,
                             mad(0.67040002346038818359375f, color.g, 0.265399992465972900390625f * color.r)), 0.0f);
        float lmsZ = max(mad(0.85039997100830078125f, color.b,
                             mad(0.1247999966144561767578125f, color.g, 0.02480000071227550506591796875f * color.r)), 0.0f);
        float scotS = r450.w * (mad(mad(lmsZ + lmsY, rcp(max(0.00999999977648258209228515625f, lmsX)), 1.0f),
                                    1.33000004291534423828125f, -1.67999994754791259765625f) * lmsY);
        color = mad(mad(scotS, r450.xyz, -color), scotW, color);
    }

    // Optional lens / overlay texture blend (row 0x480 / 0x490, table B + 0x420).
    const float4 r480 = CB4(1152);
    [branch]
    if (asuint(r480.w) != 0u)
    {
        float4 r490 = CB4(1168);
        float2 dUV = uv - 0.5f;
        float invY = rcp(mad(r490.y - r490.x, uv.x, r490.x));
        float invX = rcp(mad(r490.z - r490.w, uv.y, r490.w));
        float2 ovUV = float2(mad(r480.z * dUV.x, invX, 0.5f - r480.x),
                             mad(r480.z * dUV.y, invY, 0.5f - r480.y));
        Texture2D<float4> ovTex = ResourceDescriptorHeap[view_slot(tabB, 1056u)];
        float3 ovRGB = ovTex.Sample(s1, ovUV).rgb;
        color = mad(r480.w, ovRGB - color, color);
    }

    // Output luminance, blue-noise dither (reusing noiseA), and SDR saturate.
    const float3 r180 = CB3(384);
    const float outLuma = mad(0.07209999859333038330078125f, color.b,
                              mad(0.2125000059604644775390625f, color.r,
                                  0.7153999805450439453125f * color.g));
    const bool isSDR = (cb500.Load(min(cb500Base + 12u, RAW_MAX_OFFSET)) == 0u);

    [branch]
    if (isSDR)
    {
        return float4(saturate(mad(r180, noiseA, color)), saturate(outLuma));
    }
    else
    {
        float triNoise = (1.0f - sqrt(1.0f - abs(noiseA))) * sign(noiseA);
        return float4(mad(r180, triNoise, color), outLuma);
    }
}
