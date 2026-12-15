#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <omp.h>
#include <string>
#include <vector>

constexpr float PI = 3.14159265358979323846f;
constexpr float TAU = 6.28318530717958647692f;
constexpr int FPS = 24;
constexpr float DURATION = 32.0f;
constexpr int TOTAL_FRAMES = 768;

struct Vec2 {
    float x, y;
    Vec2 operator+(const Vec2& o) const { return {x + o.x, y + o.y}; }
    Vec2 operator-(const Vec2& o) const { return {x - o.x, y - o.y}; }
    Vec2 operator*(float s) const { return {x * s, y * s}; }
};

struct Vec3 {
    float x, y, z;
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator-() const { return {-x, -y, -z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3 operator*(const Vec3& o) const { return {x * o.x, y * o.y, z * o.z}; }
    Vec3 operator/(float s) const { float inv = 1.0f / s; return {x * inv, y * inv, z * inv}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3& operator*=(float s) { x *= s; y *= s; z *= s; return *this; }
};

inline Vec3 operator*(float s, const Vec3& v) { return {s * v.x, s * v.y, s * v.z}; }
inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline float dot2(const Vec2& a, const Vec2& b) { return a.x * b.x + a.y * b.y; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length(const Vec3& v) { return std::sqrt(dot(v, v)); }
inline float length2(const Vec2& v) { return std::sqrt(dot2(v, v)); }
inline Vec3 normalize(const Vec3& v) {
    float l = length(v);
    return (l > 1e-8f) ? (v / l) : Vec3{0.0f, 1.0f, 0.0f};
}
inline float clampf(float v, float lo, float hi) { return std::max(lo, std::min(hi, v)); }
inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }
inline Vec3 mix3(const Vec3& a, const Vec3& b, float t) { return a + (b - a) * t; }
inline float smoothstep(float e0, float e1, float x) {
    float u = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return u * u * (3.0f - 2.0f * u);
}
inline float smin(float a, float b, float k) {
    float h = clampf(0.5f + 0.5f * (b - a) / k, 0.0f, 1.0f);
    return lerpf(b, a, h) - k * h * (1.0f - h);
}

// Fast deterministic hashes & noise
inline float hash12(float x, float y) {
    float h = std::sin(x * 127.1f + y * 311.7f) * 43758.5453123f;
    return h - std::floor(h);
}
inline float hash13(const Vec3& p) {
    float h = std::sin(dot(p, {127.1f, 311.7f, 74.7f})) * 43758.5453123f;
    return h - std::floor(h);
}
inline float noise3(const Vec3& p) {
    Vec3 i{std::floor(p.x), std::floor(p.y), std::floor(p.z)};
    Vec3 f{p.x - i.x, p.y - i.y, p.z - i.z};
    Vec3 u{f.x * f.x * (3.0f - 2.0f * f.x),
           f.y * f.y * (3.0f - 2.0f * f.y),
           f.z * f.z * (3.0f - 2.0f * f.z)};
    float n000 = hash13(i);
    float n100 = hash13(i + Vec3{1, 0, 0});
    float n010 = hash13(i + Vec3{0, 1, 0});
    float n110 = hash13(i + Vec3{1, 1, 0});
    float n001 = hash13(i + Vec3{0, 0, 1});
    float n101 = hash13(i + Vec3{1, 0, 1});
    float n011 = hash13(i + Vec3{0, 1, 1});
    float n111 = hash13(i + Vec3{1, 1, 1});
    float nx00 = lerpf(n000, n100, u.x);
    float nx10 = lerpf(n010, n110, u.x);
    float nx01 = lerpf(n001, n101, u.x);
    float nx11 = lerpf(n011, n111, u.x);
    float nxy0 = lerpf(nx00, nx10, u.y);
    float nxy1 = lerpf(nx01, nx11, u.y);
    return lerpf(nxy0, nxy1, u.z);
}
inline float fbm3(Vec3 p) {
    float v = 0.0f;
    float a = 0.5f;
    for (int i = 0; i < 4; ++i) {
        v += a * noise3(p);
        p = {p.x * 2.03f + 1.7f, p.y * 2.01f - 1.3f, p.z * 2.05f + 0.9f};
        a *= 0.5f;
    }
    return v;
}

// Non-uniform Hermite spline evaluation
template <typename T>
T evalHermite(const std::vector<float>& times, const std::vector<T>& pts, float t, bool clamp_end) {
    int n = static_cast<int>(times.size());
    if (t <= times.front()) return pts.front();
    if (t >= times.back()) return pts.back();
    int seg = 0;
    for (int i = 0; i < n - 1; ++i) {
        if (t < times[i + 1]) { seg = i; break; }
    }
    auto tangent = [&](int i) -> T {
        if (i == 0) return (pts[1] - pts[0]) * (1.0f / (times[1] - times[0]));
        if (i == n - 1) return clamp_end ? (pts[n - 1] * 0.0f) : ((pts[n - 1] - pts[n - 2]) * (1.0f / (times[n - 1] - times[n - 2])));
        float dt0 = times[i] - times[i - 1];
        float dt1 = times[i + 1] - times[i];
        T v0 = (pts[i] - pts[i - 1]) * (1.0f / dt0);
        T v1 = (pts[i + 1] - pts[i]) * (1.0f / dt1);
        return (v0 * dt1 + v1 * dt0) * (1.0f / (dt0 + dt1));
    };
    float h = times[seg + 1] - times[seg];
    float u = (t - times[seg]) / h;
    float u2 = u * u, u3 = u2 * u;
    T m0 = tangent(seg);
    T m1 = tangent(seg + 1);
    return pts[seg] * (2 * u3 - 3 * u2 + 1.0f) + m0 * ((u3 - 2 * u2 + u) * h) +
           pts[seg + 1] * (-2 * u3 + 3 * u2) + m1 * ((u3 - u2) * h);
}

// Camera and Actor Paths
struct CameraState {
    Vec3 pos, fwd, right, up;
    float tanHalfFov;
};

CameraState evalCamera(float t) {
    static const std::vector<float> times = {
        0.0f, 3.5f, 7.5f, 10.0f, 12.2f, 16.0f, 19.5f, 22.5f, 25.5f, 28.5f, 32.0f
    };
    static const std::vector<Vec3> positions = {
        { 0.0f,  48.0f, -55.0f},
        { 2.5f,  25.0f, -30.0f},
        { 0.0f,   3.6f, -10.5f},
        { 2.3f,   2.1f,  -3.2f},
        {-1.1f,   2.3f,   2.5f},
        { 0.5f,  12.0f,  20.0f},
        {-8.5f,  25.0f,  46.0f},
        {13.0f,  34.0f,  70.0f},
        { 3.0f,  56.0f, 102.0f},
        { 0.0f,  96.0f, 128.0f},
        { 0.0f, 108.0f, 135.0f}
    };
    static const std::vector<Vec3> targets = {
        {0.0f,  32.0f, -25.0f},
        {0.0f,   6.0f,  -8.0f},
        {0.0f,   0.55f,  0.0f},
        {0.0f,   0.65f,  0.0f},
        {0.0f,   2.7f,   8.2f},
        {0.0f,  15.0f,  32.0f},
        {3.5f,  28.0f,  74.0f},
        {1.5f,  37.5f,  92.0f},
        {0.0f,  68.0f, 130.0f},
        {0.0f,  91.5f, 178.0f},
        {0.0f, 101.5f, 185.0f}
    };
    static const std::vector<float> fovs = {
        58.0f, 54.0f, 46.0f, 42.0f, 45.0f, 50.0f, 52.0f, 50.0f, 54.0f, 48.0f, 45.0f
    };

    Vec3 pos = evalHermite(times, positions, t, true);
    Vec3 tgt = evalHermite(times, targets, t, true);
    float fov = evalHermite(times, fovs, t, true);

    Vec3 fwd = normalize(tgt - pos);
    // Gentle bank during city/whale sweep
    float roll = 0.045f * std::sin(clampf((t - 16.0f) / 10.0f, 0.0f, 1.0f) * PI);
    Vec3 worldUp{std::sin(roll), std::cos(roll), 0.0f};
    Vec3 right = normalize(cross(fwd, worldUp));
    Vec3 up = cross(right, fwd);
    return {pos, fwd, right, up, std::tan(0.5f * fov * PI / 180.0f)};
}

Vec3 butterflyPos(float t) {
    static const std::vector<float> bt = {10.5f, 12.2f, 14.0f, 16.0f, 18.5f};
    static const std::vector<Vec3> bp = {
        { 0.0f,  0.45f,  0.2f},
        { 0.0f,  2.65f,  7.6f},
        { 0.3f,  6.80f, 15.8f},
        { 0.1f, 14.80f, 29.5f},
        {-2.0f, 23.00f, 44.0f}
    };
    Vec3 p = evalHermite(bt, bp, t, false);
    p.y += 0.12f * std::sin(t * 6.5f);
    return p;
}

Vec3 whalePos(float t) {
    static const std::vector<float> wt = {16.0f, 19.5f, 22.5f, 25.5f, 28.0f};
    static const std::vector<Vec3> wp = {
        {10.0f, 24.0f,  52.0f},
        { 4.0f, 28.5f,  75.0f},
        { 1.5f, 38.0f,  95.0f},
        { 0.0f, 66.0f, 126.0f},
        {-4.0f, 92.0f, 158.0f}
    };
    return evalHermite(wt, wp, t, false);
}

// =========================================================================
// 1. Typography: "Gemini 4 Hydrogen" (15 glyphs, 162 exact segments)
// =========================================================================
struct Seg2D { float ax, ay, bx, by; };
struct GlyphMeta { float x0, x1; int start, count; };

static constexpr std::array<GlyphMeta, 15> G_META = {{
    {-5.3400f, -4.5800f,   0, 16},
    {-4.4400f, -3.8800f,  16, 15},
    {-3.7400f, -2.9400f,  31, 19},
    {-2.8000f, -2.6200f,  50,  2},
    {-2.4800f, -1.9400f,  52, 10},
    {-1.8000f, -1.6200f,  62,  2},
    {-1.1400f, -0.5200f,  64,  3},
    {-0.0400f,  0.6400f,  67,  3},
    { 0.7800f,  1.3200f,  70,  7},
    { 1.4600f,  2.0200f,  77, 15},
    { 2.1600f,  2.5400f,  92,  8},
    { 2.6800f,  3.2600f, 100, 14},
    { 3.4000f,  3.9600f, 114, 23},
    { 4.1000f,  4.6600f, 137, 15},
    { 4.8000f,  5.3400f, 152, 10}
}};

static constexpr std::array<Seg2D, 162> G_SEGS = {{
    {-4.6995f,0.4457f,-4.8049f,0.5593f}, {-4.8049f,0.5593f,-4.9346f,0.6087f}, {-4.9346f,0.6087f,-5.0683f,0.5860f}, {-5.0683f,0.5860f,-5.1850f,0.4949f},
    {-5.1850f,0.4949f,-5.2663f,0.3496f}, {-5.2663f,0.3496f,-5.2996f,0.1729f}, {-5.2996f,0.1729f,-5.2795f,-0.0073f}, {-5.2795f,-0.0073f,-5.2092f,-0.1629f},
    {-5.2092f,-0.1629f,-5.0998f,-0.2693f}, {-5.0998f,-0.2693f,-4.9685f,-0.3099f}, {-4.9685f,-0.3099f,-4.8358f,-0.2782f}, {-4.8358f,-0.2782f,-4.7226f,-0.1793f},
    {-4.7226f,-0.1793f,-4.6467f,-0.0287f}, {-4.6467f,-0.0287f,-4.6200f,0.1500f}, {-4.6200f,0.1500f,-4.9000f,0.1500f}, {-4.6200f,0.1500f,-4.6200f,-0.2700f},
    {-4.4000f,-0.0200f,-3.9200f,-0.0200f}, {-3.9200f,-0.0200f,-3.9391f,0.1011f}, {-3.9391f,0.1011f,-3.9933f,0.2030f}, {-3.9933f,0.2030f,-4.0740f,0.2694f},
    {-4.0740f,0.2694f,-4.1684f,0.2898f}, {-4.1684f,0.2898f,-4.2614f,0.2610f}, {-4.2614f,0.2610f,-4.3384f,0.1874f}, {-4.3384f,0.1874f,-4.3869f,0.0809f},
    {-4.3869f,0.0809f,-4.3994f,-0.0416f}, {-4.3994f,-0.0416f,-4.3738f,-0.1607f}, {-4.3738f,-0.1607f,-4.3143f,-0.2575f}, {-4.3143f,-0.2575f,-4.2302f,-0.3165f},
    {-4.2302f,-0.3165f,-4.1349f,-0.3283f}, {-4.1349f,-0.3283f,-4.0436f,-0.2911f}, {-4.0436f,-0.2911f,-3.9709f,-0.2109f}, {-3.6800f,-0.3300f,-3.6800f,0.2900f},
    {-3.3400f,0.1100f,-3.3529f,0.1789f}, {-3.3529f,0.1789f,-3.3898f,0.2373f}, {-3.3898f,0.2373f,-3.4449f,0.2763f}, {-3.4449f,0.2763f,-3.5100f,0.2900f},
    {-3.5100f,0.2900f,-3.5751f,0.2763f}, {-3.5751f,0.2763f,-3.6302f,0.2373f}, {-3.6302f,0.2373f,-3.6671f,0.1789f}, {-3.6671f,0.1789f,-3.6800f,0.1100f},
    {-3.3400f,0.1100f,-3.3400f,-0.3300f}, {-3.0000f,0.1100f,-3.0129f,0.1789f}, {-3.0129f,0.1789f,-3.0498f,0.2373f}, {-3.0498f,0.2373f,-3.1049f,0.2763f},
    {-3.1049f,0.2763f,-3.1700f,0.2900f}, {-3.1700f,0.2900f,-3.2351f,0.2763f}, {-3.2351f,0.2763f,-3.2902f,0.2373f}, {-3.2902f,0.2373f,-3.3271f,0.1789f},
    {-3.3271f,0.1789f,-3.3400f,0.1100f}, {-3.0000f,0.1100f,-3.0000f,-0.3300f}, {-2.7200f,-0.3300f,-2.7200f,0.2900f}, {-2.7200f,0.5000f,-2.7200f,0.5200f},
    {-2.4200f,-0.3300f,-2.4200f,0.2900f}, {-2.0200f,0.0900f,-2.0352f,0.1665f}, {-2.0352f,0.1665f,-2.0786f,0.2314f}, {-2.0786f,0.2314f,-2.1435f,0.2748f},
    {-2.1435f,0.2748f,-2.2200f,0.2900f}, {-2.2200f,0.2900f,-2.2965f,0.2748f}, {-2.2965f,0.2748f,-2.3614f,0.2314f}, {-2.3614f,0.2314f,-2.4048f,0.1665f},
    {-2.4048f,0.1665f,-2.4200f,0.0900f}, {-2.0200f,0.0900f,-2.0200f,-0.3300f}, {-1.7200f,-0.3300f,-1.7200f,0.2900f}, {-1.7200f,0.5000f,-1.7200f,0.5200f},
    {-0.7200f,-0.3300f,-0.7200f,0.6100f}, {-0.7200f,0.6100f,-1.1000f,-0.0700f}, {-1.1000f,-0.0700f,-0.5800f,-0.0700f}, {0.0400f,-0.3300f,0.0400f,0.6100f},
    {0.5400f,-0.3300f,0.5400f,0.6100f}, {0.0400f,0.1500f,0.5400f,0.1500f}, {0.8300f,0.2900f,1.0500f,-0.3100f}, {1.2700f,0.2900f,0.9800f,-0.5300f},
    {0.8726f,-0.6052f,0.9014f,-0.6100f}, {0.9014f,-0.6100f,0.9300f,-0.6042f}, {0.9300f,-0.6042f,0.9546f,-0.5885f}, {0.9546f,-0.5885f,0.9719f,-0.5651f},
    {0.9719f,-0.5651f,0.9797f,-0.5370f}, {1.9500f,-0.0200f,1.9282f,0.1145f}, {1.9282f,0.1145f,1.8672f,0.2224f}, {1.8672f,0.2224f,1.7790f,0.2822f},
    {1.7790f,0.2822f,1.6810f,0.2822f}, {1.6810f,0.2822f,1.5928f,0.2224f}, {1.5928f,0.2224f,1.5318f,0.1145f}, {1.5318f,0.1145f,1.5100f,-0.0200f},
    {1.5100f,-0.0200f,1.5318f,-0.1545f}, {1.5318f,-0.1545f,1.5928f,-0.2624f}, {1.5928f,-0.2624f,1.6810f,-0.3222f}, {1.6810f,-0.3222f,1.7790f,-0.3222f},
    {1.7790f,-0.3222f,1.8672f,-0.2624f}, {1.8672f,-0.2624f,1.9282f,-0.1545f}, {1.9282f,-0.1545f,1.9500f,-0.0200f}, {1.9500f,-0.3300f,1.9500f,0.6100f},
    {2.2200f,-0.3300f,2.2200f,0.2900f}, {2.5111f,0.2132f,2.4701f,0.2587f}, {2.4701f,0.2587f,2.4175f,0.2850f}, {2.4175f,0.2850f,2.3601f,0.2886f},
    {2.3601f,0.2886f,2.3052f,0.2691f}, {2.3052f,0.2691f,2.2600f,0.2291f}, {2.2600f,0.2291f,2.2303f,0.1737f}, {2.2303f,0.1737f,2.2200f,0.1100f},
    {3.1900f,-0.0200f,3.1672f,0.1145f}, {3.1672f,0.1145f,3.1034f,0.2224f}, {3.1034f,0.2224f,3.0112f,0.2822f}, {3.0112f,0.2822f,2.9088f,0.2822f},
    {2.9088f,0.2822f,2.8166f,0.2224f}, {2.8166f,0.2224f,2.7528f,0.1145f}, {2.7528f,0.1145f,2.7300f,-0.0200f}, {2.7300f,-0.0200f,2.7528f,-0.1545f},
    {2.7528f,-0.1545f,2.8166f,-0.2624f}, {2.8166f,-0.2624f,2.9088f,-0.3222f}, {2.9088f,-0.3222f,3.0112f,-0.3222f}, {3.0112f,-0.3222f,3.1034f,-0.2624f},
    {3.1034f,-0.2624f,3.1672f,-0.1545f}, {3.1672f,-0.1545f,3.1900f,-0.0200f}, {3.8900f,-0.0200f,3.8682f,0.1145f}, {3.8682f,0.1145f,3.8072f,0.2224f},
    {3.8072f,0.2224f,3.7190f,0.2822f}, {3.7190f,0.2822f,3.6210f,0.2822f}, {3.6210f,0.2822f,3.5328f,0.2224f}, {3.5328f,0.2224f,3.4718f,0.1145f},
    {3.4718f,0.1145f,3.4500f,-0.0200f}, {3.4500f,-0.0200f,3.4718f,-0.1545f}, {3.4718f,-0.1545f,3.5328f,-0.2624f}, {3.5328f,-0.2624f,3.6210f,-0.3222f},
    {3.6210f,-0.3222f,3.7190f,-0.3222f}, {3.7190f,-0.3222f,3.8072f,-0.2624f}, {3.8072f,-0.2624f,3.8682f,-0.1545f}, {3.8682f,-0.1545f,3.8900f,-0.0200f},
    {3.8900f,0.2900f,3.8900f,-0.4100f}, {3.4795f,-0.5100f,3.5249f,-0.5604f}, {3.5249f,-0.5604f,3.5858f,-0.5948f}, {3.5858f,-0.5948f,3.6556f,-0.6096f},
    {3.6556f,-0.6096f,3.7269f,-0.6032f}, {3.7269f,-0.6032f,3.7922f,-0.5763f}, {3.7922f,-0.5763f,3.8445f,-0.5318f}, {3.8445f,-0.5318f,3.8783f,-0.4743f},
    {3.8783f,-0.4743f,3.8900f,-0.4100f}, {4.1400f,-0.0200f,4.6200f,-0.0200f}, {4.6200f,-0.0200f,4.6009f,0.1011f}, {4.6009f,0.1011f,4.5467f,0.2030f},
    {4.5467f,0.2030f,4.4660f,0.2694f}, {4.4660f,0.2694f,4.3716f,0.2898f}, {4.3716f,0.2898f,4.2786f,0.2610f}, {4.2786f,0.2610f,4.2016f,0.1874f},
    {4.2016f,0.1874f,4.1531f,0.0809f}, {4.1531f,0.0809f,4.1406f,-0.0416f}, {4.1406f,-0.0416f,4.1662f,-0.1607f}, {4.1662f,-0.1607f,4.2257f,-0.2575f},
    {4.2257f,-0.2575f,4.3098f,-0.3165f}, {4.3098f,-0.3165f,4.4051f,-0.3283f}, {4.4051f,-0.3283f,4.4964f,-0.2911f}, {4.4964f,-0.2911f,4.5691f,-0.2109f},
    {4.8600f,-0.3300f,4.8600f,0.2900f}, {5.2600f,0.0900f,5.2448f,0.1665f}, {5.2448f,0.1665f,5.2014f,0.2314f}, {5.2014f,0.2314f,5.1365f,0.2748f},
    {5.1365f,0.2748f,5.0600f,0.2900f}, {5.0600f,0.2900f,4.9835f,0.2748f}, {4.9835f,0.2748f,4.9186f,0.2314f}, {4.9186f,0.2314f,4.8752f,0.1665f},
    {4.8752f,0.1665f,4.8600f,0.0900f}, {5.2600f,0.0900f,5.2600f,-0.3300f}
}};

inline float sdSegment2D(float px, float py, const Seg2D& s) {
    float pax = px - s.ax, pay = py - s.ay;
    float bax = s.bx - s.ax, bay = s.by - s.ay;
    float h = clampf((pax * bax + pay * bay) / (bax * bax + bay * bay + 1e-12f), 0.0f, 1.0f);
    float dx = pax - bax * h, dy = pay - bay * h;
    return std::sqrt(dx * dx + dy * dy);
}

float sdTypography(const Vec3& pLocal, float t) {
    // Scale 2.15 in world -> divide pLocal by 2.15
    constexpr float S = 2.15f;
    float px = pLocal.x / S;
    float py = pLocal.y / S;
    float pz = pLocal.z / S;
    float d2 = 1e6f;
    for (int g = 0; g < 15; ++g) {
        float appear = smoothstep(28.9f + g * 0.055f, 29.85f + g * 0.055f, t);
        if (appear <= 0.01f) continue;
        const auto& gm = G_META[g];
        if (px < gm.x0 - 0.35f || px > gm.x1 + 0.35f) {
            float dx = std::max(gm.x0 - px, px - gm.x1);
            d2 = std::min(d2, dx + 0.08f);
            continue;
        }
        float dg = 1e6f;
        for (int i = 0; i < gm.count; ++i) {
            dg = std::min(dg, sdSegment2D(px, py, G_SEGS[gm.start + i]));
        }
        float strokeR = 0.050f * appear;
        d2 = std::min(d2, dg - strokeR);
    }
    // Beveled 3D extrusion
    float halfDepth = 0.065f;
    float bevel = 0.018f;
    float d2c = d2 + bevel;
    float dz = std::fabs(pz) - halfDepth;
    float d3 = std::sqrt(std::max(d2c, 0.0f) * std::max(d2c, 0.0f) +
                         std::max(dz, 0.0f) * std::max(dz, 0.0f)) +
               std::min(std::max(d2c, dz), 0.0f) - bevel;
    return d3 * S;
}

// =========================================================================
// 2. Hero SDFs: Lotus, Butterfly, City Spires, Sky-Whale
// =========================================================================
float sdPetalTier(const Vec3& p, int nPetals, float radius, float len, float wid,
                  float thick, float tilt, float cup, float phaseOff) {
    float r = std::sqrt(p.x * p.x + p.z * p.z);
    float a = std::atan2(p.z, p.x) + phaseOff;
    float sector = TAU / static_cast<float>(nPetals);
    float af = std::fmod(a + 0.5f * sector + 10.0f * sector, sector) - 0.5f * sector;
    float px = r * std::cos(af) - radius;
    float pz = r * std::sin(af);
    float py = p.y;

    float c = std::cos(tilt), s = std::sin(tilt);
    float lu = c * px + s * py;
    float lv = -s * px + c * py;
    float lw = pz;

    float u = clampf(lu / len, 0.0f, 1.0f);
    float profile = std::sin(PI * std::pow(u, 0.62f)) * (1.0f - 0.18f * u * u);
    float halfW = wid * std::max(profile, 0.0f);
    float lvCurved = lv - cup * (lw * lw) - 0.14f * len * std::sin(PI * u) + 0.08f * len * (u * u * u);

    float du = std::max(-lu, lu - len);
    float dw = std::fabs(lw) - halfW;
    float d2 = std::sqrt(std::max(du, 0.0f) * std::max(du, 0.0f) +
                         std::max(dw, 0.0f) * std::max(dw, 0.0f)) +
               std::min(std::max(du, dw), 0.0f);
    float d = std::sqrt(std::max(d2, 0.0f) * std::max(d2, 0.0f) + lvCurved * lvCurved) - thick;
    return d * 0.55f;
}

void sdLotus(const Vec3& p, float bloom, float& dPetal, float& dStamen) {
    float d1 = sdPetalTier(p - Vec3{0.0f, 0.05f, 0.0f}, 10, 0.16f, 1.55f, 0.42f, 0.025f,
                           (65.0f - 46.0f * bloom) * PI / 180.0f, 0.50f, 0.0f);
    float d2 = sdPetalTier(p - Vec3{0.0f, 0.09f, 0.0f}, 8, 0.13f, 1.25f, 0.35f, 0.024f,
                           (76.0f - 40.0f * bloom) * PI / 180.0f, 0.70f, 0.39f);
    float d3 = sdPetalTier(p - Vec3{0.0f, 0.13f, 0.0f}, 6, 0.09f, 0.90f, 0.27f, 0.022f,
                           (85.0f - 30.0f * bloom) * PI / 180.0f, 0.90f, 0.20f);
    dPetal = std::min(d1, std::min(d2, d3));
    dStamen = length(p - Vec3{0.0f, 0.24f, 0.0f}) - (0.22f + 0.05f * bloom);
}

float sdButterfly(const Vec3& p, float flapAngle) {
    // Scale up slightly (1.25x) for clear cinematic presence
    constexpr float BS = 1.25f;
    float ax = std::fabs(p.x) / BS;
    float py = p.y / BS;
    float pz = p.z / BS;

    float rBody = 0.032f * (1.0f - 0.55f * clampf(std::fabs(pz) / 0.34f, 0.0f, 1.0f));
    float dBody = std::max(std::sqrt(ax * ax + py * py) - rBody, std::fabs(pz) - 0.30f);

    float cf = std::cos(flapAngle), sf = std::sin(flapAngle);
    float wx = cf * (ax - 0.025f) + sf * py;
    float wy = -sf * (ax - 0.025f) + cf * py;
    float wz = pz;

    float fu = (wx - 0.28f) / 0.32f;
    float fv = (wz - 0.14f - 0.28f * (wx / 0.62f)) / 0.22f;
    float df2 = std::max((std::sqrt(fu * fu + fv * fv) - 1.0f) * 0.22f, -wx);
    float dFore = std::sqrt(std::max(df2, 0.0f) * std::max(df2, 0.0f) +
                            (wy - 0.015f * std::sin(wx * 6.0f)) * (wy - 0.015f * std::sin(wx * 6.0f))) - 0.010f;

    float hu = (wx - 0.19f) / 0.22f;
    float hv = (wz + 0.16f + 0.14f * (wx / 0.42f)) / 0.20f;
    float dh2 = std::max((std::sqrt(hu * hu + hv * hv) - 1.0f) * 0.18f, -wx);
    float dHind = std::sqrt(std::max(dh2, 0.0f) * std::max(dh2, 0.0f) +
                            (wy - 0.01f * std::sin(wx * 6.0f)) * (wy - 0.01f * std::sin(wx * 6.0f))) - 0.009f;

    return std::min(dBody, std::min(dFore, dHind)) * 0.7f * BS;
}

float sdWhale(const Vec3& pWorld, float phase) {
    // Whale scaled 1.35x (~20 units long)
    constexpr float WS = 1.35f;
    float px = pWorld.x / WS, py = pWorld.y / WS, pz = pWorld.z / WS;

    float tailFlex = clampf((4.5f - pz) / 12.5f, 0.0f, 1.0f);
    float wave = 0.72f * std::pow(tailFlex, 1.6f) * std::sin(phase - pz * 0.42f);
    float wy = py - wave;

    float zc = clampf(pz, -7.5f, 7.2f);
    float u = (7.2f - zc) / 14.7f;
    float s_u = std::sin(PI * std::pow(u, 0.54f));
    float rx = 1.65f * s_u * (1.0f - 0.58f * u) + 0.14f;
    float ry = 1.45f * s_u * (1.0f - 0.52f * u) + 0.12f;
    float ex = px / rx, ey = wy / ry;
    float dBody = (std::sqrt(ex * ex + ey * ey) - 1.0f) * std::min(rx, ry) * 0.85f;
    dBody = std::max(dBody, std::max(pz - 7.2f, -7.5f - pz));

    // Sweeping tapered pectoral fins
    float ax = std::fabs(px);
    float finFlap = 0.30f * std::sin(phase - 0.8f);
    float fu = clampf((ax - 1.0f) / 4.6f, 0.0f, 1.0f);
    float fzCenter = 1.8f - 2.9f * std::pow(fu, 1.15f);
    float fyCenter = -0.35f - 0.55f * fu + finFlap * fu;
    float finChord = 1.08f * std::sin(PI * (0.12f + 0.88f * (1.0f - fu))) * (1.0f - 0.55f * fu * fu);
    float finDx = std::max(1.0f - ax, ax - 5.6f);
    float finDz = std::fabs(pz - fzCenter) - std::max(finChord, 0.02f);
    float finD2 = std::sqrt(std::max(finDx, 0.0f) * std::max(finDx, 0.0f) +
                            std::max(finDz, 0.0f) * std::max(finDz, 0.0f)) +
                  std::min(std::max(finDx, finDz), 0.0f);
    float dFin = std::sqrt(std::max(finD2, 0.0f) * std::max(finD2, 0.0f) +
                           (wy - fyCenter) * (wy - fyCenter)) - (0.11f * (1.0f - 0.65f * fu) + 0.025f);

    // Crescent horizontal tail fluke
    float tu = clampf(ax / 3.3f, 0.0f, 1.0f);
    float tzCenter = -6.95f - 1.15f * std::pow(tu, 1.2f);
    float flukeChord = 1.18f * (1.0f - 0.82f * tu * tu) * std::sin(PI * (0.25f + 0.75f * (1.0f - tu)));
    float flukeDx = ax - 3.3f;
    float flukeDz = std::fabs(pz - tzCenter) - std::max(flukeChord, 0.02f);
    float flukeD2 = std::sqrt(std::max(flukeDx, 0.0f) * std::max(flukeDx, 0.0f) +
                              std::max(flukeDz, 0.0f) * std::max(flukeDz, 0.0f)) +
                    std::min(std::max(flukeDx, flukeDz), 0.0f);
    float dFluke = std::sqrt(std::max(flukeD2, 0.0f) * std::max(flukeD2, 0.0f) + wy * wy) -
                   (0.10f * (1.0f - 0.6f * tu) + 0.02f);

    // Dorsal fin
    float du = clampf((-1.2f - pz) / 1.8f, 0.0f, 1.0f);
    float dDorsal = std::sqrt((px / 0.16f) * (px / 0.16f) +
                              ((wy - 0.85f * std::sin(PI * du)) / 0.85f) * ((wy - 0.85f * std::sin(PI * du)) / 0.85f)) - 0.65f;
    dDorsal = std::max(dDorsal * 0.25f, std::max(pz + 1.2f, -3.2f - pz));

    float d = smin(dBody, dFin, 0.35f);
    d = smin(d, dFluke, 0.25f);
    d = smin(d, dDorsal, 0.18f);
    return d * 0.65f * WS;
}

// Brushed-Ivory & Reflective Glass City Spires (Domain Repeated XZ)
struct SpireHit {
    float dist;
    float height;
    float cellHash;
};

SpireHit sdCitySpires(const Vec3& p) {
    constexpr float CELL = 16.0f;
    float ix = std::floor(p.x / CELL);
    float iz = std::floor(p.z / CELL);
    float cx = (ix + 0.5f) * CELL;
    float cz = (iz + 0.5f) * CELL;
    float lx = p.x - cx;
    float lz = p.z - cz;

    float h = hash12(ix, iz);
    float spireH = 20.0f + 24.0f * h;
    if (std::fabs(cx) < 12.0f) spireH = 12.0f + 7.0f * h; // grand aerial corridor

    // Tapered chamfered octagonal/box spire with upper setback crown
    float u = clampf(p.y / spireH, 0.0f, 1.0f);
    float w = 2.45f * (1.0f - 0.35f * u) - 0.35f * smoothstep(0.68f, 0.74f, u);
    float ax = std::fabs(lx), az = std::fabs(lz);
    float dBox = std::max(ax - w, az - w);
    float dCham = (ax + az) * 0.7071f - w * 1.28f;
    float dCross = std::max(dBox, dCham);
    float d = std::max(dCross, p.y - spireH);

    // Keep safe step across cell boundary
    float edgeDist = 0.5f * CELL - std::max(ax, az) + 1.2f;
    return {std::min(d, edgeDist), spireH, h};
}

// =========================================================================
// 3. Analytic & Atmospheric Sky, Stars, Nebula, Clouds, Earth, Ocean
// =========================================================================
Vec3 sunDirection(float t) {
    // Low golden-hour sun during Act 3, orbital sunrise behind Earth limb in Act 4
    Vec3 nightMoon = normalize({0.35f, 0.55f, 0.75f});
    Vec3 goldenSun = normalize({-0.55f, 0.24f, 0.80f});
    Vec3 orbitSun  = normalize({0.42f, 0.14f, 0.90f});
    if (t < 12.0f) return nightMoon;
    if (t < 24.0f) return normalize(mix3(nightMoon, goldenSun, smoothstep(12.0f, 17.5f, t)));
    return normalize(mix3(goldenSun, orbitSun, smoothstep(24.0f, 29.0f, t)));
}

Vec3 starfield(const Vec3& rd, float strength) {
    if (strength <= 0.001f) return {0.0f, 0.0f, 0.0f};
    Vec3 col{0.0f, 0.0f, 0.0f};
    // Two crisp procedural star layers
    for (int layer = 0; layer < 2; ++layer) {
        float scale = (layer == 0) ? 140.0f : 260.0f;
        Vec3 p = rd * scale;
        Vec3 id{std::floor(p.x), std::floor(p.y), std::floor(p.z)};
        Vec3 f{p.x - id.x - 0.5f, p.y - id.y - 0.5f, p.z - id.z - 0.5f};
        float h = hash13(id);
        if (h > 0.945f) {
            float d = length(f);
            float brightness = std::exp(-d * d * (layer == 0 ? 34.0f : 48.0f)) * ((h - 0.945f) / 0.055f);
            float temp = hash13(id + Vec3{17.0f, 3.0f, 9.0f});
            Vec3 tint = mix3({0.78f, 0.88f, 1.08f}, {1.12f, 0.92f, 0.65f}, temp);
            col += tint * brightness * (layer == 0 ? 1.45f : 0.85f);
        }
    }
    return col * strength;
}

Vec3 evaluateSkyAndNebula(const Vec3& ro, const Vec3& rd, float t) {
    // Altitude & timeline blending across Acts 1..4
    float goldenFactor = smoothstep(12.5f, 17.5f, t) * (1.0f - smoothstep(24.2f, 28.5f, t));
    float spaceFactor = 1.0f - goldenFactor * 0.92f;
    float starVis = clampf(spaceFactor * smoothstep(-0.08f, 0.15f, rd.y + (t > 24.0f ? 0.35f : 0.0f)), 0.0f, 1.0f);

    // Base deep obsidian-indigo sky
    float horizon = std::pow(1.0f - clampf(std::fabs(rd.y), 0.0f, 1.0f), 4.0f);
    Vec3 nightZenith{0.012f, 0.018f, 0.052f};
    Vec3 nightHorizon{0.045f, 0.075f, 0.165f};
    Vec3 nightSky = mix3(nightZenith, nightHorizon, horizon * 0.7f);

    // Warm golden-hour twilight sky (Act 3)
    Vec3 sunDir = sunDirection(t);
    float sunCos = std::max(dot(rd, sunDir), 0.0f);
    Vec3 goldZenith{0.11f, 0.21f, 0.42f};
    Vec3 goldHorizon{0.85f, 0.56f, 0.30f};
    Vec3 daySky = mix3(goldZenith, goldHorizon, std::pow(1.0f - clampf(rd.y, 0.0f, 1.0f), 2.4f));
    daySky += Vec3{1.15f, 0.78f, 0.38f} * std::pow(sunCos, 10.0f) * 0.65f;
    daySky += Vec3{2.4f, 1.85f, 1.15f} * std::pow(sunCos, 160.0f) * 0.9f;

    Vec3 col = mix3(nightSky, daySky, goldenFactor);

    // Volumetric deep-space Nebula (Act 1 & high orbit)
    float nebVis = (1.0f - smoothstep(6.0f, 14.0f, t)) * 0.95f + smoothstep(25.5f, 29.0f, t) * 0.42f;
    if (nebVis > 0.01f && rd.y > -0.35f) {
        Vec3 np = rd * 3.2f + Vec3{0.15f * t * 0.08f, 0.4f, -0.3f};
        float n1 = fbm3(np);
        float n2 = fbm3(np * 1.9f + Vec3{3.1f, -2.2f, 1.7f});
        float dust = smoothstep(0.38f, 0.82f, n1 * 0.65f + n2 * 0.35f);
        float core = smoothstep(0.55f, 0.92f, n2);
        Vec3 indigoMist{0.08f, 0.13f, 0.34f};
        Vec3 goldDust{0.92f, 0.58f, 0.22f};
        Vec3 nebCol = mix3(indigoMist, goldDust, core * 0.85f) * dust;
        // Extra 3D parallax swirl during Act 1 descent
        if (t < 8.5f) {
            float nebFade = 1.0f - smoothstep(3.5f, 8.2f, t);
            float swirl = fbm3(ro * 0.035f + rd * 2.4f);
            nebCol += Vec3{0.85f, 0.55f, 0.24f} * smoothstep(0.45f, 0.85f, swirl) * nebFade * 0.65f;
        }
        col += nebCol * nebVis;
    }

    // Crisp stars
    col += starfield(rd, starVis);

    // Moon disc in Act 1-2
    if (t < 15.0f) {
        float moonFade = 1.0f - smoothstep(11.0f, 15.0f, t);
        float mDot = dot(rd, sunDir);
        float moonHalo = std::pow(std::max(mDot, 0.0f), 32.0f) * 0.35f;
        float moonDisc = smoothstep(0.9985f, 0.9992f, mDot);
        col += (Vec3{0.55f, 0.72f, 1.0f} * moonHalo + Vec3{1.4f, 1.45f, 1.55f} * moonDisc) * moonFade;
    }

    // Golden-hour volumetric cloud layer (y in [13, 36], Act 2->3->4)
    float cloudVis = smoothstep(11.5f, 15.5f, t) * (1.0f - smoothstep(25.5f, 29.0f, t));
    if (cloudVis > 0.01f && std::fabs(rd.y) > 0.015f) {
        float tMid = (21.0f - ro.y) / rd.y;
        if (tMid > 0.0f && tMid < 220.0f) {
            Vec3 cp = ro + rd * tMid;
            float dens = 0.0f;
            Vec3 cAccum{0.0f, 0.0f, 0.0f};
            float trans = 1.0f;
            for (int i = 0; i < 4; ++i) {
                float hLayer = 15.0f + i * 5.2f;
                float tt = (hLayer - ro.y) / rd.y;
                if (tt > 0.5f && tt < 200.0f) {
                    Vec3 p = ro + rd * tt;
                    float n = fbm3({p.x * 0.045f + 0.1f * i, p.z * 0.045f - t * 0.02f, float(i) * 1.3f});
                    float d = smoothstep(0.46f, 0.78f, n) * (1.0f - smoothstep(90.0f, 200.0f, tt));
                    float hg = 0.35f + 0.65f * std::pow(sunCos, 5.0f);
                    Vec3 cloudTint = mix3({0.48f, 0.44f, 0.52f}, {1.18f, 0.82f, 0.48f}, hg);
                    cAccum += cloudTint * d * trans * 0.55f;
                    trans *= (1.0f - d * 0.45f);
                    dens += d;
                }
            }
            col = col * mix3({1.0f, 1.0f, 1.0f}, {trans, trans, trans}, cloudVis) + cAccum * cloudVis;
        }
    }

    return col;
}

// Analytic Orbital Earth & Rayleigh Atmosphere (Act 4, t > 24.5s)
Vec3 evaluateEarth(const Vec3& ro, const Vec3& rd, float t, const Vec3& bgSky) {
    float earthVis = smoothstep(24.5f, 27.5f, t);
    if (earthVis <= 0.001f) return bgSky;

    constexpr float R_E = 3800.0f;
    constexpr float R_A = 3848.0f;
    const Vec3 earthC{0.0f, -R_E, 145.0f};
    Vec3 oc = ro - earthC;
    float b = dot(oc, rd);
    float cE = dot(oc, oc) - R_E * R_E;
    float cA = dot(oc, oc) - R_A * R_A;

    float discA = b * b - cA;
    if (discA < 0.0f) return bgSky;

    float tA0 = std::max(0.0f, -b - std::sqrt(discA));
    float tA1 = -b + std::sqrt(discA);
    if (tA1 <= 0.0f) return bgSky;

    Vec3 sunDir = sunDirection(t);
    Vec3 col = bgSky;

    float discE = b * b - cE;
    if (discE >= 0.0f && (-b - std::sqrt(discE)) > 0.0f) {
        float tE = -b - std::sqrt(discE);
        Vec3 p = ro + rd * tE;
        Vec3 n = normalize(p - earthC);
        float ndl = dot(n, sunDir);
        float sunLit = smoothstep(-0.12f, 0.25f, ndl);
        float twilight = smoothstep(-0.18f, 0.02f, ndl) * (1.0f - smoothstep(0.02f, 0.25f, ndl));

        // Procedural Earth geography & cloud swirls
        Vec3 sp = n * 18.0f;
        float cont = fbm3(sp + Vec3{1.4f, 0.2f, -2.1f});
        float landMask = smoothstep(0.51f, 0.56f, cont);
        Vec3 oceanCol{0.025f, 0.095f, 0.28f};
        Vec3 landCol = mix3({0.14f, 0.22f, 0.14f}, {0.36f, 0.30f, 0.22f}, smoothstep(0.55f, 0.72f, cont));
        Vec3 surf = mix3(oceanCol, landCol, landMask);

        float clouds = smoothstep(0.47f, 0.72f, fbm3(sp * 1.85f + Vec3{0.0f, 0.0f, t * 0.015f}));
        surf = mix3(surf, {0.92f, 0.94f, 0.98f}, clouds * 0.72f);

        // Specular ocean glint
        Vec3 h = normalize(sunDir - rd);
        float spec = std::pow(std::max(dot(n, h), 0.0f), 42.0f) * (1.0f - landMask) * (1.0f - clouds * 0.7f);

        Vec3 earthCol = surf * (0.04f + 1.15f * sunLit) +
                        Vec3{1.1f, 0.48f, 0.18f} * twilight * 0.45f +
                        Vec3{1.4f, 1.15f, 0.85f} * spec * sunLit * 0.55f;

        // Atmospheric aerial haze along curved limb
        float fresnel = std::pow(1.0f - std::max(dot(n, -rd), 0.0f), 3.2f);
        Vec3 rayleigh{0.28f, 0.62f, 1.18f};
        earthCol = mix3(earthCol, rayleigh * (0.25f + 0.95f * sunLit), fresnel * 0.78f);
        col = mix3(bgSky, earthCol, earthVis);
    } else {
        // Grazing Rayleigh-blue atmospheric arc above the horizon
        Vec3 midP = ro + rd * (0.5f * (tA0 + tA1));
        float alt = length(midP - earthC) - R_E;
        float limb = std::exp(-std::max(alt, 0.0f) * 0.095f);
        Vec3 nMid = normalize(midP - earthC);
        float sunLit = smoothstep(-0.18f, 0.25f, dot(nMid, sunDir));
        float sunHalo = std::pow(std::max(dot(rd, sunDir), 0.0f), 8.0f);
        Vec3 atmoCol = mix3({0.20f, 0.52f, 1.15f}, {1.25f, 0.75f, 0.38f}, sunHalo * 0.65f);
        col += atmoCol * limb * (0.18f + 1.1f * sunLit) * earthVis * 0.95f;
    }
    return col;
}

// =========================================================================
// 4. Closest-Point-on-Ray Luminous Motes (Lotus lift-off & Starlight Text)
// =========================================================================
Vec3 evaluateMotes(const Vec3& ro, const Vec3& rd, float t) {
    Vec3 glow{0.0f, 0.0f, 0.0f};
    // Act 2: Golden light motes lifting from Lotus heart toward Butterfly
    if (t > 9.0f && t < 16.5f) {
        float vis = smoothstep(9.0f, 10.2f, t) * (1.0f - smoothstep(14.2f, 16.5f, t));
        Vec3 bPos = butterflyPos(t);
        for (int i = 0; i < 24; ++i) {
            float fi = static_cast<float>(i);
            float phase = fi * 1.73f;
            float u = clampf((t - 9.4f - 0.12f * (i % 8)) / 3.2f, 0.0f, 1.0f);
            float angle = phase + t * (1.2f + 0.15f * (i % 5));
            float rad = lerpf(0.25f, 0.85f, std::sin(u * PI)) * (0.6f + 0.4f * hash12(fi, 3.0f));
            Vec3 origin{0.0f, 0.35f, 0.0f};
            Vec3 center = mix3(origin, bPos, smoothstep(0.0f, 1.0f, u));
            Vec3 mp = center + Vec3{rad * std::cos(angle), 0.25f * std::sin(t * 2.5f + phase) + u * 0.4f, rad * std::sin(angle)};

            Vec3 toM = mp - ro;
            float proj = dot(toM, rd);
            if (proj > 0.2f && proj < 22.0f) {
                Vec3 closest = ro + rd * proj;
                float d = length(mp - closest);
                float size = 0.032f + 0.015f * std::sin(t * 5.0f + phase);
                float core = std::exp(-d * d / (size * size));
                float halo = std::exp(-d / (size * 4.5f)) * 0.25f;
                glow += Vec3{1.35f, 0.92f, 0.36f} * (core + halo) * vis;
            }
        }
    }

    // Act 4: Coalescing starlight motes forming "Gemini 4 Hydrogen"
    if (t > 28.0f) {
        float converge = smoothstep(28.0f, 30.8f, t);
        float fadeOut = 1.0f - smoothstep(30.4f, 31.8f, t);
        if (fadeOut > 0.01f) {
            const Vec3 textCenter{0.0f, 106.819f, 161.775f};
            for (int i = 0; i < 30; ++i) {
                float fi = static_cast<float>(i);
                float gx = -10.5f + 21.0f * (fi / 29.0f);
                float gy = 0.6f * std::sin(fi * 2.1f);
                Vec3 targetPt = textCenter + Vec3{gx, gy, 0.0f};
                Vec3 startPt = targetPt + Vec3{4.5f * std::sin(fi * 3.7f), 5.5f * std::cos(fi * 2.3f) + 2.5f, 6.0f * std::sin(fi * 1.3f)};
                Vec3 mp = mix3(startPt, targetPt, converge);
                Vec3 toM = mp - ro;
                float proj = dot(toM, rd);
                if (proj > 1.0f) {
                    float d = length(mp - (ro + rd * proj));
                    float e = std::exp(-d * d * 18.0f) + 0.2f * std::exp(-d * 3.5f);
                    glow += Vec3{1.25f, 1.05f, 0.72f} * e * fadeOut * 0.85f;
                }
            }
        }
    }
    return glow;
}

// =========================================================================
// 5. Full Frame Ray Trace + Raymarch + Shading
// =========================================================================
Vec3 traceScene(const Vec3& ro, const Vec3& rd, float t) {
    Vec3 col = evaluateSkyAndNebula(ro, rd, t);
    col = evaluateEarth(ro, rd, t, col);

    Vec3 sunDir = sunDirection(t);
    float maxDist = 240.0f;

    // 1) Analytic Moonlit Ocean Plane (y = 0, active in Acts 1 & 2)
    float oceanVis = 1.0f - smoothstep(14.5f, 18.5f, t);
    float tOcean = -1.0f;
    if (oceanVis > 0.01f && rd.y < -0.0008f && ro.y > 0.05f) {
        float cand = -ro.y / rd.y;
        if (cand > 0.05f && cand < maxDist) {
            tOcean = cand;
            maxDist = cand;
        }
    }

    // 2) Lotus Bounding Sphere (center (0, 0.55, 0), r = 2.6, active t < 15.0)
    float hitDist = maxDist;
    int hitMat = 0; // 0=sky/ocean, 1=lotusPetal, 2=lotusStamen, 3=butterfly, 4=city, 5=whale, 6=text
    Vec3 hitPos{0, 0, 0};
    Vec3 hitNrm{0, 1, 0};
    float hitExtra = 0.0f;

    if (t > 4.0f && t < 15.0f) {
        const Vec3 lc{0.0f, 0.55f, 0.0f};
        Vec3 oc = ro - lc;
        float b = dot(oc, rd);
        float c = dot(oc, oc) - 2.6f * 2.6f;
        float disc = b * b - c;
        if (disc > 0.0f) {
            float t0 = std::max(0.05f, -b - std::sqrt(disc));
            float t1 = std::min(hitDist, -b + std::sqrt(disc));
            if (t0 < t1) {
                float bloom = smoothstep(7.2f, 10.6f, t);
                float tm = t0;
                for (int s = 0; s < 52; ++s) {
                    Vec3 p = ro + rd * tm;
                    float dp, ds;
                    sdLotus(p, bloom, dp, ds);
                    float d = std::min(dp, ds);
                    if (d < 0.004f) {
                        hitDist = tm;
                        hitPos = p;
                        hitMat = (ds < dp) ? 2 : 1;
                        break;
                    }
                    tm += std::max(d, 0.003f);
                    if (tm > t1) break;
                }
            }
        }
    }

    // 3) 3D Butterfly Bounding Sphere (active t in [10.4, 18.8])
    Vec3 bPos{0, 0, 0}, bFwd{0, 0, 1}, bRight{1, 0, 0}, bUp{0, 1, 0};
    if (t > 10.4f && t < 18.8f) {
        bPos = butterflyPos(t);
        bFwd = normalize(butterflyPos(t + 0.05f) - butterflyPos(t - 0.05f));
        bRight = normalize(cross(bFwd, {0.0f, 1.0f, 0.0f}));
        bUp = cross(bRight, bFwd);

        Vec3 oc = ro - bPos;
        float b = dot(oc, rd);
        float c = dot(oc, oc) - 1.35f * 1.35f;
        float disc = b * b - c;
        if (disc > 0.0f) {
            float t0 = std::max(0.05f, -b - std::sqrt(disc));
            float t1 = std::min(hitDist, -b + std::sqrt(disc));
            if (t0 < t1) {
                float flap = 0.62f * std::sin(t * 17.0f) + 0.14f;
                float tm = t0;
                for (int s = 0; s < 44; ++s) {
                    Vec3 pw = ro + rd * tm - bPos;
                    Vec3 pl{dot(pw, bRight), dot(pw, bUp), dot(pw, bFwd)};
                    float d = sdButterfly(pl, flap);
                    if (d < 0.003f) {
                        hitDist = tm;
                        hitPos = ro + rd * tm;
                        hitMat = 3;
                        break;
                    }
                    tm += std::max(d, 0.002f);
                    if (tm > t1) break;
                }
            }
        }
    }

    // 4) Brushed-Ivory & Glass City Spires AABB (active t in [13.5, 27.0])
    if (t > 13.5f && t < 27.0f) {
        // Box: x in [-64, 64], y in [0, 46], z in [36, 120]
        auto slab = [](float roC, float rdC, float bmin, float bmax, float& tmin, float& tmax) {
            float inv = 1.0f / (std::fabs(rdC) > 1e-6f ? rdC : 1e-6f);
            float tA = (bmin - roC) * inv;
            float tB = (bmax - roC) * inv;
            if (tA > tB) std::swap(tA, tB);
            tmin = std::max(tmin, tA);
            tmax = std::min(tmax, tB);
        };
        float t0 = 0.2f, t1 = hitDist;
        slab(ro.x, rd.x, -64.0f, 64.0f, t0, t1);
        slab(ro.y, rd.y,   0.0f, 46.0f, t0, t1);
        slab(ro.z, rd.z,  36.0f, 120.0f, t0, t1);
        if (t0 < t1) {
            float tm = t0;
            for (int s = 0; s < 54; ++s) {
                Vec3 p = ro + rd * tm;
                SpireHit sh = sdCitySpires(p);
                if (sh.dist < 0.03f) {
                    hitDist = tm;
                    hitPos = p;
                    hitMat = 4;
                    hitExtra = sh.cellHash;
                    break;
                }
                tm += std::max(sh.dist * 0.85f, 0.04f);
                if (tm > t1) break;
            }
        }
    }

    // 5) Colossal Sky-Whale Bounding Sphere (active t in [16.0, 27.8])
    Vec3 wPos{0, 0, 0}, wFwd{0, 0, 1}, wRight{1, 0, 0}, wUp{0, 1, 0};
    float wPhase = t * 2.15f;
    if (t > 16.0f && t < 27.8f) {
        wPos = whalePos(t);
        wFwd = normalize(whalePos(t + 0.1f) - whalePos(t - 0.1f));
        wRight = normalize(cross(wFwd, {0.0f, 1.0f, 0.0f}));
        wUp = cross(wRight, wFwd);

        Vec3 oc = ro - wPos;
        float b = dot(oc, rd);
        float c = dot(oc, oc) - 13.5f * 13.5f;
        float disc = b * b - c;
        if (disc > 0.0f) {
            float t0 = std::max(0.2f, -b - std::sqrt(disc));
            float t1 = std::min(hitDist, -b + std::sqrt(disc));
            if (t0 < t1) {
                float tm = t0;
                for (int s = 0; s < 52; ++s) {
                    Vec3 pw = ro + rd * tm - wPos;
                    Vec3 pl{dot(pw, wRight), dot(pw, wUp), dot(pw, wFwd)};
                    float d = sdWhale(pl, wPhase);
                    if (d < 0.025f) {
                        hitDist = tm;
                        hitPos = ro + rd * tm;
                        hitMat = 5;
                        break;
                    }
                    tm += std::max(d, 0.02f);
                    if (tm > t1) break;
                }
            }
        }
    }

    // 6) Crisp Beveled 3D SDF Typography "Gemini 4 Hydrogen" (t > 28.6)
    const Vec3 textCenter{0.0f, 106.819f, 161.775f};
    const Vec3 textFwd = normalize(Vec3{0.0f, 101.5f, 185.0f} - Vec3{0.0f, 108.0f, 135.0f});
    const Vec3 textRight = normalize(cross(textFwd, {0.0f, 1.0f, 0.0f}));
    const Vec3 textUp = cross(textRight, textFwd);
    if (t > 28.6f) {
        // Bounding sphere r = 12.2 around textCenter
        Vec3 oc = ro - textCenter;
        float b = dot(oc, rd);
        float c = dot(oc, oc) - 12.4f * 12.4f;
        float disc = b * b - c;
        if (disc > 0.0f) {
            float t0 = std::max(1.0f, -b - std::sqrt(disc));
            float t1 = std::min(hitDist, -b + std::sqrt(disc));
            if (t0 < t1) {
                float tm = t0;
                for (int s = 0; s < 44; ++s) {
                    Vec3 pw = ro + rd * tm - textCenter;
                    Vec3 pl{dot(pw, textRight), dot(pw, textUp), dot(pw, textFwd)};
                    if (std::fabs(pl.y) > 2.2f || std::fabs(pl.z) > 1.2f) {
                        float skip = std::max(std::fabs(pl.y) - 1.8f, std::fabs(pl.z) - 0.6f);
                        tm += std::max(skip * 0.6f, 0.05f);
                        if (tm > t1) break;
                        continue;
                    }
                    float d = sdTypography(pl, t);
                    if (d < 0.008f) {
                        hitDist = tm;
                        hitPos = ro + rd * tm;
                        hitMat = 6;
                        break;
                    }
                    tm += std::max(d * 0.85f, 0.008f);
                    if (tm > t1) break;
                }
            }
        }
    }

    // ==================== SHADING ====================
    if (hitMat == 0 && tOcean > 0.0f && oceanVis > 0.01f) {
        // Shade reflective moonlit ocean plane
        Vec3 p = ro + rd * tOcean;
        float rCenter = std::sqrt(p.x * p.x + p.z * p.z);
        float bloomRipple = smoothstep(6.8f, 11.5f, t) * std::sin(rCenter * 4.5f - t * 3.8f) * std::exp(-rCenter * 0.14f) * 0.035f;
        float nx = 0.032f * std::cos(p.x * 0.85f + t * 1.1f) * std::sin(p.z * 0.7f - t * 0.8f)
                 + 0.016f * std::cos(p.x * 2.1f - p.z * 1.7f + t * 1.7f)
                 + bloomRipple * (p.x / (rCenter + 0.1f));
        float nz = 0.032f * std::sin(p.x * 0.7f + t * 0.9f) * std::cos(p.z * 0.95f + t * 1.2f)
                 + 0.016f * std::sin(p.x * 1.6f + p.z * 2.3f - t * 1.5f)
                 + bloomRipple * (p.z / (rCenter + 0.1f));
        Vec3 n = normalize({-nx, 1.0f, -nz});

        Vec3 reflDir = normalize(rd - 2.0f * dot(rd, n) * n);
        reflDir.y = std::max(reflDir.y, 0.015f);
        Vec3 reflSky = evaluateSkyAndNebula(p, reflDir, t);

        float fresnel = 0.04f + 0.96f * std::pow(1.0f - std::max(dot(n, -rd), 0.0f), 4.5f);
        Vec3 deepWater{0.015f, 0.032f, 0.075f};
        Vec3 waterCol = mix3(deepWater, reflSky * 0.95f, fresnel);

        // Specular moonlight path on ripples
        Vec3 h = normalize(sunDir - rd);
        float moonSpec = std::pow(std::max(dot(n, h), 0.0f), 140.0f);
        waterCol += Vec3{0.85f, 0.96f, 1.25f} * moonSpec * (1.0f - smoothstep(11.0f, 15.0f, t));

        // Warm golden reflection from Luminous Lotus on surrounding ripples
        float lotusWarm = smoothstep(6.2f, 9.5f, t) * (1.0f - smoothstep(12.5f, 15.5f, t));
        float lotusDist = std::sqrt(p.x * p.x + p.z * p.z);
        waterCol += Vec3{1.15f, 0.74f, 0.28f} * std::exp(-lotusDist * 0.48f) * (0.45f + 0.55f * fresnel) * lotusWarm;

        float fog = 1.0f - std::exp(-tOcean * 0.0085f);
        col = mix3(col, mix3(waterCol, col, fog), oceanVis);
    } else if (hitMat == 1 || hitMat == 2) {
        // Luminous Lotus shading
        float bloom = smoothstep(7.2f, 10.6f, t);
        auto mapL = [&](const Vec3& q) {
            float dp, ds; sdLotus(q, bloom, dp, ds); return std::min(dp, ds);
        };
        float e = 0.004f;
        Vec3 n = normalize({
            mapL(hitPos + Vec3{e, 0, 0}) - mapL(hitPos - Vec3{e, 0, 0}),
            mapL(hitPos + Vec3{0, e, 0}) - mapL(hitPos - Vec3{0, e, 0}),
            mapL(hitPos + Vec3{0, 0, e}) - mapL(hitPos - Vec3{0, 0, e})
        });
        float diff = std::max(dot(n, sunDir), 0.0f);
        float rim = std::pow(1.0f - std::max(dot(n, -rd), 0.0f), 2.5f);
        float rHeart = length(hitPos - Vec3{0.0f, 0.24f, 0.0f});
        float sss = std::exp(-rHeart * 1.35f) * (0.45f + 0.65f * bloom);
        if (hitMat == 2) {
            col = Vec3{1.65f, 1.12f, 0.36f} * (0.75f + 0.55f * diff) + Vec3{0.9f, 0.7f, 0.3f} * rim * 0.5f;
        } else {
            Vec3 basePearl{0.62f, 0.72f, 0.86f};
            Vec3 warmGold{1.32f, 0.84f, 0.34f};
            col = basePearl * (0.28f + 0.55f * diff) + warmGold * sss + Vec3{0.95f, 0.88f, 0.72f} * rim * 0.42f;
        }
    } else if (hitMat == 3) {
        // 3D Butterfly shading with amber-gold veins
        float flap = 0.62f * std::sin(t * 17.0f) + 0.14f;
        auto mapB = [&](const Vec3& q) {
            Vec3 pw = q - bPos;
            return sdButterfly({dot(pw, bRight), dot(pw, bUp), dot(pw, bFwd)}, flap);
        };
        float e = 0.004f;
        Vec3 n = normalize({
            mapB(hitPos + Vec3{e, 0, 0}) - mapB(hitPos - Vec3{e, 0, 0}),
            mapB(hitPos + Vec3{0, e, 0}) - mapB(hitPos - Vec3{0, e, 0}),
            mapB(hitPos + Vec3{0, 0, e}) - mapB(hitPos - Vec3{0, 0, e})
        });
        Vec3 pw = hitPos - bPos;
        Vec3 pl{dot(pw, bRight), dot(pw, bUp), dot(pw, bFwd)};
        float ax = std::fabs(pl.x);
        float vein = std::exp(-std::fabs(std::sin(ax * 18.0f + pl.z * 11.0f)) * 5.2f);
        float margin = smoothstep(0.45f, 0.72f, ax);
        float diff = std::max(dot(n, sunDir), 0.0f);
        float rim = std::pow(1.0f - std::max(dot(n, -rd), 0.0f), 2.2f);
        Vec3 wingBase = mix3({0.14f, 0.19f, 0.34f}, {0.82f, 0.68f, 0.42f}, margin);
        Vec3 amberVein{1.45f, 0.92f, 0.30f};
        col = wingBase * (0.35f + 0.75f * diff) + amberVein * (vein * 0.85f + rim * 0.45f);
    } else if (hitMat == 4) {
        // Brushed-Ivory & Reflective Glass City Spires
        float e = 0.025f;
        Vec3 n = normalize({
            sdCitySpires(hitPos + Vec3{e, 0, 0}).dist - sdCitySpires(hitPos - Vec3{e, 0, 0}).dist,
            sdCitySpires(hitPos + Vec3{0, e, 0}).dist - sdCitySpires(hitPos - Vec3{0, e, 0}).dist,
            sdCitySpires(hitPos + Vec3{0, 0, e}).dist - sdCitySpires(hitPos - Vec3{0, 0, e}).dist
        });
        float band = std::sin(hitPos.y * 2.2f);
        bool isGlass = (band > -0.15f);
        float diff = std::max(dot(n, sunDir), 0.0f);
        Vec3 reflDir = normalize(rd - 2.0f * dot(rd, n) * n);
        Vec3 refl = evaluateSkyAndNebula(hitPos, reflDir, t);
        float fresnel = 0.12f + 0.88f * std::pow(1.0f - std::max(dot(n, -rd), 0.0f), 3.5f);

        Vec3 ivory{0.84f, 0.80f, 0.73f};
        Vec3 glassTint{0.58f, 0.68f, 0.78f};
        Vec3 surfCol = isGlass
            ? mix3(glassTint * (0.25f + 0.5f * diff), refl * 1.05f, fresnel)
            : ivory * (0.32f + 0.85f * diff) + Vec3{0.25f, 0.22f, 0.18f} * fresnel;

        // Warm sunlit facade rim & atmospheric golden haze
        float fog = 1.0f - std::exp(-hitDist * 0.0085f);
        col = mix3(surfCol, col, fog);
    } else if (hitMat == 5) {
        // Colossal Sky-Whale shading
        auto mapW = [&](const Vec3& q) {
            Vec3 pw = q - wPos;
            return sdWhale({dot(pw, wRight), dot(pw, wUp), dot(pw, wFwd)}, wPhase);
        };
        float e = 0.03f;
        Vec3 n = normalize({
            mapW(hitPos + Vec3{e, 0, 0}) - mapW(hitPos - Vec3{e, 0, 0}),
            mapW(hitPos + Vec3{0, e, 0}) - mapW(hitPos - Vec3{0, e, 0}),
            mapW(hitPos + Vec3{0, 0, e}) - mapW(hitPos - Vec3{0, 0, e})
        });
        float diff = std::max(dot(n, sunDir), 0.0f);
        float fresnel = std::pow(1.0f - std::max(dot(n, -rd), 0.0f), 2.8f);
        float belly = smoothstep(0.28f, -0.48f, dot(n, wUp));
        Vec3 slateBack{0.22f, 0.29f, 0.42f};
        Vec3 pearlBelly{0.92f, 0.88f, 0.80f};
        Vec3 base = mix3(slateBack, pearlBelly, belly);
        // Subtle bioluminescent golden flecks along flanks
        float flecks = smoothstep(0.76f, 0.92f, noise3(hitPos * 0.85f)) * (1.0f - belly * 0.5f);
        Vec3 surfCol = base * (0.34f + 0.92f * diff) +
                       Vec3{1.15f, 0.82f, 0.36f} * (fresnel * 0.55f + flecks * 0.65f);
        float fog = 1.0f - std::exp(-hitDist * 0.0045f);
        col = mix3(surfCol, col, fog);
    } else if (hitMat == 6) {
        // Crisp Beveled 3D SDF Typography "Gemini 4 Hydrogen"
        auto mapT = [&](const Vec3& q) {
            Vec3 pw = q - textCenter;
            return sdTypography({dot(pw, textRight), dot(pw, textUp), dot(pw, textFwd)}, t);
        };
        float e = 0.008f;
        Vec3 n = normalize({
            mapT(hitPos + Vec3{e, 0, 0}) - mapT(hitPos - Vec3{e, 0, 0}),
            mapT(hitPos + Vec3{0, e, 0}) - mapT(hitPos - Vec3{0, e, 0}),
            mapT(hitPos + Vec3{0, 0, e}) - mapT(hitPos - Vec3{0, 0, e})
        });
        float reveal = smoothstep(28.9f, 30.5f, t);
        Vec3 lightKey = normalize({0.45f, 0.55f, -0.70f});
        float diff = std::max(dot(n, lightKey), 0.0f);
        Vec3 h = normalize(lightKey - rd);
        float spec = std::pow(std::max(dot(n, h), 0.0f), 48.0f);
        float rim = std::pow(1.0f - std::max(dot(n, -rd), 0.0f), 2.5f);
        Vec3 platinum{0.92f, 0.94f, 0.98f};
        Vec3 warmGold{1.35f, 1.05f, 0.56f};
        col = (platinum * (0.45f + 0.65f * diff) + warmGold * (0.38f + 0.85f * spec + 0.55f * rim)) * reveal;
    }

    // Golden-hour volumetric sunbeams streaming past spires & Sky-Whale in Act 3
    if (t > 16.0f && t < 26.5f) {
        float beamVis = smoothstep(16.0f, 18.5f, t) * (1.0f - smoothstep(24.0f, 26.5f, t));
        float sunAlign = std::pow(std::max(dot(rd, sunDir), 0.0f), 6.0f);
        float shafts = 0.5f + 0.5f * std::sin(rd.x * 16.0f + rd.y * 8.0f + t * 0.35f);
        col += Vec3{1.15f, 0.78f, 0.38f} * sunAlign * shafts * beamVis * 0.24f;
    }

    // Add luminous motes (Lotus lift-off & Typography starlight coalescence)
    col += evaluateMotes(ro, rd, t);
    return col;
}

// =========================================================================
// 6. Post-Processing: Soft Bloom + ACES Filmic + 1-LSB Dithering
// =========================================================================
inline Vec3 acesFilmic(const Vec3& x) {
    auto f = [](float v) {
        return clampf((v * (2.51f * v + 0.03f)) / (v * (2.43f * v + 0.59f) + 0.14f), 0.0f, 1.0f);
    };
    return {f(x.x), f(x.y), f(x.z)};
}

int main(int argc, char** argv) {
    int W = 1280, H = 720;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--preview") == 0) { W = 640; H = 360; }
        else if (std::strcmp(argv[i], "--final") == 0) { W = 1280; H = 720; }
    }

    std::string cmd = "ffmpeg -y -f rawvideo -pix_fmt rgb24 -s " +
                      std::to_string(W) + "x" + std::to_string(H) +
                      " -r 24 -i - -c:v libx264 -preset fast -crf 17 -pix_fmt yuv420p video_only.mp4";
    FILE* pipe = popen(cmd.c_str(), "w");
    if (!pipe) {
        std::fprintf(stderr, "Failed to open ffmpeg pipe\n");
        return 1;
    }

    std::vector<Vec3> hdr(W * H);
    const int BW = W / 4, BH = H / 4;
    std::vector<Vec3> bloomA(BW * BH), bloomB(BW * BH);
    std::vector<uint8_t> rgb(W * H * 3);

    const float aspect = static_cast<float>(W) / static_cast<float>(H);
    constexpr float SHUTTER = 0.45f / static_cast<float>(FPS);

    // 7-tap separable Gaussian kernel weights
    constexpr float kW[7] = {0.035f, 0.085f, 0.165f, 0.430f, 0.165f, 0.085f, 0.035f};

    for (int frame = 0; frame < TOTAL_FRAMES; ++frame) {
        float tCenter = (static_cast<float>(frame) + 0.5f) / static_cast<float>(FPS);
        float masterFade = smoothstep(0.0f, 0.45f, tCenter) * (1.0f - smoothstep(31.3f, 32.0f, tCenter));

        #pragma omp parallel for schedule(dynamic, 16)
        for (int y = 0; y < H; ++y) {
            float ndcY = 1.0f - 2.0f * (static_cast<float>(y) + 0.5f) / static_cast<float>(H);
            for (int x = 0; x < W; ++x) {
                float ndcX = (2.0f * (static_cast<float>(x) + 0.5f) / static_cast<float>(W) - 1.0f) * aspect;
                float j = hash12(static_cast<float>(x) + 13.0f * (frame & 63), static_cast<float>(y) + 7.0f * (frame & 31));

                Vec3 accum{0.0f, 0.0f, 0.0f};
                constexpr int MB_SAMPLES = 2;
                for (int s = 0; s < MB_SAMPLES; ++s) {
                    float sub = (static_cast<float>(s) + j) / static_cast<float>(MB_SAMPLES) - 0.5f;
                    float ts = clampf(tCenter + sub * SHUTTER, 0.0f, DURATION);
                    CameraState cam = evalCamera(ts);
                    Vec3 rd = normalize(cam.fwd + cam.right * (ndcX * cam.tanHalfFov) + cam.up * (ndcY * cam.tanHalfFov));
                    accum += traceScene(cam.pos, rd, ts);
                }
                hdr[y * W + x] = accum * (masterFade / static_cast<float>(MB_SAMPLES));
            }
        }

        // Quarter-res bright-pass downsample for soft bloom
        #pragma omp parallel for schedule(static)
        for (int by = 0; by < BH; ++by) {
            for (int bx = 0; bx < BW; ++bx) {
                Vec3 sum{0.0f, 0.0f, 0.0f};
                for (int dy = 0; dy < 4; ++dy) {
                    int sy = by * 4 + dy;
                    for (int dx = 0; dx < 4; ++dx) {
                        int sx = bx * 4 + dx;
                        const Vec3& c = hdr[sy * W + sx];
                        float lum = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
                        float excess = std::max(lum - 0.72f, 0.0f) / (lum + 1e-4f);
                        sum += c * excess;
                    }
                }
                bloomA[by * BW + bx] = sum * (1.0f / 16.0f);
            }
        }

        // Two-pass separable blur (2 iterations for wide soft filmic halo)
        for (int pass = 0; pass < 2; ++pass) {
            int stride = (pass == 0) ? 1 : 2;
            #pragma omp parallel for schedule(static)
            for (int by = 0; by < BH; ++by) {
                for (int bx = 0; bx < BW; ++bx) {
                    Vec3 acc{0.0f, 0.0f, 0.0f};
                    for (int k = -3; k <= 3; ++k) {
                        int sx = clampf(bx + k * stride, 0, BW - 1);
                        acc += bloomA[by * BW + sx] * kW[k + 3];
                    }
                    bloomB[by * BW + bx] = acc;
                }
            }
            #pragma omp parallel for schedule(static)
            for (int by = 0; by < BH; ++by) {
                for (int bx = 0; bx < BW; ++bx) {
                    Vec3 acc{0.0f, 0.0f, 0.0f};
                    for (int k = -3; k <= 3; ++k) {
                        int sy = clampf(by + k * stride, 0, BH - 1);
                        acc += bloomB[sy * BW + bx] * kW[k + 3];
                    }
                    bloomA[by * BW + bx] = acc;
                }
            }
        }

        // Composite bloom + ACES Filmic + Gamma + 1-LSB TPDF Dithering
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < H; ++y) {
            float fy = (static_cast<float>(y) + 0.5f) * 0.25f - 0.5f;
            int y0 = clampf(static_cast<int>(std::floor(fy)), 0, BH - 1);
            int y1 = std::min(y0 + 1, BH - 1);
            float ty = clampf(fy - y0, 0.0f, 1.0f);
            for (int x = 0; x < W; ++x) {
                float fx = (static_cast<float>(x) + 0.5f) * 0.25f - 0.5f;
                int x0 = clampf(static_cast<int>(std::floor(fx)), 0, BW - 1);
                int x1 = std::min(x0 + 1, BW - 1);
                float tx = clampf(fx - x0, 0.0f, 1.0f);

                Vec3 b0 = mix3(bloomA[y0 * BW + x0], bloomA[y0 * BW + x1], tx);
                Vec3 b1 = mix3(bloomA[y1 * BW + x0], bloomA[y1 * BW + x1], tx);
                Vec3 bloom = mix3(b0, b1, ty);

                Vec3 c = hdr[y * W + x] + bloom * 0.48f;
                c = acesFilmic(c * 1.12f);

                // Subtle edge vignette
                float vx = (static_cast<float>(x) / W - 0.5f) * 2.0f;
                float vy = (static_cast<float>(y) / H - 0.5f) * 2.0f;
                float vig = 1.0f - 0.14f * (vx * vx + vy * vy);
                c *= vig;

                // Gamma 2.2 + 1-LSB TPDF dithering
                float r1 = hash12(static_cast<float>(x) + frame * 17.0f, static_cast<float>(y));
                float r2 = hash12(static_cast<float>(x), static_cast<float>(y) + frame * 31.0f);
                float dither = (r1 - r2) / 255.0f;

                float r = clampf(std::pow(std::max(c.x, 0.0f), 1.0f / 2.2f) + dither, 0.0f, 1.0f);
                float g = clampf(std::pow(std::max(c.y, 0.0f), 1.0f / 2.2f) + dither, 0.0f, 1.0f);
                float b = clampf(std::pow(std::max(c.z, 0.0f), 1.0f / 2.2f) + dither, 0.0f, 1.0f);

                size_t idx = static_cast<size_t>(y * W + x) * 3;
                rgb[idx + 0] = static_cast<uint8_t>(r * 255.0f + 0.5f);
                rgb[idx + 1] = static_cast<uint8_t>(g * 255.0f + 0.5f);
                rgb[idx + 2] = static_cast<uint8_t>(b * 255.0f + 0.5f);
            }
        }

        std::fwrite(rgb.data(), 1, rgb.size(), pipe);
        if (frame % 48 == 0) {
            std::fprintf(stderr, "Rendered frame %d / %d (%.1f%%)\n", frame, TOTAL_FRAMES, 100.0f * frame / TOTAL_FRAMES);
        }
    }

    int rc = pclose(pipe);
    std::fprintf(stderr, "Finished encoding video_only.mp4 (status=%d)\n", rc);
    return (rc == 0) ? 0 : 1;
}