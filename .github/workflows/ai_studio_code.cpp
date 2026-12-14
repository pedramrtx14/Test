// zamzam.cpp — Elite Commercial Software Raymarcher for "Zamzam Lemonade"
// Pure C++20 + OpenMP, piping raw RGB24 directly to FFmpeg.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include <omp.h>

#ifdef _WIN32
  #define POPEN_FN _popen
  #define PCLOSE_FN _pclose
  #define POPEN_MODE "wb"
#else
  #define POPEN_FN popen
  #define PCLOSE_FN pclose
  #define POPEN_MODE "w"
#endif

namespace zamzam {

// ============================================================================
// 1. MATH PRIMITIVES & FAST DETERMINISTIC HASHES
// ============================================================================
constexpr float PI = 3.14159265358979323846f;
constexpr float TAU = 6.28318530717958647692f;
constexpr float DEG2RAD = PI / 180.0f;

inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline int clampi(int x, int lo, int hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline float lerpf(float a, float b, float t) {
    return a + (b - a) * t;
}

inline float smoothstep(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline float smootherstep(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

inline float smin(float a, float b, float k) {
    float h = clampf(0.5f + 0.5f * (b - a) / k, 0.0f, 1.0f);
    return lerpf(b, a, h) - k * h * (1.0f - h);
}

inline float smax(float a, float b, float k) {
    return -smin(-a, -b, k);
}

struct Vec2 {
    float x = 0.0f, y = 0.0f;
    constexpr Vec2() = default;
    constexpr Vec2(float x_, float y_) : x(x_), y(y_) {}
    constexpr Vec2 operator+(const Vec2& o) const { return {x + o.x, y + o.y}; }
    constexpr Vec2 operator-(const Vec2& o) const { return {x - o.x, y - o.y}; }
    constexpr Vec2 operator*(float s) const { return {x * s, y * s}; }
    constexpr Vec2 operator/(float s) const { return {x / s, y / s}; }
};

inline float dot(const Vec2& a, const Vec2& b) { return a.x * b.x + a.y * b.y; }
inline float length(const Vec2& a) { return std::sqrt(a.x * a.x + a.y * a.y); }

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    constexpr Vec3() = default;
    constexpr explicit Vec3(float v) : x(v), y(v), z(v) {}
    constexpr Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    constexpr Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    constexpr Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    constexpr Vec3 operator-() const { return {-x, -y, -z}; }
    constexpr Vec3 operator*(const Vec3& o) const { return {x * o.x, y * o.y, z * o.z}; }
    constexpr Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    constexpr Vec3 operator/(float s) const { return {x / s, y / s, z / s}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3& operator*=(const Vec3& o) { x *= o.x; y *= o.y; z *= o.z; return *this; }
    Vec3& operator*=(float s) { x *= s; y *= s; z *= s; return *this; }
};

inline constexpr Vec3 operator*(float s, const Vec3& v) { return v * s; }
inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length(const Vec3& v) { return std::sqrt(dot(v, v)); }
inline Vec3 normalize(const Vec3& v) {
    float l = length(v);
    return l > 1e-8f ? v / l : Vec3(0.0f, 1.0f, 0.0f);
}
inline Vec3 lerp(const Vec3& a, const Vec3& b, float t) { return a + (b - a) * t; }
inline Vec3 expv(const Vec3& v) { return {std::exp(v.x), std::exp(v.y), std::exp(v.z)}; }
inline Vec3 powv(const Vec3& v, float p) {
    return {std::pow(std::max(v.x, 0.0f), p), std::pow(std::max(v.y, 0.0f), p), std::pow(std::max(v.z, 0.0f), p)};
}
inline Vec3 clampv(const Vec3& v, float lo, float hi) {
    return {clampf(v.x, lo, hi), clampf(v.y, lo, hi), clampf(v.z, lo, hi)};
}
inline float luminance(const Vec3& c) {
    return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}
inline Vec3 reflectVec(const Vec3& I, const Vec3& N) {
    return I - N * (2.0f * dot(I, N));
}
inline bool refractVec(const Vec3& I, const Vec3& N, float eta, Vec3& out) {
    float cosi = clampf(-dot(I, N), -1.0f, 1.0f);
    float k = 1.0f - eta * eta * (1.0f - cosi * cosi);
    if (k < 0.0f) return false;
    out = normalize(I * eta + N * (eta * cosi - std::sqrt(k)));
    return true;
}
inline float fresnelSchlick(float cosTheta, float f0) {
    float m = clampf(1.0f - cosTheta, 0.0f, 1.0f);
    float m2 = m * m;
    return f0 + (1.0f - f0) * (m2 * m2 * m);
}

struct Mat3 {
    Vec3 c0, c1, c2; // columns
    Vec3 mulTranspose(const Vec3& v) const {
        return {dot(c0, v), dot(c1, v), dot(c2, v)};
    }
    Vec3 mul(const Vec3& v) const {
        return c0 * v.x + c1 * v.y + c2 * v.z;
    }
};

inline Mat3 rotationEuler(float yaw, float pitch, float roll) {
    float cy = std::cos(yaw), sy = std::sin(yaw);
    float cp = std::cos(pitch), sp = std::sin(pitch);
    float cr = std::cos(roll), sr = std::sin(roll);
    // Y * X * Z
    Vec3 c0(cy * cr + sy * sp * sr, cp * sr, -sy * cr + cy * sp * sr);
    Vec3 c1(-cy * sr + sy * sp * cr, cp * cr, sy * sr + cy * sp * cr);
    Vec3 c2(sy * cp, -sp, cy * cp);
    return {c0, c1, c2};
}

// Fast deterministic integer/float hashes
inline float hash12(float x, float y) {
    float h = std::sin(x * 127.1f + y * 311.7f) * 43758.5453123f;
    return h - std::floor(h);
}

inline Vec2 hash22(int ix, int iy) {
    uint32_t n = static_cast<uint32_t>(ix) * 374761393u + static_cast<uint32_t>(iy) * 668265263u;
    n = (n ^ (n >> 13)) * 1274126177u;
    n ^= (n >> 16);
    float fx = static_cast<float>(n & 0xFFFFu) / 65535.0f;
    float fy = static_cast<float>((n >> 16) & 0xFFFFu) / 65535.0f;
    return {fx, fy};
}

inline Vec3 hash33(int ix, int iy, int iz) {
    uint32_t n = static_cast<uint32_t>(ix) * 73856093u ^
                 static_cast<uint32_t>(iy) * 19349663u ^
                 static_cast<uint32_t>(iz) * 83492791u;
    n = (n ^ (n >> 13)) * 1274126177u;
    n ^= (n >> 16);
    float a = static_cast<float>(n & 0x3FFu) / 1023.0f;
    float b = static_cast<float>((n >> 10) & 0x3FFu) / 1023.0f;
    float c = static_cast<float>((n >> 20) & 0x3FFu) / 1023.0f;
    return {a, b, c};
}

inline float noise3(const Vec3& p) {
    int ix = static_cast<int>(std::floor(p.x));
    int iy = static_cast<int>(std::floor(p.y));
    int iz = static_cast<int>(std::floor(p.z));
    float fx = p.x - ix, fy = p.y - iy, fz = p.z - iz;
    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uy = fy * fy * (3.0f - 2.0f * fy);
    float uz = fz * fz * (3.0f - 2.0f * fz);

    auto v = [&](int dx, int dy, int dz) {
        return hash33(ix + dx, iy + dy, iz + dz).x;
    };
    float c00 = lerpf(v(0, 0, 0), v(1, 0, 0), ux);
    float c10 = lerpf(v(0, 1, 0), v(1, 1, 0), ux);
    float c01 = lerpf(v(0, 0, 1), v(1, 0, 1), ux);
    float c11 = lerpf(v(0, 1, 1), v(1, 1, 1), ux);
    return lerpf(lerpf(c00, c10, uy), lerpf(c01, c11, uy), uz);
}

inline float fbm3(const Vec3& p) {
    float f = 0.0f;
    float amp = 0.5f;
    Vec3 q = p;
    for (int i = 0; i < 3; ++i) {
        f += amp * noise3(q);
        q = Vec3(q.x * 2.03f + 1.7f, q.y * 2.01f - 1.3f, q.z * 1.99f + 0.9f);
        amp *= 0.5f;
    }
    return f;
}

inline float interleavedGradientNoise(int x, int y) {
    float f = 0.06711056f * static_cast<float>(x) + 0.00583715f * static_cast<float>(y);
    float v = 52.9829189f * (f - std::floor(f));
    return v - std::floor(v);
}

// ============================================================================
// 2. CAMERA CHOREOGRAPHY & FRAME STATE
// ============================================================================
struct Camera {
    Vec3 pos;
    Vec3 forward;
    Vec3 right;
    Vec3 up;
    float focalMM;
    float tanHalfFovX;
    float tanHalfFovY;
    float focusDist;
    float aperture;
    float aspect;

    void rayForPixel(float px, float py, int W, int H, Vec3& ro, Vec3& rd) const {
        float nx = (2.0f * (px + 0.5f) / static_cast<float>(W) - 1.0f);
        float ny = (1.0f - 2.0f * (py + 0.5f) / static_cast<float>(H));
        ro = pos;
        rd = normalize(forward + right * (nx * tanHalfFovX) + up * (ny * tanHalfFovY));
    }

    Vec2 projectWorld(const Vec3& p, int W, int H) const {
        Vec3 d = p - pos;
        float z = dot(d, forward);
        if (z <= 1e-4f) return {-1000.0f, -1000.0f};
        float x = dot(d, right) / (z * tanHalfFovX);
        float y = dot(d, up) / (z * tanHalfFovY);
        float px = (x * 0.5f + 0.5f) * static_cast<float>(W) - 0.5f;
        float py = (0.5f - y * 0.5f) * static_cast<float>(H) - 0.5f;
        return {px, py};
    }
};

struct FrameState {
    float time;
    Camera cam;
    Camera prevCam;
    Vec3 lemonPos;
    Mat3 lemonRot;
    float lemonBoundR;
    // Hero light sweep (3.9s - 4.7s)
    float sweepActive;
    float sweepAzimuth;
};

inline Camera evaluateCamera(float t, int W, int H) {
    t = clampf(t, 0.0f, 5.0f);
    // Seamless C2 continuous 3-beat choreography:
    // Beat 1 (0.0 -> 1.5s): 90mm macro skimming frosted wall + drip trail, rack focus beads -> bubbles
    // Beat 2 (1.5 -> 3.5s): 90mm -> 40mm 140-deg spiral pullback past floating lemon, Dutch roll 5->0 deg
    // Beat 3 (3.5 -> 5.0s): Organic damped settle into 50mm Hero Lock-Off (0, 0.92, 3.05) -> (0, 1.15, 0)
    float uOrbit = smootherstep(1.30f, 3.65f, t);
    float theta = 2.42f * (1.0f - uOrbit) - 0.08f * smootherstep(0.0f, 1.40f, t) * (1.0f - uOrbit);

    float sweepPow = std::pow(smootherstep(1.35f, 3.55f, t), 1.25f);
    float r = 0.82f + 0.06f * smootherstep(0.0f, 1.40f, t) + 1.77f * sweepPow + 0.40f * smootherstep(3.30f, 4.35f, t);
    // Subtle organic damped settle at Beat 3 entry
    if (t > 3.30f) {
        float dt = t - 3.30f;
        r += std::exp(-3.6f * dt) * std::sin(4.5f * dt) * 0.011f * smoothstep(3.30f, 3.60f, t);
    }

    float camY = 1.00f + 0.36f * smootherstep(0.0f, 1.40f, t)
                       - 0.38f * smootherstep(1.40f, 2.45f, t)
                       - 0.06f * smootherstep(2.45f, 3.65f, t);

    float focal = 90.0f - 50.0f * smootherstep(1.40f, 3.25f, t) + 10.0f * smootherstep(3.25f, 4.10f, t);
    float rollDeg = 5.0f * smootherstep(0.80f, 1.55f, t) * (1.0f - smootherstep(1.65f, 3.50f, t));

    Vec3 pos(r * std::sin(theta), camY, r * std::cos(theta));

    float targetY = 1.04f + 0.34f * smootherstep(0.0f, 1.40f, t)
                          - 0.38f * smootherstep(1.40f, 2.40f, t)
                          + 0.15f * smootherstep(2.40f, 3.65f, t);
    Vec3 target(0.0f, targetY, 0.0f);

    Vec3 worldUp(0.0f, 1.0f, 0.0f);
    Vec3 fwd = normalize(target - pos);
    Vec3 right = normalize(cross(fwd, worldUp));

    // Rule-of-Thirds offset during movement (bottle placed on right third during Beat 1 & early Beat 2)
    float thirdsOffset = -0.115f * (1.0f - smootherstep(1.40f, 3.45f, t));
    target += right * thirdsOffset;

    fwd = normalize(target - pos);
    right = normalize(cross(fwd, worldUp));
    Vec3 up = cross(right, fwd);

    // Apply Dutch roll around forward axis
    float roll = rollDeg * DEG2RAD;
    if (std::abs(roll) > 1e-5f) {
        float cr = std::cos(roll), sr = std::sin(roll);
        Vec3 newRight = right * cr + up * sr;
        Vec3 newUp = up * cr - right * sr;
        right = normalize(newRight);
        up = normalize(newUp);
    }

    float aspect = static_cast<float>(W) / static_cast<float>(H);
    // 36mm full-frame sensor width
    float tanHalfFovX = 18.0f / focal;
    float tanHalfFovY = tanHalfFovX / aspect;

    // Rack focus: Beat 1 (0.0->0.5s) on foreground beads; (0.5->1.3s) inward into liquid bubbles;
    // then settles cleanly onto front embossed label at Hero Lock-Off.
    float distAxis = length(pos - Vec3(0.0f, targetY, 0.0f));
    float rackOffset = 0.22f * smootherstep(0.50f, 1.30f, t) * (1.0f - smootherstep(1.80f, 3.30f, t));
    float focusDist = std::max(distAxis - 0.36f + rackOffset, 0.25f);

    // Aperture tightens slightly for Hero Lock-Off so bottle + lemon stay rich while background glows
    float aperture = 0.020f - 0.008f * smootherstep(2.0f, 3.8f, t);

    return {pos, fwd, right, up, focal, tanHalfFovX, tanHalfFovY, focusDist, aperture, aspect};
}

inline FrameState buildFrameState(float time, float dt, int W, int H) {
    FrameState fs;
    fs.time = time;
    fs.cam = evaluateCamera(time, W, H);
    fs.prevCam = evaluateCamera(std::max(0.0f, time - dt), W, H);

    // Floating Lemon Slice in zero-gravity high-speed slow-motion near (0.58, 0.92, 0.22)
    fs.lemonPos = Vec3(
        0.58f + 0.012f * std::sin(time * 0.70f),
        0.92f + 0.020f * std::sin(time * 0.95f),
        0.22f + 0.012f * std::cos(time * 0.65f)
    );
    fs.lemonRot = rotationEuler(
        -0.48f + time * 0.14f,
        -0.26f + 0.10f * std::sin(time * 0.55f),
        0.22f + time * 0.11f
    );
    fs.lemonBoundR = 0.275f;

    // Hero Light Sweep (3.9s - 4.7s) across embossed label & crown cap
    float sweepIn = smootherstep(3.85f, 4.02f, time);
    float sweepOut = 1.0f - smootherstep(4.62f, 4.88f, time);
    fs.sweepActive = sweepIn * sweepOut;
    fs.sweepAzimuth = lerpf(-1.25f, 1.25f, smootherstep(3.90f, 4.70f, time));
    return fs;
}

// ============================================================================
// 3. PROCEDURAL VECTOR FONT ("ZAMZAM" / "LEMONADE") & EMBOSSED LABEL SDF
// ============================================================================
inline float sdSegment2D(float px, float py, float ax, float ay, float bx, float by) {
    float pax = px - ax, pay = py - ay;
    float bax = bx - ax, bay = by - ay;
    float h = clampf((pax * bax + pay * bay) / (bax * bax + bay * bay + 1e-10f), 0.0f, 1.0f);
    float dx = pax - bax * h;
    float dy = pay - bay * h;
    return std::sqrt(dx * dx + dy * dy);
}

inline float sdRoundedBox2D(float px, float py, float hx, float hy, float r) {
    float qx = std::abs(px) - hx + r;
    float qy = std::abs(py) - hy + r;
    float ox = std::max(qx, 0.0f);
    float oy = std::max(qy, 0.0f);
    return std::min(std::max(qx, qy), 0.0f) + std::sqrt(ox * ox + oy * oy) - r;
}

inline float sdGlyph(char ch, float x, float y) {
    float d = 10.0f;
    switch (ch) {
        case 'Z':
            d = std::min(d, sdSegment2D(x, y, 0.12f, 0.88f, 0.88f, 0.88f));
            d = std::min(d, sdSegment2D(x, y, 0.88f, 0.88f, 0.12f, 0.12f));
            d = std::min(d, sdSegment2D(x, y, 0.12f, 0.12f, 0.88f, 0.12f));
            break;
        case 'A':
            d = std::min(d, sdSegment2D(x, y, 0.12f, 0.12f, 0.50f, 0.88f));
            d = std::min(d, sdSegment2D(x, y, 0.50f, 0.88f, 0.88f, 0.12f));
            d = std::min(d, sdSegment2D(x, y, 0.25f, 0.40f, 0.75f, 0.40f));
            break;
        case 'M':
            d = std::min(d, sdSegment2D(x, y, 0.12f, 0.12f, 0.12f, 0.88f));
            d = std::min(d, sdSegment2D(x, y, 0.12f, 0.88f, 0.50f, 0.44f));
            d = std::min(d, sdSegment2D(x, y, 0.50f, 0.44f, 0.88f, 0.88f));
            d = std::min(d, sdSegment2D(x, y, 0.88f, 0.88f, 0.88f, 0.12f));
            break;
        case 'L':
            d = std::min(d, sdSegment2D(x, y, 0.16f, 0.88f, 0.16f, 0.12f));
            d = std::min(d, sdSegment2D(x, y, 0.16f, 0.12f, 0.86f, 0.12f));
            break;
        case 'E':
            d = std::min(d, sdSegment2D(x, y, 0.16f, 0.88f, 0.16f, 0.12f));
            d = std::min(d, sdSegment2D(x, y, 0.16f, 0.88f, 0.86f, 0.88f));
            d = std::min(d, sdSegment2D(x, y, 0.16f, 0.50f, 0.74f, 0.50f));
            d = std::min(d, sdSegment2D(x, y, 0.16f, 0.12f, 0.86f, 0.12f));
            break;
        case 'O':
            d = std::abs(sdRoundedBox2D(x - 0.50f, y - 0.50f, 0.34f, 0.38f, 0.24f));
            break;
        case 'N':
            d = std::min(d, sdSegment2D(x, y, 0.16f, 0.12f, 0.16f, 0.88f));
            d = std::min(d, sdSegment2D(x, y, 0.16f, 0.88f, 0.84f, 0.12f));
            d = std::min(d, sdSegment2D(x, y, 0.84f, 0.12f, 0.84f, 0.88f));
            break;
        case 'D': {
            d = std::min(d, sdSegment2D(x, y, 0.16f, 0.88f, 0.16f, 0.12f));
            d = std::min(d, sdSegment2D(x, y, 0.16f, 0.88f, 0.50f, 0.88f));
            d = std::min(d, sdSegment2D(x, y, 0.16f, 0.12f, 0.50f, 0.12f));
            float arc;
            if (x >= 0.50f) {
                arc = std::abs(std::hypot(x - 0.50f, y - 0.50f) - 0.38f);
            } else {
                arc = std::min(std::hypot(x - 0.50f, y - 0.88f), std::hypot(x - 0.50f, y - 0.12f));
            }
            d = std::min(d, arc);
            break;
        }
        default: break;
    }
    return d;
}

// Returns signed distance to embossed label features in cylindrical arc coordinates (s, y)
inline float evalLabelSDF2D(float s, float y) {
    // Rounded outer cartouche frame
    float dFrame = std::abs(sdRoundedBox2D(s, y - 1.05f, 0.285f, 0.220f, 0.040f)) - 0.0055f;
    // Delicate horizontal divider rule
    float dRule = sdSegment2D(s, y, -0.215f, 1.025f, 0.215f, 1.025f) - 0.0028f;
    float d = std::min(dFrame, dRule);

    // Row 1: "ZAMZAM"
    if (y > 1.05f && y < 1.24f && std::abs(s) < 0.26f) {
        static constexpr char word1[7] = "ZAMZAM";
        constexpr float w = 0.068f, h = 0.125f, pitch = 0.080f;
        constexpr float x0 = -0.5f * (5.0f * pitch + w);
        constexpr float y0 = 1.075f;
        int idx = clampi(static_cast<int>(std::floor((s - x0) / pitch + 0.15f)), 0, 5);
        for (int k = std::max(0, idx - 1); k <= std::min(5, idx + 1); ++k) {
            float lx = (s - (x0 + k * pitch)) / w;
            float ly = (y - y0) / h;
            if (lx >= -0.25f && lx <= 1.25f && ly >= -0.25f && ly <= 1.25f) {
                float dc = sdGlyph(word1[k], lx, ly) * w;
                float bx = std::max(std::abs(lx - 0.5f) - 0.5f, 0.0f) * w;
                float by = std::max(std::abs(ly - 0.5f) - 0.5f, 0.0f) * h;
                dc = std::max(dc, std::hypot(bx, by) - 0.004f);
                d = std::min(d, dc - 0.0068f);
            }
        }
    }

    // Row 2: "LEMONADE"
    if (y > 0.87f && y < 1.01f && std::abs(s) < 0.25f) {
        static constexpr char word2[9] = "LEMONADE";
        constexpr float w = 0.044f, h = 0.078f, pitch = 0.056f;
        constexpr float x0 = -0.5f * (7.0f * pitch + w);
        constexpr float y0 = 0.900f;
        int idx = clampi(static_cast<int>(std::floor((s - x0) / pitch + 0.15f)), 0, 7);
        for (int k = std::max(0, idx - 1); k <= std::min(7, idx + 1); ++k) {
            float lx = (s - (x0 + k * pitch)) / w;
            float ly = (y - y0) / h;
            if (lx >= -0.25f && lx <= 1.25f && ly >= -0.25f && ly <= 1.25f) {
                float dc = sdGlyph(word2[k], lx, ly) * w;
                float bx = std::max(std::abs(lx - 0.5f) - 0.5f, 0.0f) * w;
                float by = std::max(std::abs(ly - 0.5f) - 0.5f, 0.0f) * h;
                dc = std::max(dc, std::hypot(bx, by) - 0.003f);
                d = std::min(d, dc - 0.0048f);
            }
        }
    }
    return d;
}

// ============================================================================
// 4. BOTTLE, CROWN CAP, LIQUID MENISCUS & FLOATING LEMON SDFs
// ============================================================================
inline float bottleOuterR(float y) {
    float heel = 0.36f - 0.05f * (1.0f - smoothstep(0.0f, 0.065f, y));
    float shoulder = smoothstep(1.38f, 1.92f, y);
    float r = lerpf(heel, 0.132f, shoulder);
    float neckRing = 0.014f * std::exp(-((y - 2.23f) / 0.018f) * ((y - 2.23f) / 0.018f));
    float lipRim = 0.008f * std::exp(-((y - 2.285f) / 0.012f) * ((y - 2.285f) / 0.012f));
    return r + neckRing + lipRim;
}

inline float bottleInnerR(float y) {
    float wall = lerpf(0.032f, 0.024f, smoothstep(1.40f, 1.95f, y));
    return std::max(0.085f, bottleOuterR(y) - wall);
}

inline float meniscusY(float r) {
    float rn = clampf(r / 0.112f, 0.0f, 1.0f);
    return 1.85f + 0.020f * rn * rn * std::sqrt(rn);
}

inline float sdBottleGlass(const Vec3& p, float* outLabelMask = nullptr) {
    float r = std::hypot(p.x, p.z);
    float outerR = bottleOuterR(p.y);

    // Cylindrical bounding surface
    float dSide = r - outerR;
    // Bottom punt & top neck cap
    float yBottom = 0.055f * (1.0f - smoothstep(0.0f, 0.25f, r));
    float dBottom = yBottom - p.y;
    float dTop = p.y - 2.30f;

    float dGlass = smax(dSide, std::max(dBottom, dTop), 0.016f);

    // Embossed "ZAMZAM LEMONADE" label on front cylindrical face (y in [0.78, 1.32], theta in [-0.95, 0.95])
    if (outLabelMask) *outLabelMask = 0.0f;
    if (p.y >= 0.76f && p.y <= 1.34f && p.z > 0.05f && r > 0.25f) {
        float theta = std::atan2(p.x, p.z);
        if (std::abs(theta) <= 0.95f) {
            float s = theta * 0.36f;
            float d2 = evalLabelSDF2D(s, p.y);
            if (d2 < 0.04f) {
                float dRelief = std::max(r - (outerR + 0.0072f), d2);
                // Blend cleanly onto glass via smin so rim highlights catch beveled edges
                dGlass = smin(dGlass, dRelief, 0.0045f);
                if (outLabelMask) {
                    *outLabelMask = smoothstep(0.004f, -0.002f, d2);
                }
            }
        }
    }
    return dGlass;
}

inline float sdCrownCap(const Vec3& p) {
    float r = std::hypot(p.x, p.z);
    float theta = std::atan2(p.z, p.x);
    float flare = 1.0f - smoothstep(2.33f, 2.385f, p.y);
    float crimp = 0.0115f * std::sin(21.0f * theta) * smoothstep(2.375f, 2.295f, p.y);
    float capR = 0.138f + 0.014f * flare + crimp;
    float dR = r - capR;
    float yTop = 2.40f - 0.012f * smoothstep(0.075f, 0.138f, r);
    float dY = std::max(2.275f - p.y, p.y - yTop);
    return smax(dR, dY, 0.007f);
}

inline float sdBottleInnerCavity(const Vec3& p) {
    float r = std::hypot(p.x, p.z);
    float inR = bottleInnerR(p.y);
    float yInnerBot = 0.115f + 0.030f * (1.0f - smoothstep(0.0f, 0.22f, r));
    float dSide = r - inR;
    float dBot = yInnerBot - p.y;
    float dTop = p.y - 2.27f;
    return smax(dSide, std::max(dBot, dTop), 0.018f);
}

inline float sdBottleAndCap(const Vec3& p, int& hitMat, float& labelMask) {
    float dCap = sdCrownCap(p);
    float dGlass = sdBottleGlass(p, &labelMask);
    if (dCap < dGlass) {
        hitMat = 2; // Crown cap
        return dCap;
    }
    hitMat = 1; // Glass
    return dGlass;
}

// Floating Lemon Slice SDF in world space
inline float sdLemonWorld(const Vec3& p, const FrameState& fs, Vec3* outLocal = nullptr) {
    Vec3 q = fs.lemonRot.mulTranspose(p - fs.lemonPos);
    if (outLocal) *outLocal = q;
    float r = std::hypot(q.x, q.y);
    float phi = std::atan2(q.y, q.x);
    float R = 0.235f;
    float H = 0.025f;

    // Subtle juicy depression inside the 10 pulp wedges
    float spoke = std::abs(std::sin(5.0f * phi)) * r;
    float inPulp = smoothstep(0.024f, 0.036f, r) * (1.0f - smoothstep(0.172f, 0.184f, r)) * smoothstep(0.008f, 0.016f, spoke);
    float recess = 0.0028f * inPulp;

    float dR = r - R;
    float dZ = std::abs(q.z) - (H - recess);
    // Pitted rind micro-bump
    float inRind = smoothstep(0.200f, 0.212f, r);
    float pit = 0.0012f * inRind * std::sin(q.x * 130.0f) * std::sin(q.y * 130.0f) * std::cos(q.z * 130.0f);
    return smax(dR, dZ, 0.006f) + pit;
}

// ============================================================================
// 5. ANALYTICAL BOUNDING VOLUMES & NORMALS
// ============================================================================
inline bool intersectCylinderY(const Vec3& ro, const Vec3& rd, float R, float yMin, float yMax, float& t0, float& t1) {
    float a = rd.x * rd.x + rd.z * rd.z;
    float b = 2.0f * (ro.x * rd.x + ro.z * rd.z);
    float c = ro.x * ro.x + ro.z * ro.z - R * R;

    if (a < 1e-8f) {
        if (c > 0.0f) return false;
        t0 = -1e9f;
        t1 = 1e9f;
    } else {
        float disc = b * b - 4.0f * a * c;
        if (disc < 0.0f) return false;
        float sq = std::sqrt(disc);
        float inv2a = 0.5f / a;
        t0 = (-b - sq) * inv2a;
        t1 = (-b + sq) * inv2a;
    }

    if (std::abs(rd.y) > 1e-8f) {
        float ty0 = (yMin - ro.y) / rd.y;
        float ty1 = (yMax - ro.y) / rd.y;
        if (ty0 > ty1) std::swap(ty0, ty1);
        t0 = std::max(t0, ty0);
        t1 = std::min(t1, ty1);
    } else if (ro.y < yMin || ro.y > yMax) {
        return false;
    }
    t0 = std::max(t0, 0.001f);
    return t0 <= t1;
}

inline bool intersectSphere(const Vec3& ro, const Vec3& rd, const Vec3& center, float R, float& t0, float& t1) {
    Vec3 oc = ro - center;
    float b = dot(oc, rd);
    float c = dot(oc, oc) - R * R;
    float disc = b * b - c;
    if (disc < 0.0f) return false;
    float sq = std::sqrt(disc);
    t0 = std::max(-b - sq, 0.001f);
    t1 = -b + sq;
    return t0 <= t1;
}

inline Vec3 calcBottleNormal(const Vec3& p) {
    constexpr float e = 0.0012f;
    int m;
    float lm;
    float d0 = sdBottleAndCap(p + Vec3(e, -e, -e), m, lm);
    float d1 = sdBottleAndCap(p + Vec3(-e, -e, e), m, lm);
    float d2 = sdBottleAndCap(p + Vec3(-e, e, -e), m, lm);
    float d3 = sdBottleAndCap(p + Vec3(e, e, e), m, lm);
    return normalize(Vec3(e, -e, -e) * d0 + Vec3(-e, -e, e) * d1 + Vec3(-e, e, -e) * d2 + Vec3(e, e, e) * d3);
}

inline Vec3 calcInnerCavityNormal(const Vec3& p) {
    constexpr float e = 0.0015f;
    return normalize(
        Vec3(e, -e, -e) * sdBottleInnerCavity(p + Vec3(e, -e, -e)) +
        Vec3(-e, -e, e) * sdBottleInnerCavity(p + Vec3(-e, -e, e)) +
        Vec3(-e, e, -e) * sdBottleInnerCavity(p + Vec3(-e, e, -e)) +
        Vec3(e, e, e) * sdBottleInnerCavity(p + Vec3(e, e, e))
    );
}

inline Vec3 calcLemonNormal(const Vec3& p, const FrameState& fs) {
    constexpr float e = 0.0012f;
    return normalize(
        Vec3(e, -e, -e) * sdLemonWorld(p + Vec3(e, -e, -e), fs) +
        Vec3(-e, -e, e) * sdLemonWorld(p + Vec3(-e, -e, e), fs) +
        Vec3(-e, e, -e) * sdLemonWorld(p + Vec3(-e, e, -e), fs) +
        Vec3(e, e, e) * sdLemonWorld(p + Vec3(e, e, e), fs)
    );
}

// ============================================================================
// 6. STUDIO TABLETOP LIGHTING: VERTICAL STRIP SOFTBOXES + NEGATIVE FILL + BACKLIGHT
// ============================================================================
// Evaluates analytical rectangular strip light in direction dir
inline float evalStripLight(const Vec3& dir, float azCenter, float azHalfW, float yMin, float yMax, float edgeSoft) {
    float az = std::atan2(dir.x, dir.z);
    // Shortest angular difference
    float dAz = az - azCenter;
    while (dAz > PI) dAz -= TAU;
    while (dAz < -PI) dAz += TAU;

    float horiz = 1.0f - smoothstep(azHalfW - edgeSoft, azHalfW + edgeSoft, std::abs(dAz));
    float elev = dir.y;
    float vert = smoothstep(yMin - edgeSoft, yMin + edgeSoft, elev) *
                 (1.0f - smoothstep(yMax - edgeSoft, yMax + edgeSoft, elev));
    return horiz * vert;
}

// Evaluates full studio cyclorama + softboxes + negative fill + backlight card
inline Vec3 evalStudioEnvironment(const Vec3& rd, const FrameState& fs, bool includeBacklight, float roughness = 0.02f) {
    // Dark obsidian-teal studio cyclorama gradient
    float upGrad = clampf(rd.y * 0.5f + 0.5f, 0.0f, 1.0f);
    Vec3 env = lerp(Vec3(0.006f, 0.011f, 0.014f), Vec3(0.018f, 0.030f, 0.038f), upGrad * upGrad);

    float soft = 0.028f + roughness * 0.45f;

    // 1) Left Vertical Strip Softbox (carves cool-white vertical specular ribbon on left shoulder)
    float leftStrip = evalStripLight(rd, -0.78f, 0.095f, -0.05f, 0.65f, soft);
    // Inner hot-core gradient inside softbox
    float leftCore = evalStripLight(rd, -0.78f, 0.040f, 0.02f, 0.58f, soft * 0.7f);
    env += Vec3(0.95f, 0.99f, 1.05f) * (leftStrip * 2.6f + leftCore * 2.2f);

    // 2) Right Vertical Strip Softbox (warm ivory vertical ribbon on right shoulder)
    float rightStrip = evalStripLight(rd, 0.88f, 0.085f, -0.04f, 0.62f, soft);
    float rightCore = evalStripLight(rd, 0.88f, 0.035f, 0.03f, 0.55f, soft * 0.7f);
    env += Vec3(1.08f, 1.00f, 0.88f) * (rightStrip * 2.4f + rightCore * 2.0f);

    // 3) Overhead Crown-Cap Accent Rim Strip
    float topStrip = evalStripLight(rd, 0.15f, 0.55f, 0.52f, 0.82f, soft * 1.4f);
    env += Vec3(0.90f, 0.98f, 1.04f) * (topStrip * 1.35f);

    // 4) Negative Fill ("Black Flags") framing side silhouette edges so glass borders stay dark & crisp
    float negFlagL = evalStripLight(rd, -1.32f, 0.32f, -0.35f, 0.85f, 0.06f);
    float negFlagR = evalStripLight(rd, 1.38f, 0.32f, -0.35f, 0.85f, 0.06f);
    float flagMask = clampf(1.0f - 0.90f * std::max(negFlagL, negFlagR), 0.08f, 1.0f);
    env *= flagMask;

    // 5) Hero Light Sweep (3.9s - 4.7s) sweeping crisp highlight azimuth across embossed label & cap
    if (fs.sweepActive > 0.001f) {
        float sweepRibbon = evalStripLight(rd, fs.sweepAzimuth, 0.065f, -0.05f, 0.58f, soft * 0.75f);
        env += Vec3(1.45f, 1.36f, 1.12f) * (sweepRibbon * 4.2f * fs.sweepActive);
    }

    // 6) Dedicated Backlight Card behind bottle (energizes Beer-Lambert soda glow & lemon SSS)
    if (includeBacklight) {
        // Primary hero backlight behind bottle (-Z)
        float backCard = evalStripLight(rd, PI, 0.58f, -0.25f, 0.55f, 0.22f);
        float backHot = evalStripLight(rd, PI, 0.28f, -0.10f, 0.35f, 0.15f);
        // Secondary side-front warm studio bounce visible through bottle during Beat 1 macro
        float macroBack = evalStripLight(rd, -0.76f, 0.42f, -0.20f, 0.50f, 0.20f);
        env += Vec3(1.15f, 1.25f, 0.48f) * (backCard * 2.2f + backHot * 3.0f + macroBack * 1.35f);
    }

    return env;
}

// ============================================================================
// 7. 3-LAYER PHOTOREALISTIC CONDENSATION WITH DRIP-TRAILS
// ============================================================================
struct CondensationData {
    float frost;     // [0..1] velvety cold frost haze
    float roughness; // effective exterior glass roughness
    Vec3 normalPerturb; // tangent-space perturbation (dTheta, dy, 0)
};

inline CondensationData evalCondensation(const Vec3& p, float time, float labelMask) {
    CondensationData cd{0.0f, 0.015f, Vec3(0.0f)};

    // Active on chilled body & lower shoulder (y in [0.06, 2.05])
    float bodyMask = smoothstep(0.06f, 0.18f, p.y) * (1.0f - smoothstep(1.82f, 2.08f, p.y));
    if (bodyMask <= 0.001f) return cd;

    // Cylindrical UVs: (atan2(z, x), y)
    float phi = std::atan2(p.z, p.x); // [-pi, pi]
    float uNorm = (phi + PI) / TAU;   // [0, 1)

    // Layer 1: Velvety cold frost haze (modulated smoothly by low-freq variation & eased over embossed text)
    float frostNoise = noise3(Vec3(p.x * 9.0f, p.y * 5.0f, p.z * 9.0f));
    float frost = bodyMask * lerpf(0.60f, 0.92f, frostNoise);
    frost *= (1.0f - 0.65f * labelMask); // keep embossed lettering sharp & readable

    // Layer 2: Dense micro-dew droplets (periodic grid around circumference)
    constexpr float microCols = 140.0f;
    constexpr float microRowScale = 62.0f;
    float mu = uNorm * microCols;
    float mv = p.y * microRowScale;
    int mcx = static_cast<int>(std::floor(mu));
    int mcy = static_cast<int>(std::floor(mv));
    float mfx = mu - mcx;
    float mfy = mv - mcy;

    float dTheta = 0.0f, dY = 0.0f;
    float trailClear = 0.0f;
    float dropMask = 0.0f;

    // Check 2D cell for micro-dew hemisphere
    {
        int wrapX = ((mcx % static_cast<int>(microCols)) + static_cast<int>(microCols)) % static_cast<int>(microCols);
        Vec2 h = hash22(wrapX, mcy);
        if (h.x > 0.25f) {
            float dx = mfx - (0.25f + 0.50f * h.x);
            float dy = mfy - (0.25f + 0.50f * h.y);
            float r2 = dx * dx + dy * dy;
            float rad = 0.18f + 0.18f * h.y;
            if (r2 < rad * rad) {
                float w = 1.0f - std::sqrt(r2) / rad;
                dTheta += -dx * 2.2f * w;
                dY += -dy * 2.2f * w;
                dropMask = std::max(dropMask, w);
            }
        }
    }

    // Layer 3: Hero teardrop beads (2D Voronoi) + clear glossy vertical drip-trails above sliding droplets
    constexpr int heroCols = 24;
    constexpr float heroRowScale = 4.2f;
    float hu = uNorm * static_cast<float>(heroCols);
    float hv = p.y * heroRowScale;
    int hcx = static_cast<int>(std::floor(hu));
    int hcy = static_cast<int>(std::floor(hv));

    for (int ox = -1; ox <= 1; ++ox) {
        int gx = hcx + ox;
        int wrapGx = ((gx % heroCols) + heroCols) % heroCols;
        for (int oy = -1; oy <= 2; ++oy) {
            int gy = hcy + oy;
            Vec2 h = hash22(wrapGx + 31, gy + 97);
            if (h.x < 0.42f) continue; // ~58% cells host a hero sliding bead

            float slideSpeed = 0.08f + 0.09f * h.y;
            float cx = static_cast<float>(gx) + 0.22f + 0.56f * h.x;
            float cyStart = static_cast<float>(gy) + 0.35f + 0.55f * h.y;
            float cy = cyStart - time * slideSpeed;

            // Meandering trail offset
            float dx = hu - cx;
            // Handle wraparound difference
            if (dx > 0.5f * heroCols) dx -= heroCols;
            if (dx < -0.5f * heroCols) dx += heroCols;
            float dy = hv - cy;

            // Teardrop bead (slightly elongated vertically)
            float rad = 0.11f + 0.06f * h.x;
            float tearY = dy > 0.0f ? dy * 0.62f : dy * 1.15f;
            float distBead = std::hypot(dx, tearY);
            if (distBead < rad) {
                float k = std::sqrt(std::max(1.0f - (distBead * distBead) / (rad * rad), 0.0f));
                dTheta += -dx * 5.2f * k;
                dY += -tearY * 5.2f * k;
                dropMask = 1.0f;
                trailClear = 1.0f;
            }

            // Clear frost-free vertical drip-trail directly ABOVE sliding droplet
            float trailLen = 1.15f + 0.90f * h.y;
            if (dy > 0.0f && dy < trailLen) {
                float meander = 0.032f * std::sin(hv * 4.5f + h.x * 12.0f);
                float trailHalfW = rad * (0.72f - 0.28f * (dy / trailLen));
                float fadeEnd = 1.0f - smoothstep(trailLen * 0.65f, trailLen, dy);
                float c = (1.0f - smoothstep(trailHalfW * 0.55f, trailHalfW, std::abs(dx - meander))) * fadeEnd;
                trailClear = std::max(trailClear, c);
            }
        }
    }

    // Guaranteed hero teardrop & cleared glossy trail in Beat 1 macro view (phi around -0.78 rad, y sliding ~1.22 -> 1.05)
    {
        float beatPhi = -0.80f;
        float dPhi = phi - beatPhi;
        while (dPhi > PI) dPhi -= TAU;
        while (dPhi < -PI) dPhi += TAU;
        float beadY = 1.24f - time * 0.040f;
        float dy = p.y - beadY;
        float ds = dPhi * 0.36f; // arc-length meters
        float rad = 0.015f;
        float tearY = dy > 0.0f ? dy * 0.60f : dy * 1.15f;
        float distB = std::hypot(ds, tearY);
        if (distB < rad) {
            float k = std::sqrt(std::max(1.0f - (distB * distB) / (rad * rad), 0.0f));
            dTheta += -(ds / rad) * 0.95f * k;
            dY += -(tearY / rad) * 0.95f * k;
            dropMask = 1.0f;
            trailClear = 1.0f;
        }
        if (dy > 0.0f && dy < 0.42f) {
            float meander = 0.0045f * std::sin(p.y * 28.0f);
            float w = rad * (0.78f - 0.30f * (dy / 0.42f));
            float c = (1.0f - smoothstep(w * 0.5f, w, std::abs(ds - meander))) * (1.0f - smoothstep(0.28f, 0.42f, dy));
            trailClear = std::max(trailClear, c);
        }
    }

    // Cleared trail wipes away frost & micro-dew, leaving razor-glossy glass so soda glows through!
    frost *= (1.0f - trailClear);
    cd.frost = frost;
    cd.roughness = lerpf(0.015f, 0.44f, frost) * (1.0f - 0.85f * dropMask);
    cd.normalPerturb = Vec3(dTheta * bodyMask, dY * bodyMask, 0.0f);
    return cd;
}

// ============================================================================
// 8. LIQUID BEER-LAMBERT ABSORPTION & O(1) CARBONATION BUBBLE DDA
// ============================================================================
inline Vec3 traceLiquidVolume(const Vec3& pEnter, const Vec3& rdLiq, const FrameState& fs,
                              Vec3& outExitPos, Vec3& outExitNormal, float& outLiquidDist) {
    // Dual-tone Beer-Lambert sigma: thin edges / meniscus -> electric citrus-lime; thick core -> warm golden-amber
    const Vec3 sigmaLiquid(0.42f, 1.48f, 5.80f);
    const Vec3 liquidBaseScatter(0.95f, 1.32f, 0.34f);

    // 1) Find liquid exit distance by marching inside inner cavity + meniscus
    float ds = 0.024f;
    float s = ds;
    Vec3 p = pEnter + rdLiq * s;
    bool hitMeniscus = false;
    for (int i = 0; i < 32; ++i) {
        float r = std::hypot(p.x, p.z);
        float dCav = sdBottleInnerCavity(p);
        float ym = meniscusY(r);
        if (dCav > 0.0f || p.y > ym) {
            // 2-step bisection for crisp exit point
            float sLo = s - ds, sHi = s;
            for (int b = 0; b < 3; ++b) {
                float sMid = 0.5f * (sLo + sHi);
                Vec3 pm = pEnter + rdLiq * sMid;
                float rm = std::hypot(pm.x, pm.z);
                if (sdBottleInnerCavity(pm) > 0.0f || pm.y > meniscusY(rm)) sHi = sMid;
                else sLo = sMid;
            }
            s = sHi;
            outExitPos = pEnter + rdLiq * s;
            float re = std::hypot(outExitPos.x, outExitPos.z);
            if (outExitPos.y >= meniscusY(re) - 0.003f && sdBottleInnerCavity(outExitPos) <= 0.002f) {
                hitMeniscus = true;
                outExitNormal = normalize(Vec3(outExitPos.x * 0.22f, -1.0f, outExitPos.z * 0.22f));
            } else {
                outExitNormal = -calcInnerCavityNormal(outExitPos);
            }
            break;
        }
        s += ds;
        p = pEnter + rdLiq * s;
        if (i == 31) {
            outExitPos = p;
            outExitNormal = -calcInnerCavityNormal(p);
        }
    }
    outLiquidDist = s;

    // 2) O(1) 3D Cellular Voxel Grid DDA for sparkling carbonation bubbles inside [0, outLiquidDist]
    constexpr float cellSize = 0.044f;
    float invCell = 1.0f / cellSize;
    float driftY = fs.time * 0.24f;

    Vec3 pGrid = (pEnter - Vec3(0.0f, driftY, 0.0f)) * invCell;
    int cx = static_cast<int>(std::floor(pGrid.x));
    int cy = static_cast<int>(std::floor(pGrid.y));
    int cz = static_cast<int>(std::floor(pGrid.z));

    int stepX = rdLiq.x >= 0.0f ? 1 : -1;
    int stepY = rdLiq.y >= 0.0f ? 1 : -1;
    int stepZ = rdLiq.z >= 0.0f ? 1 : -1;

    float tDeltaX = std::abs(rdLiq.x) > 1e-6f ? cellSize / std::abs(rdLiq.x) : 1e6f;
    float tDeltaY = std::abs(rdLiq.y) > 1e-6f ? cellSize / std::abs(rdLiq.y) : 1e6f;
    float tDeltaZ = std::abs(rdLiq.z) > 1e-6f ? cellSize / std::abs(rdLiq.z) : 1e6f;

    float nextX = ((cx + (stepX > 0 ? 1 : 0)) - pGrid.x) * (rdLiq.x >= 0.0f ? 1.0f : -1.0f) * tDeltaX;
    float nextY = ((cy + (stepY > 0 ? 1 : 0)) - pGrid.y) * (rdLiq.y >= 0.0f ? 1.0f : -1.0f) * tDeltaY;
    float nextZ = ((cz + (stepZ > 0 ? 1 : 0)) - pGrid.z) * (rdLiq.z >= 0.0f ? 1.0f : -1.0f) * tDeltaZ;

    Vec3 bubbleAccum(0.0f);
    float throughput = 1.0f;
    float tCur = 0.0f;

    // Max 22 DDA voxel steps covers the entire bottle diameter
    for (int step = 0; step < 22; ++step) {
        if (tCur > outLiquidDist || throughput < 0.05f) break;

        Vec3 h = hash33(cx, cy, cz);
        if (h.x > 0.38f) {
            // World center of bubble with smooth helical turbulence swirl
            float baseY = (static_cast<float>(cy) + 0.25f + 0.50f * h.y) * cellSize + driftY;
            float swirl = 0.008f;
            Vec3 bCenter(
                (static_cast<float>(cx) + 0.25f + 0.50f * h.z) * cellSize + swirl * std::sin(baseY * 8.0f + fs.time * 2.2f + h.x * 6.0f),
                baseY,
                (static_cast<float>(cz) + 0.25f + 0.50f * (1.0f - h.z)) * cellSize + swirl * std::cos(baseY * 8.0f + fs.time * 2.0f + h.y * 6.0f)
            );
            float bRad = lerpf(0.0028f, 0.0082f, h.y * h.y);
            float bt0, bt1;
            if (intersectSphere(pEnter, rdLiq, bCenter, bRad, bt0, bt1) && bt0 < outLiquidDist) {
                Vec3 bHit = pEnter + rdLiq * bt0;
                Vec3 nb = normalize(bHit - bCenter);
                float cosI = clampf(-dot(rdLiq, nb), 0.0f, 1.0f);
                // Air bubble inside liquid (n1=1.34, n2=1.0) -> strong Total Internal Reflection rim!
                float sinT2 = (1.34f * 1.34f) * (1.0f - cosI * cosI);
                float F = sinT2 >= 1.0f ? 1.0f : fresnelSchlick(cosI, 0.025f);
                Vec3 R = reflectVec(rdLiq, nb);
                Vec3 reflEnv = evalStudioEnvironment(R, fs, true, 0.01f);
                // Crisp internal specular glint facing backlight (-Z and studio strips)
                Vec3 toBack = normalize(Vec3(0.0f, 0.15f, -1.0f));
                float glint = std::pow(clampf(dot(R, toBack), 0.0f, 1.0f), 42.0f) * 8.5f;
                float rimGlint = std::pow(1.0f - cosI, 3.0f) * 1.8f;

                Vec3 absorbToBubble = expv(-sigmaLiquid * bt0) * liquidBaseScatter;
                Vec3 bubCol = absorbToBubble * (reflEnv * (0.65f + 0.5f * F) + Vec3(1.1f, 1.35f, 0.6f) * (glint + rimGlint));
                bubbleAccum += bubCol * (throughput * clampf(0.45f + 0.55f * F, 0.0f, 1.0f));
                throughput *= (1.0f - 0.65f * F);
            }
        }

        // Advance DDA to next voxel
        if (nextX < nextY && nextX < nextZ) {
            tCur = nextX;
            nextX += tDeltaX;
            cx += stepX;
        } else if (nextY < nextZ) {
            tCur = nextY;
            nextY += tDeltaY;
            cy += stepY;
        } else {
            tCur = nextZ;
            nextZ += tDeltaZ;
            cz += stepZ;
        }
    }

    // Beer-Lambert transmitted soda energy + meniscus citrus-lime edge scatter
    Vec3 transmittance = expv(-sigmaLiquid * outLiquidDist) * liquidBaseScatter;
    // Subtle internal golden-lime volume glow + meniscus electric-lime rim
    Vec3 inScatter = (Vec3(1.0f) - expv(-sigmaLiquid * outLiquidDist)) * Vec3(0.14f, 0.18f, 0.03f);
    if (hitMeniscus) {
        inScatter += Vec3(0.45f, 0.78f, 0.10f);
    }

    // Sample backlight/exit environment through refracted liquid exit
    Vec3 rdExit;
    Vec3 exitRadiance(0.0f);
    if (refractVec(rdLiq, outExitNormal, 1.34f / 1.52f, rdExit)) {
        Vec3 rdAir;
        if (!refractVec(rdExit, outExitNormal, 1.52f, rdAir)) {
            rdAir = reflectVec(rdExit, outExitNormal);
        }
        exitRadiance = evalStudioEnvironment(rdAir, fs, true, 0.03f);
    } else {
        // TIR inside meniscus/wall catches bright internal golden-lime glow
        Vec3 rTIR = reflectVec(rdLiq, outExitNormal);
        exitRadiance = evalStudioEnvironment(rTIR, fs, true, 0.02f) * Vec3(1.1f, 1.25f, 0.55f);
    }

    return bubbleAccum + (transmittance * exitRadiance + inScatter) * throughput;
}

// ============================================================================
// 9. SCENE TRACING: FLOOR CAUSTICS, DRY-ICE VAPOR, LEMON SSS & BOTTLE DISPERSION
// ============================================================================
inline Vec3 shadeLemon(const Vec3& p, const Vec3& rd, const FrameState& fs) {
    Vec3 q;
    sdLemonWorld(p, fs, &q);
    Vec3 N = calcLemonNormal(p, fs);
    float r = std::hypot(q.x, q.y);
    float phi = std::atan2(q.y, q.x);

    // 10 pulp wedges vs white pith spokes & ring vs pitted yellow rind
    float isRind = smoothstep(0.198f, 0.208f, r);
    float spokeDist = std::abs(std::sin(5.0f * phi)) * r;
    float isPith = (1.0f - isRind) * (
        smoothstep(0.175f, 0.185f, r) +
        (1.0f - smoothstep(0.006f, 0.014f, spokeDist)) +
        (1.0f - smoothstep(0.018f, 0.028f, r))
    );
    isPith = clampf(isPith, 0.0f, 1.0f);
    float isPulp = clampf(1.0f - isRind - isPith, 0.0f, 1.0f);

    // Subtle juicy vesicle grain in pulp
    float grain = 0.85f + 0.15f * std::sin(r * 160.0f + std::sin(phi * 30.0f) * 2.0f);

    Vec3 albedo = Vec3(1.05f, 0.86f, 0.06f) * isRind
                + Vec3(0.96f, 0.93f, 0.76f) * isPith
                + Vec3(1.02f, 0.88f, 0.10f) * (isPulp * grain);

    float rough = 0.25f * isRind + 0.72f * isPith + 0.12f * isPulp;
    Vec3 R = reflectVec(rd, N);
    float cosV = clampf(dot(-rd, N), 0.0f, 1.0f);
    float F = fresnelSchlick(cosV, 0.04f);

    Vec3 spec = evalStudioEnvironment(R, fs, true, rough) * F;
    Vec3 diffEnv = evalStudioEnvironment(N, fs, true, 0.65f);

    // Thickness-based Backlight Subsurface Scatter (stained-glass citrus glow!)
    Vec3 backDir = normalize(Vec3(-0.25f, 0.15f, -1.0f));
    Vec3 backLocal = fs.lemonRot.mulTranspose(backDir);
    float pathThickness = 0.052f / std::max(std::abs(backLocal.z), 0.30f);
    Vec3 sigmaLemon = Vec3(1.5f, 2.8f, 13.0f) * isPulp + Vec3(9.0f, 10.0f, 13.0f) * (1.0f - isPulp);
    float alignBack = clampf(dot(rd, -backDir) * 0.5f + 0.5f, 0.0f, 1.0f);
    Vec3 backRadiance = evalStudioEnvironment(backDir, fs, true, 0.25f);
    Vec3 sss = expv(-sigmaLemon * pathThickness) * backRadiance * (0.45f + 1.35f * alignBack * alignBack) * (0.20f + 1.15f * isPulp);

    return albedo * diffEnv * 0.42f + spec + sss;
}

inline Vec3 traceLemonOnly(const Vec3& ro, const Vec3& rd, const FrameState& fs, float& outT) {
    float t0, t1;
    outT = 1e6f;
    if (!intersectSphere(ro, rd, fs.lemonPos, fs.lemonBoundR, t0, t1)) return Vec3(0.0f);
    float t = t0;
    for (int i = 0; i < 36; ++i) {
        float d = sdLemonWorld(ro + rd * t, fs);
        if (d < 0.0008f) {
            outT = t;
            return shadeLemon(ro + rd * t, rd, fs);
        }
        t += d * 0.85f;
        if (t > t1) break;
    }
    return Vec3(0.0f);
}

inline Vec3 evalFloorSurface(const Vec3& p, const Vec3& rd, const FrameState& fs, bool traceReflections) {
    float r = std::hypot(p.x, p.z);
    // Wet obsidian black-ice floor with subtle ripples
    float ripple = 0.0055f * std::sin(p.x * 9.0f + p.z * 5.0f) * std::cos(p.z * 11.0f - p.x * 4.0f);
    Vec3 N = normalize(Vec3(ripple, 1.0f, ripple * 0.8f));
    Vec3 R = reflectVec(rd, N);
    float cosV = clampf(dot(-rd, N), 0.0f, 1.0f);
    float F = fresnelSchlick(cosV, 0.07f);

    Vec3 refl = evalStudioEnvironment(R, fs, true, 0.055f);

    // Real floor reflections of bottle & floating lemon!
    if (traceReflections && r < 2.35f) {
        float tL0, tL1;
        if (intersectSphere(p + N * 0.002f, R, fs.lemonPos, fs.lemonBoundR, tL0, tL1)) {
            float tLem;
            Vec3 lc = traceLemonOnly(p + N * 0.002f, R, fs, tLem);
            if (tLem < 1e5f) refl = lc;
        }
        float tB0, tB1;
        if (intersectCylinderY(p + N * 0.002f, R, 0.40f, -0.01f, 2.42f, tB0, tB1)) {
            float t = tB0;
            for (int i = 0; i < 24; ++i) {
                Vec3 hp = p + N * 0.002f + R * t;
                int mat;
                float lm;
                float d = sdBottleAndCap(hp, mat, lm);
                if (d < 0.003f) {
                    if (mat == 2) {
                        refl = Vec3(0.92f, 0.76f, 0.34f) * 0.7f;
                    } else {
                        // Fast golden-lime soda reflection on wet black ice
                        Vec3 bN = calcBottleNormal(hp);
                        float bF = fresnelSchlick(clampf(dot(-R, bN), 0.0f, 1.0f), 0.043f);
                        Vec3 bRef = evalStudioEnvironment(reflectVec(R, bN), fs, true, 0.08f);
                        Vec3 sodaGlow = hp.y < 1.86f ? Vec3(0.95f, 0.85f, 0.14f) * 1.15f : Vec3(0.18f, 0.35f, 0.25f);
                        refl = lerp(sodaGlow, bRef, bF);
                    }
                    break;
                }
                t += d * 0.9f;
                if (t > tB1) break;
            }
        }
    }

    // Contact AO under bottle base & lemon
    float bottleAO = smoothstep(0.32f, 0.56f, r);
    float lemonDistXZ = std::hypot(p.x - fs.lemonPos.x, p.z - fs.lemonPos.z);
    float lemonAO = lerpf(0.60f, 1.0f, smoothstep(0.05f, 0.45f, lemonDistXZ));

    // Analytical Golden-Lime Caustic Ripple Pool radiating in front of bottle base (r in [0.36, 1.5])
    Vec3 caustics(0.0f);
    if (r >= 0.33f && r <= 1.65f) {
        float ang = std::atan2(p.x, p.z);
        float radialEnv = smoothstep(0.34f, 0.48f, r) * (1.0f - smoothstep(0.95f, 1.58f, r));
        float forwardFocus = 0.25f + 0.75f * smoothstep(-0.35f, 0.75f, p.z / (r + 1e-4f));
        float wave1 = std::sin(r * 17.5f - 2.1f * std::cos(ang * 4.0f + fs.time * 0.25f));
        float wave2 = std::cos(ang * 9.0f + r * 11.0f + 1.2f * std::sin(r * 6.0f));
        float filament = std::pow(clampf(0.5f + 0.5f * wave1 * wave2, 0.0f, 1.0f), 4.5f);
        float fineFocus = std::exp(-((r - 0.72f) / 0.30f) * ((r - 0.72f) / 0.30f));
        Vec3 cGold(1.45f, 0.88f, 0.10f);
        Vec3 cLime(0.75f, 1.38f, 0.18f);
        Vec3 cTone = lerp(cGold, cLime, clampf(0.35f + 0.65f * wave1, 0.0f, 1.0f));
        caustics = cTone * (radialEnv * forwardFocus * (0.28f * fineFocus + 1.45f * filament));
    }

    Vec3 baseObsidian(0.008f, 0.012f, 0.015f);
    return baseObsidian * bottleAO * lemonAO + refl * (F * bottleAO) + caustics;
}

// Low-lying curling cold dry-ice vapor/mist (y in [0.0, 0.35]) hugging bottle base
inline void integrateColdVapor(const Vec3& ro, const Vec3& rd, float maxT, int px, int py,
                               const FrameState& fs, Vec3& ioColor) {
    constexpr float yTop = 0.36f;
    float t0 = 0.0f, t1 = maxT;
    if (std::abs(rd.y) > 1e-6f) {
        float ta = (0.0f - ro.y) / rd.y;
        float tb = (yTop - ro.y) / rd.y;
        if (ta > tb) std::swap(ta, tb);
        t0 = std::max(t0, ta);
        t1 = std::min(t1, tb);
    } else if (ro.y < 0.0f || ro.y > yTop) {
        return;
    }
    if (t1 <= t0) return;

    // Limit integration span for speed
    t1 = std::min(t1, t0 + 4.5f);
    constexpr int STEPS = 7;
    float dt = (t1 - t0) / static_cast<float>(STEPS);
    float jitter = interleavedGradientNoise(px, py);

    Vec3 mistCol(0.0f);
    float trans = 1.0f;

    for (int i = 0; i < STEPS; ++i) {
        float t = t0 + (static_cast<float>(i) + jitter) * dt;
        Vec3 p = ro + rd * t;
        float r = std::hypot(p.x, p.z);
        if (r > 0.35f && r < 2.65f) {
            float radMask = smoothstep(0.35f, 0.52f, r) * (1.0f - smoothstep(1.25f, 2.60f, r));
            float hMask = std::exp(-p.y * 8.2f) * smoothstep(yTop, 0.04f, p.y);
            // Curling slow outward drift
            Vec3 q(p.x * 2.1f - fs.time * 0.14f, p.y * 4.5f - fs.time * 0.08f, p.z * 2.1f + fs.time * 0.10f);
            float n = fbm3(q);
            float density = clampf((n - 0.30f) * 2.1f, 0.0f, 1.0f) * radMask * hMask * 0.85f;
            if (density > 0.002f) {
                float a = 1.0f - std::exp(-density * dt * 2.4f);
                // Cool icy vapor lit with subtle warm caustic bounce near base
                float bounce = std::exp(-r * 1.1f) * smoothstep(-0.2f, 0.7f, p.z);
                Vec3 vaporTint = lerp(Vec3(0.38f, 0.54f, 0.68f), Vec3(0.85f, 0.92f, 0.48f), bounce * 0.55f);
                mistCol += vaporTint * (trans * a);
                trans *= (1.0f - a);
                if (trans < 0.05f) break;
            }
        }
    }
    ioColor = ioColor * trans + mistCol;
}

// ============================================================================
// 10. PRIMARY RAY SHADER (BOTTLE + CHROMATIC DISPERSION + LEMON + FLOOR)
// ============================================================================
inline Vec3 shadeBottleHit(const Vec3& p, const Vec3& rd, int mat, float labelMask,
                           const FrameState& fs, float totalT) {
    Vec3 N = calcBottleNormal(p);

    if (mat == 2) {
        // Metallic Brushed Gold-Champagne Crown Cap (with subtle circular anisotropy)
        float theta = std::atan2(p.z, p.x);
        float brush = 0.92f + 0.08f * std::sin(theta * 90.0f + p.y * 200.0f);
        Vec3 capAlbedo = Vec3(0.88f, 0.72f, 0.30f) * brush;
        float rough = 0.17f;
        Vec3 R = reflectVec(rd, N);
        float cosV = clampf(dot(-rd, N), 0.0f, 1.0f);
        Vec3 F = lerp(capAlbedo, Vec3(1.0f), fresnelSchlick(cosV, 0.0f));
        Vec3 envSpec = evalStudioEnvironment(R, fs, true, rough);
        Vec3 envDiff = evalStudioEnvironment(N, fs, true, 0.65f);
        return envSpec * F + capAlbedo * envDiff * 0.18f;
    }

    // Exterior Zamzam Glass (IOR 1.52) with 3-Layer Condensation & Drip-Trails
    CondensationData cd = evalCondensation(p, fs.time, labelMask);

    // Perturb glass normal by droplet domes & frost micro-facets
    Vec3 upVec(0.0f, 1.0f, 0.0f);
    Vec3 tangent = normalize(cross(upVec, Vec3(p.x, 0.0f, p.z)));
    if (length(tangent) < 1e-4f) tangent = Vec3(1.0f, 0.0f, 0.0f);
    Vec3 bitangent = normalize(cross(N, tangent));
    N = normalize(N + tangent * cd.normalPerturb.x + bitangent * cd.normalPerturb.y);

    float cosV = clampf(dot(-rd, N), 0.0f, 1.0f);
    float F = fresnelSchlick(cosV, 0.043f); // IOR 1.52 -> F0 = 0.043
    // Frost slightly raises grazing diffuse scatter
    float F_eff = clampf(F + cd.frost * 0.14f, 0.0f, 1.0f);

    // Reflection vector evaluation (vertical strip softboxes + negative fill + floor)
    Vec3 R = reflectVec(rd, N);
    Vec3 reflCol(0.0f);
    if (R.y < -0.02f) {
        float tf = (0.0f - p.y) / R.y;
        if (tf > 0.0f && tf < 6.0f) {
            reflCol = evalFloorSurface(p + R * tf, R, fs, false);
        } else {
            reflCol = evalStudioEnvironment(R, fs, true, cd.roughness);
        }
    } else {
        reflCol = evalStudioEnvironment(R, fs, true, cd.roughness);
    }

    // Velvety cold frost cyan diffuse scatter
    Vec3 frostScatter = Vec3(0.62f, 0.80f, 0.90f) * (cd.frost * 0.22f * (0.35f + 0.65f * clampf(N.y * 0.5f + 0.5f, 0.0f, 1.0f)));

    // Primary Refraction into Glass (IOR 1.52)
    Vec3 rdGlass;
    if (!refractVec(rd, N, 1.0f / 1.52f, rdGlass)) {
        return reflCol + frostScatter;
    }

    // March inside glass wall until entering inner cavity OR exiting outer bottle
    float gs = 0.008f;
    float glassDist = 0.0f;
    bool enteredCavity = false;
    Vec3 pCur = p + rdGlass * gs;
    for (int i = 0; i < 28; ++i) {
        if (sdBottleInnerCavity(pCur) <= 0.0f) {
            enteredCavity = true;
            glassDist = gs;
            break;
        }
        if (sdBottleGlass(pCur) > 0.003f && gs > 0.02f) {
            glassDist = gs;
            break;
        }
        gs += 0.014f;
        pCur = p + rdGlass * gs;
        glassDist = gs;
    }

    // Subtle emerald edge tint of real soda glass
    const Vec3 sigmaGlass(0.62f, 0.12f, 0.45f);
    Vec3 glassTint = expv(-sigmaGlass * glassDist);

    Vec3 refrCol(0.0f);
    if (enteredCavity) {
        float rc = std::hypot(pCur.x, pCur.z);
        if (pCur.y <= meniscusY(rc)) {
            // Refract from glass (1.52) into Zamzam liquid (1.34)
            Vec3 nIn = calcInnerCavityNormal(pCur);
            Vec3 rdLiq;
            if (!refractVec(rdGlass, nIn, 1.52f / 1.34f, rdLiq)) {
                rdLiq = reflectVec(rdGlass, nIn);
            }
            Vec3 pExit, nExit;
            float liqDist = 0.0f;
            refrCol = traceLiquidVolume(pCur, rdLiq, fs, pExit, nExit, liqDist);
        } else {
            // Neck air cavity above meniscus: fast 3-channel Chromatic Dispersion (1.505 / 1.520 / 1.538)
            Vec3 nIn = calcInnerCavityNormal(pCur);
            auto sampleDisp = [&](float ior) {
                Vec3 rdA;
                if (!refractVec(rdGlass, nIn, ior, rdA)) rdA = reflectVec(rdGlass, nIn);
                return evalStudioEnvironment(rdA, fs, true, cd.roughness * 0.5f);
            };
            refrCol = Vec3(
                sampleDisp(1.505f).x,
                sampleDisp(1.520f).y,
                sampleDisp(1.538f).z
            );
        }
    } else {
        // Thick glass base punt / heel grazing ray: fast 3-channel Chromatic Dispersion on primary exit!
        Vec3 nExit = calcBottleNormal(pCur);
        if (dot(rdGlass, nExit) < 0.0f) nExit = -nExit;
        auto sampleExit = [&](float ior) {
            Vec3 rdOut;
            if (!refractVec(rdGlass, -nExit, ior, rdOut)) rdOut = reflectVec(rdGlass, -nExit);
            if (rdOut.y < -0.02f) {
                float tf = (0.0f - pCur.y) / rdOut.y;
                if (tf > 0.0f && tf < 6.0f) return evalFloorSurface(pCur + rdOut * tf, rdOut, fs, false);
            }
            return evalStudioEnvironment(rdOut, fs, true, cd.roughness * 0.4f);
        };
        refrCol = Vec3(
            sampleExit(1.505f).x,
            sampleExit(1.520f).y,
            sampleExit(1.538f).z
        );
    }

    // Apply glass emerald tint + frost veil attenuation to refracted interior
    refrCol *= glassTint * (1.0f - 0.38f * cd.frost);

    // Subtle crisp bevel highlight on embossed label
    if (labelMask > 0.05f && cd.frost < 0.8f) {
        refrCol += Vec3(0.08f, 0.10f, 0.04f) * labelMask * (1.0f - cd.frost);
    }

    (void)totalT;
    return lerp(refrCol, reflCol, F_eff) + frostScatter;
}

inline void tracePrimaryRay(const Vec3& ro, const Vec3& rd, int px, int py, const FrameState& fs,
                            Vec3& outHdr, float& outDepth, Vec3& outWorldHit) {
    float tFloor = (rd.y < -1e-5f && ro.y > 0.0f) ? (-ro.y / rd.y) : 1e6f;
    if (tFloor < 0.0f) tFloor = 1e6f;

    // Early analytical bounding volume tests
    float tBot0, tBot1;
    bool hitBotBound = intersectCylinderY(ro, rd, 0.42f, -0.01f, 2.44f, tBot0, tBot1);

    float tLem0, tLem1;
    bool hitLemBound = intersectSphere(ro, rd, fs.lemonPos, fs.lemonBoundR, tLem0, tLem1);

    float tBotHit = 1e6f;
    int botMat = 0;
    float botLabelMask = 0.0f;

    if (hitBotBound && tBot0 < tFloor) {
        float t = tBot0;
        float tMax = std::min(tBot1, tFloor);
        for (int i = 0; i < 52; ++i) {
            Vec3 p = ro + rd * t;
            int mat;
            float lm;
            float d = sdBottleAndCap(p, mat, lm);
            if (d < 0.0007f) {
                tBotHit = t;
                botMat = mat;
                botLabelMask = lm;
                break;
            }
            // Tighter step near front embossed label for razor-sharp beveled edges
            float stepScale = (p.y > 0.75f && p.y < 1.35f && p.z > 0.05f) ? 0.65f : 0.90f;
            t += std::max(d * stepScale, 0.0005f);
            if (t > tMax) break;
        }
    }

    float tLemHit = 1e6f;
    if (hitLemBound && tLem0 < std::min(tFloor, tBotHit)) {
        float t = tLem0;
        float tMax = std::min(tLem1, std::min(tFloor, tBotHit));
        for (int i = 0; i < 36; ++i) {
            float d = sdLemonWorld(ro + rd * t, fs);
            if (d < 0.0007f) {
                tLemHit = t;
                break;
            }
            t += std::max(d * 0.85f, 0.0005f);
            if (t > tMax) break;
        }
    }

    // Resolve closest primary hit
    float tBest = std::min(tFloor, std::min(tBotHit, tLemHit));
    if (tBest < 1e5f) {
        outWorldHit = ro + rd * tBest;
        outDepth = tBest;
        if (tLemHit <= tBotHit && tLemHit <= tFloor) {
            outHdr = shadeLemon(outWorldHit, rd, fs);
        } else if (tBotHit <= tFloor) {
            outHdr = shadeBottleHit(outWorldHit, rd, botMat, botLabelMask, fs, tBest);
        } else {
            outHdr = evalFloorSurface(outWorldHit, rd, fs, true);
        }
    } else {
        outDepth = 80.0f;
        outWorldHit = ro + rd * 25.0f;
        outHdr = evalStudioEnvironment(rd, fs, true, 0.01f);
    }

    // Integrate low-lying cold dry-ice vapor up to hit depth
    integrateColdVapor(ro, rd, tBest, px, py, fs, outHdr);
}

// ============================================================================
// 11. HDR POST-PROCESSING: MOTION BLUR, BOKEH DOF, BLOOM + ANAMORPHIC, ACES
// ============================================================================
struct FrameBuffers {
    int W, H;
    std::vector<Vec3> hdr;
    std::vector<Vec3> hdrTmp;
    std::vector<float> depth;
    std::vector<Vec2> vel;
    std::vector<Vec3> bloomA;
    std::vector<Vec3> bloomB;
    std::vector<Vec3> streakA;
    std::vector<Vec3> streakB;
    std::vector<uint8_t> rgbOut;

    FrameBuffers(int w, int h)
        : W(w), H(h),
          hdr(w * h), hdrTmp(w * h), depth(w * h), vel(w * h),
          bloomA((w / 2) * (h / 2)), bloomB((w / 2) * (h / 2)),
          streakA((w / 2) * (h / 2)), streakB((w / 2) * (h / 2)),
          rgbOut(w * h * 3) {}
};

inline void applyMotionBlur(FrameBuffers& fb) {
    const int W = fb.W, H = fb.H;
    constexpr float shutter = 0.50f; // 180-degree cinematic shutter

    #pragma omp parallel for schedule(dynamic, 16)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            int idx = y * W + x;
            Vec2 v = fb.vel[idx] * shutter;
            float vLen = length(v);
            if (vLen < 0.35f) {
                fb.hdrTmp[idx] = fb.hdr[idx];
                continue;
            }
            if (vLen > 24.0f) v = v * (24.0f / vLen);

            Vec3 sum = fb.hdr[idx];
            float wSum = 1.0f;
            float cDepth = fb.depth[idx];
            constexpr int TAPS = 6;
            for (int i = 1; i <= TAPS; ++i) {
                float f = static_cast<float>(i) / static_cast<float>(TAPS) - 0.5f;
                int sx = clampi(static_cast<int>(std::round(x + v.x * f)), 0, W - 1);
                int sy = clampi(static_cast<int>(std::round(y + v.y * f)), 0, H - 1);
                int sIdx = sy * W + sx;
                float w = smoothstep(0.35f, 0.0f, std::abs(fb.depth[sIdx] - cDepth) / (cDepth + 0.5f)) * 0.7f + 0.3f;
                sum += fb.hdr[sIdx] * w;
                wSum += w;
            }
            fb.hdrTmp[idx] = sum / wSum;
        }
    }
}

inline void applyBokehDoF(FrameBuffers& fb, const Camera& cam) {
    const int W = fb.W, H = fb.H;
    const float resScale = static_cast<float>(W) / 1920.0f;
    const float maxCoC = 14.0f * resScale;

    // Precompute Vogel disc offsets (16 golden-angle taps)
    static constexpr int TAPS = 16;
    Vec2 vogel[TAPS];
    constexpr float golden = 2.39996323f;
    for (int i = 0; i < TAPS; ++i) {
        float r = std::sqrt((static_cast<float>(i) + 0.5f) / static_cast<float>(TAPS));
        float a = static_cast<float>(i) * golden;
        vogel[i] = {r * std::cos(a), r * std::sin(a)};
    }

    #pragma omp parallel for schedule(dynamic, 16)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            int idx = y * W + x;
            float d = fb.depth[idx];
            float coc = clampf(cam.aperture * 260.0f * resScale * std::abs(d - cam.focusDist) / (d * cam.focusDist + 0.05f), 0.0f, maxCoC);

            if (coc < 0.65f) {
                fb.hdr[idx] = fb.hdrTmp[idx];
                continue;
            }

            Vec3 acc = fb.hdrTmp[idx];
            float wAcc = 1.0f;
            float rot = interleavedGradientNoise(x, y) * TAU;
            float cr = std::cos(rot), sr = std::sin(rot);

            for (int i = 0; i < TAPS; ++i) {
                Vec2 o(vogel[i].x * cr - vogel[i].y * sr, vogel[i].x * sr + vogel[i].y * cr);
                int sx = clampi(static_cast<int>(std::round(x + o.x * coc)), 0, W - 1);
                int sy = clampi(static_cast<int>(std::round(y + o.y * coc)), 0, H - 1);
                int sIdx = sy * W + sx;
                float sd = fb.depth[sIdx];
                float sCoc = clampf(cam.aperture * 260.0f * resScale * std::abs(sd - cam.focusDist) / (sd * cam.focusDist + 0.05f), 0.0f, maxCoC);

                // Foreground bleed protection so crisp hero bottle doesn't pick up blurry background halos
                float w = (sd < d) ? clampf(sCoc / coc + 0.25f, 0.25f, 1.0f) : 1.0f;
                // Slight bright-highlight bokeh boost
                Vec3 sc = fb.hdrTmp[sIdx];
                float lumaWeight = 1.0f + 0.35f * clampf(luminance(sc) - 1.0f, 0.0f, 2.0f);
                acc += sc * (w * lumaWeight);
                wAcc += w * lumaWeight;
            }
            fb.hdr[idx] = acc / wAcc;
        }
    }
}

inline void applyHybridBloomAndAnamorphic(FrameBuffers& fb) {
    const int W = fb.W, H = fb.H;
    const int bw = W / 2, bh = H / 2;

    // 1) Downsample & soft-knee threshold extraction
    #pragma omp parallel for schedule(dynamic, 16)
    for (int y = 0; y < bh; ++y) {
        int y0 = y * 2, y1 = std::min(y0 + 1, H - 1);
        for (int x = 0; x < bw; ++x) {
            int x0 = x * 2, x1 = std::min(x0 + 1, W - 1);
            Vec3 c = (fb.hdr[y0 * W + x0] + fb.hdr[y0 * W + x1] +
                      fb.hdr[y1 * W + x0] + fb.hdr[y1 * W + x1]) * 0.25f;
            float l = luminance(c);
            // Soft bloom (> 1.0)
            float wB = clampf((l - 0.95f) / (l + 0.35f), 0.0f, 1.0f);
            fb.bloomA[y * bw + x] = c * wB;
            // Intense specular glints for subtle horizontal anamorphic streak (> 2.2)
            float wS = clampf((l - 2.15f) / (l + 0.50f), 0.0f, 1.0f);
            fb.streakA[y * bw + x] = c * Vec3(0.75f, 0.92f, 1.15f) * wS;
        }
    }

    // 2) Separable Gaussian Bloom (horizontal + vertical, 2 passes)
    static constexpr float kw[5] = {0.227027f, 0.1945946f, 0.1216216f, 0.054054f, 0.016216f};
    for (int pass = 0; pass < 2; ++pass) {
        int stride = (pass == 0) ? 1 : 2;
        #pragma omp parallel for schedule(dynamic, 16)
        for (int y = 0; y < bh; ++y) {
            for (int x = 0; x < bw; ++x) {
                Vec3 acc = fb.bloomA[y * bw + x] * kw[0];
                for (int k = 1; k <= 4; ++k) {
                    int xl = clampi(x - k * stride, 0, bw - 1);
                    int xr = clampi(x + k * stride, 0, bw - 1);
                    acc += (fb.bloomA[y * bw + xl] + fb.bloomA[y * bw + xr]) * kw[k];
                }
                fb.bloomB[y * bw + x] = acc;
            }
        }
        #pragma omp parallel for schedule(dynamic, 16)
        for (int y = 0; y < bh; ++y) {
            for (int x = 0; x < bw; ++x) {
                Vec3 acc = fb.bloomB[y * bw + x] * kw[0];
                for (int k = 1; k <= 4; ++k) {
                    int yu = clampi(y - k * stride, 0, bh - 1);
                    int yd = clampi(y + k * stride, 0, bh - 1);
                    acc += (fb.bloomB[yu * bw + x] + fb.bloomB[yd * bw + x]) * kw[k];
                }
                fb.bloomA[y * bw + x] = acc;
            }
        }
    }

    // 3) Wide Horizontal Anamorphic Streak on intense glints
    for (int pass = 0; pass < 2; ++pass) {
        int stride = (pass == 0) ? 2 : 6;
        auto& src = (pass == 0) ? fb.streakA : fb.streakB;
        auto& dst = (pass == 0) ? fb.streakB : fb.streakA;
        #pragma omp parallel for schedule(dynamic, 16)
        for (int y = 0; y < bh; ++y) {
            for (int x = 0; x < bw; ++x) {
                Vec3 acc = src[y * bw + x] * kw[0];
                for (int k = 1; k <= 4; ++k) {
                    int xl = clampi(x - k * stride, 0, bw - 1);
                    int xr = clampi(x + k * stride, 0, bw - 1);
                    acc += (src[y * bw + xl] + src[y * bw + xr]) * kw[k];
                }
                dst[y * bw + x] = acc;
            }
        }
    }

    // 4) Composite Bloom + Anamorphic Sheen back onto HDR buffer
    #pragma omp parallel for schedule(dynamic, 16)
    for (int y = 0; y < H; ++y) {
        float fy = clampf((static_cast<float>(y) + 0.5f) * 0.5f - 0.5f, 0.0f, static_cast<float>(bh - 1));
        int y0 = static_cast<int>(fy);
        int y1 = std::min(y0 + 1, bh - 1);
        float wy = fy - y0;
        for (int x = 0; x < W; ++x) {
            float fx = clampf((static_cast<float>(x) + 0.5f) * 0.5f - 0.5f, 0.0f, static_cast<float>(bw - 1));
            int x0 = static_cast<int>(fx);
            int x1 = std::min(x0 + 1, bw - 1);
            float wx = fx - x0;

            auto bilerp = [&](const std::vector<Vec3>& buf) {
                Vec3 c0 = lerp(buf[y0 * bw + x0], buf[y0 * bw + x1], wx);
                Vec3 c1 = lerp(buf[y1 * bw + x0], buf[y1 * bw + x1], wx);
                return lerp(c0, c1, wy);
            };
            fb.hdr[y * W + x] += bilerp(fb.bloomA) * 0.24f + bilerp(fb.streakA) * 0.14f;
        }
    }
}

inline Vec3 acesFilmic(const Vec3& x) {
    Vec3 a = x * (x * 2.51f + Vec3(0.03f));
    Vec3 b = x * (x * 2.43f + Vec3(0.59f)) + Vec3(0.14f);
    return clampv(Vec3(a.x / b.x, a.y / b.y, a.z / b.z), 0.0f, 1.0f);
}

inline void gradeAndQuantizeRGB24(FrameBuffers& fb) {
    const int W = fb.W, H = fb.H;
    constexpr float invGamma = 1.0f / 2.2f;

    #pragma omp parallel for schedule(dynamic, 16)
    for (int y = 0; y < H; ++y) {
        float ny = (2.0f * (y + 0.5f) / static_cast<float>(H) - 1.0f);
        for (int x = 0; x < W; ++x) {
            float nx = (2.0f * (x + 0.5f) / static_cast<float>(W) - 1.0f) * (static_cast<float>(W) / static_cast<float>(H));
            Vec3 c = fb.hdr[y * W + x];

            // Subtle Obsidian-Teal shadow / Warm-Citrus highlight split-toning
            float L = luminance(c);
            float shadowW = 1.0f - smoothstep(0.0f, 0.35f, L);
            float highW = smoothstep(0.35f, 1.25f, L);
            Vec3 gradeTint = lerp(Vec3(1.0f), Vec3(0.90f, 1.02f, 1.12f), shadowW * 0.55f);
            gradeTint *= lerp(Vec3(1.0f), Vec3(1.06f, 1.01f, 0.91f), highW * 0.55f);
            c *= gradeTint;

            // Soft optical vignette
            float r2 = nx * nx + ny * ny;
            float vig = clampf(1.0f - 0.22f * r2, 0.45f, 1.0f);
            c *= vig;

            // ACES Filmic tonemapping + Gamma 2.2
            c = powv(acesFilmic(c), invGamma);

            // 1-LSB Triangular Dithering to keep dark cyclorama gradients completely band-free
            float dither = (hash12(static_cast<float>(x), static_cast<float>(y)) -
                            hash12(static_cast<float>(x) + 17.3f, static_cast<float>(y) + 31.7f)) / 255.0f;

            int outIdx = (y * W + x) * 3;
            fb.rgbOut[outIdx + 0] = static_cast<uint8_t>(clampf((c.x + dither) * 255.0f + 0.5f, 0.0f, 255.0f));
            fb.rgbOut[outIdx + 1] = static_cast<uint8_t>(clampf((c.y + dither) * 255.0f + 0.5f, 0.0f, 255.0f));
            fb.rgbOut[outIdx + 2] = static_cast<uint8_t>(clampf((c.z + dither) * 255.0f + 0.5f, 0.0f, 255.0f));
        }
    }
}

// ============================================================================
// 12. FRAME RENDERER (WITH SELECTIVE SILHOUETTE SUPERSAMPLING)
// ============================================================================
inline void renderFrame(const FrameState& fs, FrameBuffers& fb) {
    const int W = fb.W, H = fb.H;

    #pragma omp parallel for schedule(dynamic, 16)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            Vec3 ro, rd;
            fs.cam.rayForPixel(static_cast<float>(x), static_cast<float>(y), W, H, ro, rd);

            Vec3 col, worldHit;
            float depth = 0.0f;
            tracePrimaryRay(ro, rd, x, y, fs, col, depth, worldHit);

            // Selective 2x Rotated-Grid AA on bottle/lemon hits for crisp silhouette & embossed edges
            if (depth < 8.0f && worldHit.y > 0.01f) {
                Vec3 ro2, rd2, col2, wh2;
                float d2 = 0.0f;
                fs.cam.rayForPixel(static_cast<float>(x) + 0.35f, static_cast<float>(y) - 0.35f, W, H, ro2, rd2);
                tracePrimaryRay(ro2, rd2, x, y, fs, col2, d2, wh2);
                col = (col + col2) * 0.5f;
            }

            int idx = y * W + x;
            fb.hdr[idx] = col;
            fb.depth[idx] = depth;

            Vec2 prevPx = fs.prevCam.projectWorld(worldHit, W, H);
            if (prevPx.x > -500.0f) {
                fb.vel[idx] = {static_cast<float>(x) - prevPx.x, static_cast<float>(y) - prevPx.y};
            } else {
                fb.vel[idx] = {0.0f, 0.0f};
            }
        }
    }

    applyMotionBlur(fb);
    applyBokehDoF(fb, fs.cam);
    applyHybridBloomAndAnamorphic(fb);
    gradeAndQuantizeRGB24(fb);
}

} // namespace zamzam

// ============================================================================
// 13. CLI ENTRYPOINT & FFMPEG BINARY PIPE
// ============================================================================
int main(int argc, char** argv) {
    bool previewMode = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--preview") {
            previewMode = true;
        } else if (arg == "--final") {
            previewMode = false;
        } else {
            std::fprintf(stderr, "Usage: %s [--final | --preview]\n", argv[0]);
            return 1;
        }
    }

    const int W = previewMode ? 640 : 1920;
    const int H = previewMode ? 360 : 1080;
    const int FPS = previewMode ? 30 : 60;
    const int totalFrames = previewMode ? 150 : 300;
    const std::string outFile = previewMode ? "zamzam_preview.mp4" : "zamzam_commercial.mp4";

    std::fprintf(stderr, "============================================================\n");
    std::fprintf(stderr, "  ZAMZAM LEMONADE | 5.0s Luxury Beverage Commercial Renderer\n");
    std::fprintf(stderr, "  Mode: %s | %dx%d @ %d FPS (%d frames)\n",
                 previewMode ? "PREVIEW" : "FINAL", W, H, FPS, totalFrames);
    std::fprintf(stderr, "  OpenMP Threads: %d | Output: %s\n", omp_get_max_threads(), outFile.c_str());
    std::fprintf(stderr, "============================================================\n");

    char cmd[512];
    std::snprintf(
        cmd, sizeof(cmd),
        "ffmpeg -y -f rawvideo -pix_fmt rgb24 -s %dx%d -r %d -i - -c:v libx264 -preset fast -crf 17 -pix_fmt yuv420p %s",
        W, H, FPS, outFile.c_str()
    );

    FILE* pipe = POPEN_FN(cmd, POPEN_MODE);
    if (!pipe) {
        std::fprintf(stderr, "ERROR: Failed to open FFmpeg pipe. Ensure ffmpeg is installed and on PATH.\n");
        return 1;
    }

    zamzam::FrameBuffers buffers(W, H);
    const float dt = 1.0f / static_cast<float>(FPS);
    const auto tStart = std::chrono::steady_clock::now();

    for (int frame = 0; frame < totalFrames; ++frame) {
        float time = static_cast<float>(frame) * dt;
        zamzam::FrameState fs = zamzam::buildFrameState(time, dt, W, H);
        zamzam::renderFrame(fs, buffers);

        size_t bytes = buffers.rgbOut.size();
        if (std::fwrite(buffers.rgbOut.data(), 1, bytes, pipe) != bytes) {
            std::fprintf(stderr, "\nERROR: Failed writing frame %d to FFmpeg pipe.\n", frame);
            PCLOSE_FN(pipe);
            return 1;
        }

        const auto tNow = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(tNow - tStart).count();
        double avgFps = static_cast<double>(frame + 1) / std::max(elapsed, 1e-6);
        double etaSec = static_cast<double>(totalFrames - frame - 1) / std::max(avgFps, 1e-6);
        int etaMin = static_cast<int>(etaSec) / 60;
        int etaS = static_cast<int>(etaSec) % 60;
        double pct = 100.0 * static_cast<double>(frame + 1) / static_cast<double>(totalFrames);

        std::fprintf(stderr, "\rFrame %3d/%3d | %5.1f%% | %5.2f fps | ETA %02dm %02ds  ",
                     frame + 1, totalFrames, pct, avgFps, etaMin, etaS);
        std::fflush(stderr);
    }

    int rc = PCLOSE_FN(pipe);
    const auto tEnd = std::chrono::steady_clock::now();
    double totalSec = std::chrono::duration<double>(tEnd - tStart).count();
    std::fprintf(stderr, "\nDone in %.2fs (avg %.2f fps). FFmpeg exit code: %d -> %s\n",
                 totalSec, static_cast<double>(totalFrames) / std::max(totalSec, 1e-6), rc, outFile.c_str());

    return rc == 0 ? 0 : 1;
}