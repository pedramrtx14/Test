// snow_train.cpp — "The Last Snow Train" (40.0s Dramatic 2D Pixel-Art Short Film)
// Pure C++20 + OpenMP, piping raw RGB24 directly to FFmpeg.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

namespace snowtrain {

// ============================================================================
// 1. CONSTANTS, MATH & DETERMINISTIC HASHES
// ============================================================================
constexpr int NATIVE_W = 284;
constexpr int NATIVE_H = 160;
constexpr int FPS = 24;
constexpr float DURATION_SEC = 40.0f;
constexpr int TOTAL_FRAMES = 960; // 40 * 24

constexpr float PI = 3.14159265358979323846f;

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

inline float easeOutCubic(float t) {
    t = clampf(t, 0.0f, 1.0f);
    float u = 1.0f - t;
    return 1.0f - u * u * u;
}

inline float easeInCubic(float t) {
    t = clampf(t, 0.0f, 1.0f);
    return t * t * t;
}

inline uint32_t hashU32(uint32_t x) {
    x = ((x >> 16) ^ x) * 0x45d9f3bu;
    x = ((x >> 16) ^ x) * 0x45d9f3bu;
    x = (x >> 16) ^ x;
    return x;
}

inline float hash01(uint32_t x) {
    return static_cast<float>(hashU32(x) & 0xFFFFu) / 65535.0f;
}

// ============================================================================
// 2. COLOR & BAYER 4x4 ORDERED DITHERING
// ============================================================================
struct Color {
    float r = 0.0f, g = 0.0f, b = 0.0f;
    constexpr Color() = default;
    constexpr Color(float r_, float g_, float b_) : r(r_), g(g_), b(b_) {}
    static constexpr Color hex(uint32_t rgb) {
        return {
            static_cast<float>((rgb >> 16) & 0xFFu) / 255.0f,
            static_cast<float>((rgb >> 8) & 0xFFu) / 255.0f,
            static_cast<float>(rgb & 0xFFu) / 255.0f
        };
    }
    constexpr Color operator+(const Color& o) const { return {r + o.r, g + o.g, b + o.b}; }
    constexpr Color operator*(float s) const { return {r * s, g * s, b * s}; }
    constexpr Color operator*(const Color& o) const { return {r * o.r, g * o.g, b * o.b}; }
};

inline Color lerpColor(const Color& a, const Color& b, float t) {
    t = clampf(t, 0.0f, 1.0f);
    return {lerpf(a.r, b.r, t), lerpf(a.g, b.g, t), lerpf(a.b, b.b, t)};
}

// 4x4 Bayer matrix normalized to [-0.5, +0.5]
inline float bayer4x4(int x, int y) {
    static constexpr int M[4][4] = {
        { 0,  8,  2, 10},
        {12,  4, 14,  6},
        { 3, 11,  1,  9},
        {15,  7, 13,  5}
    };
    return (static_cast<float>(M[y & 3][x & 3]) + 0.5f) / 16.0f - 0.5f;
}

// ============================================================================
// 3. 2D PIXEL CANVAS (284x160 NATIVE)
// ============================================================================
struct PixelCanvas {
    int W = NATIVE_W;
    int H = NATIVE_H;
    std::vector<Color> buf;
    std::vector<uint8_t> uiMask; // Protects crisp bitmap text from dithering

    PixelCanvas() : buf(NATIVE_W * NATIVE_H), uiMask(NATIVE_W * NATIVE_H, 0) {}

    void clear(const Color& c) {
        std::fill(buf.begin(), buf.end(), c);
        std::fill(uiMask.begin(), uiMask.end(), 0);
    }

    inline void putPixel(int x, int y, const Color& c, bool isUI = false) {
        if (x < 0 || x >= W || y < 0 || y >= H) return;
        int idx = y * W + x;
        buf[idx] = c;
        if (isUI) uiMask[idx] = 1;
    }

    inline void blendPixel(int x, int y, const Color& c, float alpha) {
        if (x < 0 || x >= W || y < 0 || y >= H || alpha <= 0.001f) return;
        alpha = clampf(alpha, 0.0f, 1.0f);
        int idx = y * W + x;
        buf[idx] = lerpColor(buf[idx], c, alpha);
    }

    inline void addPixel(int x, int y, const Color& c, float intensity) {
        if (x < 0 || x >= W || y < 0 || y >= H || intensity <= 0.001f) return;
        int idx = y * W + x;
        buf[idx].r += c.r * intensity;
        buf[idx].g += c.g * intensity;
        buf[idx].b += c.b * intensity;
    }

    void fillRect(int x, int y, int w, int h, const Color& c, float alpha = 1.0f) {
        int x0 = std::max(0, x), y0 = std::max(0, y);
        int x1 = std::min(W, x + w), y1 = std::min(H, y + h);
        for (int py = y0; py < y1; ++py) {
            for (int px = x0; px < x1; ++px) {
                if (alpha >= 0.999f) putPixel(px, py, c);
                else blendPixel(px, py, c, alpha);
            }
        }
    }

    void drawLine(int x0, int y0, int x1, int y1, const Color& c, float alpha = 1.0f) {
        int dx = std::abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
        int dy = -std::abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
        int err = dx + dy;
        while (true) {
            if (alpha >= 0.999f) putPixel(x0, y0, c);
            else blendPixel(x0, y0, c, alpha);
            if (x0 == x1 && y0 == y1) break;
            int e2 = 2 * err;
            if (e2 >= dy) { err += dy; x0 += sx; }
            if (e2 <= dx) { err += dx; y0 += sy; }
        }
    }

    void fillCircle(int cx, int cy, int r, const Color& c, float alpha = 1.0f) {
        for (int dy = -r; dy <= r; ++dy) {
            for (int dx = -r; dx <= r; ++dx) {
                if (dx * dx + dy * dy <= r * r) {
                    if (alpha >= 0.999f) putPixel(cx + dx, cy + dy, c);
                    else blendPixel(cx + dx, cy + dy, c, alpha);
                }
            }
        }
    }

    void drawCircleOutline(int cx, int cy, int r, const Color& c) {
        int x = r, y = 0, err = 1 - x;
        while (x >= y) {
            putPixel(cx + x, cy + y, c); putPixel(cx + y, cy + x, c);
            putPixel(cx - y, cy + x, c); putPixel(cx - x, cy + y, c);
            putPixel(cx - x, cy - y, c); putPixel(cx - y, cy - x, c);
            putPixel(cx + y, cy - x, c); putPixel(cx + x, cy - y, c);
            ++y;
            if (err < 0) err += 2 * y + 1;
            else { --x; err += 2 * (y - x) + 1; }
        }
    }

    void drawDitheredVerticalGradient(int y0, int y1, const Color& top, const Color& bot, float levels = 12.0f) {
        int ys = std::max(0, y0), ye = std::min(H, y1);
        float span = static_cast<float>(std::max(1, y1 - y0));
        for (int y = ys; y < ye; ++y) {
            float t = static_cast<float>(y - y0) / span;
            for (int x = 0; x < W; ++x) {
                float d = bayer4x4(x, y) / levels;
                float q = std::floor(clampf(t + d, 0.0f, 1.0f) * levels + 0.5f) / levels;
                putPixel(x, y, lerpColor(top, bot, q));
            }
        }
    }

    void drawRadialGlow(float cx, float cy, float rx, float ry, const Color& col, float strength) {
        int x0 = std::max(0, static_cast<int>(std::floor(cx - rx)));
        int x1 = std::min(W - 1, static_cast<int>(std::ceil(cx + rx)));
        int y0 = std::max(0, static_cast<int>(std::floor(cy - ry)));
        int y1 = std::min(H - 1, static_cast<int>(std::ceil(cy + ry)));
        for (int y = y0; y <= y1; ++y) {
            float dy = (static_cast<float>(y) - cy) / ry;
            for (int x = x0; x <= x1; ++x) {
                float dx = (static_cast<float>(x) - cx) / rx;
                float d2 = dx * dx + dy * dy;
                if (d2 < 1.0f) {
                    float falloff = (1.0f - d2);
                    falloff *= falloff;
                    addPixel(x, y, col, strength * falloff);
                }
            }
        }
    }

    void drawLightCone(float topX, float topY, float botX, float botY, float halfWBot, const Color& col, float strength) {
        int y0 = std::max(0, static_cast<int>(std::floor(topY)));
        int y1 = std::min(H - 1, static_cast<int>(std::ceil(botY)));
        float spanY = std::max(1.0f, botY - topY);
        for (int y = y0; y <= y1; ++y) {
            float t = clampf((static_cast<float>(y) - topY) / spanY, 0.0f, 1.0f);
            float cx = lerpf(topX, botX, t);
            float hw = lerpf(2.0f, halfWBot, t);
            float vertFade = (1.0f - 0.58f * t);
            int xs = std::max(0, static_cast<int>(std::floor(cx - hw)));
            int xe = std::min(W - 1, static_cast<int>(std::ceil(cx + hw)));
            for (int x = xs; x <= xe; ++x) {
                float nx = std::abs(static_cast<float>(x) - cx) / hw;
                float edge = 1.0f - smoothstep(0.35f, 1.0f, nx);
                addPixel(x, y, col, strength * edge * vertFade);
            }
        }
    }
};

// ============================================================================
// 4. CRISP 5x7 BITMAP PIXEL FONT (SUBTITLES & TITLE CARD)
// ============================================================================
struct Glyph5x7 {
    uint8_t rows[7];
};

inline Glyph5x7 getGlyph(char c) {
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    switch (c) {
        case 'A': return {{0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11}};
        case 'B': return {{0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E}};
        case 'C': return {{0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E}};
        case 'D': return {{0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E}};
        case 'E': return {{0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F}};
        case 'F': return {{0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10}};
        case 'G': return {{0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F}};
        case 'H': return {{0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11}};
        case 'I': return {{0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E}};
        case 'J': return {{0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C}};
        case 'K': return {{0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11}};
        case 'L': return {{0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F}};
        case 'M': return {{0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11}};
        case 'N': return {{0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11}};
        case 'O': return {{0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E}};
        case 'P': return {{0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10}};
        case 'Q': return {{0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D}};
        case 'R': return {{0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11}};
        case 'S': return {{0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E}};
        case 'T': return {{0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04}};
        case 'U': return {{0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E}};
        case 'V': return {{0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04}};
        case 'W': return {{0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11}};
        case 'X': return {{0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11}};
        case 'Y': return {{0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04}};
        case 'Z': return {{0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F}};
        case '0': return {{0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E}};
        case '1': return {{0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E}};
        case '2': return {{0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F}};
        case '3': return {{0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E}};
        case '4': return {{0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02}};
        case '5': return {{0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E}};
        case '6': return {{0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E}};
        case '7': return {{0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08}};
        case '8': return {{0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E}};
        case '9': return {{0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C}};
        case ':': return {{0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00}};
        case '.': return {{0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x04}};
        case ',': return {{0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x08}};
        case '-': return {{0x00, 0x00, 0x00, 0x0E, 0x00, 0x00, 0x00}};
        case '\'': return {{0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00}};
        case '!': return {{0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04}};
        default: return {{0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}};
    }
}

inline void drawBitmapTextCentered(PixelCanvas& cv, int cy, const std::string& text, const Color& col, float alpha = 1.0f) {
    if (alpha <= 0.02f || text.empty()) return;
    int totalW = static_cast<int>(text.size()) * 6 - 1;
    int sx = (cv.W - totalW) / 2;
    for (size_t i = 0; i < text.size(); ++i) {
        Glyph5x7 g = getGlyph(text[i]);
        int gx = sx + static_cast<int>(i) * 6;
        for (int r = 0; r < 7; ++r) {
            uint8_t row = g.rows[r];
            for (int c = 0; c < 5; ++c) {
                if ((row >> (4 - c)) & 1) {
                    cv.blendPixel(gx + c + 1, cy + r + 1, Color(0.02f, 0.02f, 0.04f), alpha * 0.85f);
                    if (alpha > 0.95f) {
                        cv.putPixel(gx + c, cy + r, col, true);
                    } else {
                        cv.blendPixel(gx + c, cy + r, col, alpha);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 5. HAND-CRAFTED PIXEL-ART CHARACTER SPRITES & ANIMATION SYSTEM
// ============================================================================
// Palette legend for character sprite maps:
//   '.' = transparent
//   'O' = dark 1px silhouette outline (#0B0D14)
//   'H' = hair / hat dark
//   'S' = skin highlight / face
//   'E' = eye
//   'C' = coat primary
//   'D' = coat shadow fold
//   'R' = crimson scarf bright (#E02D3E)
//   'r' = crimson scarf shade (#8E1724)
//   'P' = trousers
//   'B' = boots / shoes

inline Color resolveCharColor(char ch, bool isClara) {
    switch (ch) {
        case 'O': return Color::hex(0x0B0E18);
        case 'H': return isClara ? Color::hex(0x3B2322) : Color::hex(0x231B1A);
        case 'S': return isClara ? Color::hex(0xF5D2BA) : Color::hex(0xEAC2A6);
        case 'E': return Color::hex(0x141824);
        case 'C': return isClara ? Color::hex(0xD8CFC2) : Color::hex(0x283854);
        case 'D': return isClara ? Color::hex(0xA69C8E) : Color::hex(0x1B263B);
        case 'R': return Color::hex(0xE03142);
        case 'r': return Color::hex(0x961926);
        case 'P': return isClara ? Color::hex(0x222638) : Color::hex(0x181D2B);
        case 'B': return Color::hex(0x151114);
        default:  return Color(0, 0, 0);
    }
}

inline void blitSpriteRows(PixelCanvas& cv, int x0, int y0, const char* const* rows, int numRows, int width,
                           bool isClara, bool flipX = false, char eyeOverride = 'E') {
    for (int r = 0; r < numRows; ++r) {
        const char* row = rows[r];
        for (int c = 0; c < width; ++c) {
            char ch = row[c];
            if (ch == '.') continue;
            if (ch == 'E') ch = eyeOverride;
            int px = flipX ? (x0 + (width - 1 - c)) : (x0 + c);
            int py = y0 + r;
            cv.putPixel(px, py, resolveCharColor(ch, isClara));
        }
    }
}

enum class ArmPose { Idle, Suitcase, ReachLetter, WaveRaised };

// Draws full 34px-tall animated pixel-art character with 6-frame walk cycle,
// 1px head-bob, eye blink, coat-hem sway, and trailing wind-blown scarf.
inline void drawCharacter(PixelCanvas& cv, int cx, int feetY, bool isClara, int walkFrame,
                          bool walking, bool flipX, bool blink, ArmPose armPose,
                          bool wearScarf, int windFrame, bool sitting = false) {
    // Upper Torso + Head (14w x 20h)
    static constexpr const char* UPPER_ARTHUR[20] = {
        "....OOOOOO....",
        "...OHHHHHHO...",
        "..OHHHHHHHHO..",
        "..OHHHSSSHHO..",
        "..OHHSSSESHO..",
        "..OHHSSSSSSO..",
        "...OSSSSSSO...",
        "....OOOOOO....",
        "...OCCDDCCO...",
        "..OCCCDDDCCO..",
        "..OCDDDDDDCO..",
        "..OCCCDDDCCO..",
        "..OCCCDDDCCO..",
        "..OCCDDDDCCO..",
        "..OCCCDDDCCO..",
        "..ODCCDDDCCO..",
        "..ODDDDDDDDO..",
        "..ODCCCCCCDO..",
        "...OOOOOOOO...",
        ".............."
    };

    static constexpr const char* UPPER_CLARA[20] = {
        "....OOOOOO....",
        "...OHHHHHHO...",
        "..OHHHHHHHHO..",
        "..OHHHSSSHHO..",
        "..OHHSSSESHO..",
        "..OHHSSSSSSO..",
        "...OSSRRSSO...",
        "...ORRRRRRO...",
        "..OCCRRRRCCO..",
        "..OCCCDrrCCO..",
        "..OCCCDDDCCO..",
        "..OCCCDDDCCO..",
        "..OCCCDDDCCO..",
        "..OCCCDDDCCO..",
        "..ODCCDDDCCO..",
        "..ODCCDDDCCO..",
        "..ODDDDDDDDO..",
        "..ODCCCCCCDO..",
        "...OOOOOOOO...",
        ".............."
    };

    static constexpr const char* UPPER_CLARA_NOSCARF[20] = {
        "....OOOOOO....",
        "...OHHHHHHO...",
        "..OHHHHHHHHO..",
        "..OHHHSSSHHO..",
        "..OHHSSSESHO..",
        "..OHHSSSSSSO..",
        "...OSSSSSSO...",
        "....OOOOOO....",
        "..OCCCDDDCCO..",
        "..OCCCDDDCCO..",
        "..OCCCDDDCCO..",
        "..OCCCDDDCCO..",
        "..OCCCDDDCCO..",
        "..OCCCDDDCCO..",
        "..ODCCDDDCCO..",
        "..ODCCDDDCCO..",
        "..ODDDDDDDDO..",
        "..ODCCCCCCDO..",
        "...OOOOOOOO...",
        ".............."
    };

    // 6-frame Walk Cycle Legs (14w x 12h) + Sitting Pose
    static constexpr const char* LEGS[7][12] = {
        // 0: Idle / Contact
        {
            "...OPPPPPPO...",
            "...OPPPPPPO...",
            "...OPPOOPPO...",
            "...OPPOOPPO...",
            "...OPPOOPPO...",
            "...OPPOOPPO...",
            "...OPPOOPPO...",
            "...OBBOOBBO...",
            "...OBBOOBBO...",
            "..OBBBOOBBBO..",
            "..OOOOOOOOOO..",
            ".............."
        },
        // 1: Stride A (Left fwd, Right back)
        {
            "...OPPPPPPO...",
            "...OPPPPPPO...",
            "..OPPO..OPPO..",
            "..OPPO..OPPO..",
            ".OPPO....OPPO.",
            ".OPPO....OPPO.",
            ".OPPO....OPPO.",
            ".OBBO....OBBO.",
            "OBBBO....OBBBO",
            "OOOOO....OOOOO",
            "..............",
            ".............."
        },
        // 2: Passing A (Foot lifted)
        {
            "...OPPPPPPO...",
            "...OPPPPPPO...",
            "...OPPPPOPO...",
            "...OPPPPOPO...",
            "...OPPO.OBBO..",
            "...OPPO..OOO..",
            "...OPPO.......",
            "...OBBO.......",
            "..OBBBO.......",
            "..OOOOO.......",
            "..............",
            ".............."
        },
        // 3: Stride B (Wide crossing)
        {
            "...OPPPPPPO...",
            "...OPPPPPPO...",
            "...OPPPPPPO...",
            "..OPPO..OPPO..",
            "..OPPO..OPPO..",
            ".OPPO....OPPO.",
            ".OBBO....OBBO.",
            "OBBBO....OBBBO",
            "OOOOO....OOOOO",
            "..............",
            "..............",
            ".............."
        },
        // 4: Stride C (Right fwd, Left back)
        {
            "...OPPPPPPO...",
            "...OPPPPPPO...",
            "..OPPO..OPPO..",
            ".OPPO....OPPO.",
            ".OPPO....OPPO.",
            ".OPPO....OPPO.",
            ".OBBO....OBBO.",
            "OBBBO....OBBBO",
            "OOOOO....OOOOO",
            "..............",
            "..............",
            ".............."
        },
        // 5: Passing B
        {
            "...OPPPPPPO...",
            "...OPPPPPPO...",
            "...OPOPPPPO...",
            "...OPOPPPPO...",
            "..OBBO.OPPO...",
            "..OOO..OPPO...",
            ".......OPPO...",
            ".......OBBO...",
            "......OBBBO...",
            "......OOOOO...",
            "..............",
            ".............."
        },
        // 6: Sitting Legs (Bench / Booth)
        {
            "...OPPPPPPO...",
            "...OPPPPPPPP..",
            "...OPPPPPPPPO.",
            "........OPPPPO",
            "........OPPPPO",
            "........OPPPPO",
            "........OBBBBO",
            "........OBBBBO",
            "........OOOOOO",
            "..............",
            "..............",
            ".............."
        }
    };

    int stride = sitting ? 6 : (walking ? (walkFrame % 6) : 0);
    int headBob = (!sitting && walking && (stride == 1 || stride == 4)) ? -1 : 0;
    int x0 = cx - 7;
    int legY = feetY - 11;
    int upperY = feetY - 28 + headBob;

    // Legs first
    blitSpriteRows(cv, x0, legY, LEGS[stride], 12, 14, isClara, flipX);

    // Trailing wind-blown crimson scarf behind neck (Clara when wearing scarf)
    if (isClara && wearScarf) {
        int dir = flipX ? 1 : -1; // trails behind facing direction
        int sy = upperY + 7;
        int sx = cx + dir * 4;
        int wave = (windFrame % 4 == 0) ? 0 : ((windFrame % 4 == 1) ? -1 : ((windFrame % 4 == 2) ? 0 : 1));
        for (int i = 0; i < 6; ++i) {
            int px = sx + dir * i;
            int py = sy + (i / 2) + (i > 2 ? wave : 0);
            cv.putPixel(px, py - 1, Color::hex(0x0B0E18));
            cv.putPixel(px, py, (i % 2 == 0) ? Color::hex(0xE03142) : Color::hex(0x961926));
            cv.putPixel(px, py + 1, Color::hex(0x0B0E18));
        }
    }

    // Upper body
    const char* const* upper = isClara ? (wearScarf ? UPPER_CLARA : UPPER_CLARA_NOSCARF) : UPPER_ARTHUR;
    blitSpriteRows(cv, x0, upperY, upper, 20, 14, isClara, flipX, blink ? 'S' : 'E');

    // Animated Arm & Prop overlays
    int facing = flipX ? -1 : 1;
    if (armPose == ArmPose::Suitcase) {
        // Arm swinging slightly down holding suitcase
        int swing = walking ? ((stride == 1 || stride == 2) ? 1 : -1) : 0;
        int hx = cx + facing * 3 + swing;
        int hy = upperY + 15;
        cv.fillRect(hx - 1, hy - 3, 3, 4, resolveCharColor('D', isClara));
        // Brown leather suitcase (10x7)
        int sx = hx - 5;
        int sy = hy + 1;
        cv.fillRect(sx, sy, 10, 7, Color::hex(0x0B0E18));
        cv.fillRect(sx + 1, sy + 1, 8, 5, Color::hex(0x7A4728));
        cv.fillRect(sx + 2, sy + 1, 6, 2, Color::hex(0x9C5E38));
        cv.putPixel(sx + 3, sy + 3, Color::hex(0xE0B45C));
        cv.putPixel(sx + 6, sy + 3, Color::hex(0xE0B45C));
    } else if (armPose == ArmPose::ReachLetter) {
        int ax = cx + facing * 5;
        int ay = upperY + 10;
        cv.drawLine(cx + facing * 2, upperY + 11, ax + facing * 4, ay - 2, resolveCharColor('C', isClara));
        cv.drawLine(cx + facing * 2, upperY + 12, ax + facing * 4, ay - 1, resolveCharColor('D', isClara));
        // Small white/cream envelope
        cv.fillRect(ax + facing * 4 - 1, ay - 4, 4, 3, Color::hex(0xF5EBD6));
        cv.putPixel(ax + facing * 4, ay - 3, Color::hex(0xD63242)); // red wax seal
    } else if (armPose == ArmPose::WaveRaised) {
        int wx = cx + facing * 5;
        int wy = upperY + 2;
        cv.drawLine(cx + facing * 3, upperY + 9, wx, wy, resolveCharColor('C', isClara));
        cv.drawLine(cx + facing * 4, upperY + 9, wx + facing, wy, resolveCharColor('D', isClara));
        cv.putPixel(wx, wy - 1, resolveCharColor('S', isClara));
    }
}

// ============================================================================
// 6. ENVIRONMENT, PROPS, TRAIN & PARTICLE SYSTEMS
// ============================================================================
inline void drawPineForest(PixelCanvas& cv, int horizonY, float scrollX, const Color& nearCol, const Color& farCol, int swayTick) {
    // Far pine silhouettes
    for (int i = -2; i < 28; ++i) {
        int baseX = i * 16 - static_cast<int>(std::floor(scrollX * 0.25f)) % 16;
        uint32_t h = hashU32(static_cast<uint32_t>(i + 100));
        int treeH = 18 + static_cast<int>(h % 16);
        int sway = ((swayTick + i) % 18 < 9) ? 0 : 1;
        for (int row = 0; row < treeH; ++row) {
            int halfW = (row * 7) / treeH + ((row % 5 == 0) ? 1 : 0);
            int tipShift = (row < 5) ? sway : 0;
            cv.drawLine(baseX - halfW + tipShift, horizonY - treeH + row,
                        baseX + halfW + tipShift, horizonY - treeH + row, farCol);
        }
    }
    // Nearer snow-dusted pines
    for (int i = -2; i < 20; ++i) {
        int baseX = i * 24 - static_cast<int>(std::floor(scrollX * 0.55f)) % 24 + 8;
        uint32_t h = hashU32(static_cast<uint32_t>(i + 313));
        int treeH = 26 + static_cast<int>(h % 18);
        int sway = ((swayTick + i * 2) % 24 < 12) ? 0 : 1;
        for (int row = 0; row < treeH; ++row) {
            int halfW = (row * 9) / treeH + ((row % 6 < 2) ? 2 : 0);
            int tipShift = (row < 7) ? sway : 0;
            int y = horizonY - treeH + row;
            cv.drawLine(baseX - halfW + tipShift, y, baseX + halfW + tipShift, y, nearCol);
            // Snow highlights on upper branches
            if (row % 6 == 1 && row > 2) {
                cv.drawLine(baseX - halfW + 1, y, baseX + halfW - 1, y, Color::hex(0x9AB4D4), 0.45f);
            }
        }
    }
}

inline void drawStreetLamp(PixelCanvas& cv, int lx, int baseY, float flicker) {
    // Iron post
    cv.fillRect(lx - 2, baseY - 3, 5, 3, Color::hex(0x0D111C));
    cv.fillRect(lx - 1, baseY - 64, 3, 62, Color::hex(0x161D2E));
    cv.putPixel(lx - 1, baseY - 40, Color::hex(0x28344E));
    // Ornate lantern head
    cv.fillRect(lx - 5, baseY - 68, 11, 2, Color::hex(0x0D111C));
    cv.fillRect(lx - 4, baseY - 75, 9, 7, Color::hex(0x1B2336));
    cv.fillRect(lx - 3, baseY - 74, 7, 5, Color::hex(0xFFBF5E));
    cv.fillRect(lx - 2, baseY - 73, 5, 3, Color::hex(0xFFF3C4));
    cv.fillRect(lx - 5, baseY - 77, 11, 2, Color::hex(0x0D111C));
    cv.fillRect(lx - 2, baseY - 79, 5, 2, Color::hex(0x0D111C));

    // Warm tungsten light cone & radial glow onto platform snow
    float f = clampf(flicker, 0.85f, 1.08f);
    cv.drawRadialGlow(static_cast<float>(lx), static_cast<float>(baseY - 71), 24.0f, 20.0f, Color::hex(0xFF9C38), 0.34f * f);
    cv.drawLightCone(static_cast<float>(lx), static_cast<float>(baseY - 66),
                     static_cast<float>(lx), static_cast<float>(baseY + 4), 38.0f,
                     Color::hex(0xFF9E3D), 0.28f * f);
    // Warm bounce pool on snow
    cv.drawRadialGlow(static_cast<float>(lx), static_cast<float>(baseY + 1), 36.0f, 8.0f, Color::hex(0xFFB354), 0.25f * f);
}

inline void drawWoodenBench(PixelCanvas& cv, int bx, int baseY, bool hasCrimsonScarf, int windTick) {
    // Iron legs
    cv.fillRect(bx + 3, baseY - 6, 2, 6, Color::hex(0x121826));
    cv.fillRect(bx + 23, baseY - 6, 2, 6, Color::hex(0x121826));
    // Backrest & seat planks
    cv.fillRect(bx, baseY - 14, 28, 3, Color::hex(0x4E2E1E));
    cv.fillRect(bx, baseY - 10, 28, 2, Color::hex(0x3E2316));
    cv.fillRect(bx + 1, baseY - 7, 26, 3, Color::hex(0x5B3623));
    // Snow dusting on top backrest
    cv.fillRect(bx + 1, baseY - 15, 26, 2, Color::hex(0xD8E7FA));
    cv.fillRect(bx + 2, baseY - 8, 12, 1, Color::hex(0xC9DCF4));

    if (hasCrimsonScarf) {
        // Folded crimson scarf resting vividly on the right side of the snowy bench
        int sx = bx + 16;
        int sy = baseY - 10;
        cv.fillRect(sx, sy, 8, 4, Color::hex(0x0B0E18));
        cv.fillRect(sx + 1, sy + 1, 6, 2, Color::hex(0xE03142));
        cv.fillRect(sx + 2, sy + 2, 4, 1, Color::hex(0x961926));
        int flutter = (windTick % 12 < 6) ? 0 : 1;
        cv.drawLine(sx + 6, sy + 2, sx + 9, sy + 4 + flutter, Color::hex(0xE03142));
        cv.drawLine(sx + 6, sy + 3, sx + 8, sy + 5 + flutter, Color::hex(0x961926));
    }
}

// Detailed 2D Steam Locomotive + 3 Lit Coaches with rotating wheels, coupling rod, and moving window spill
inline void drawSteamTrain(PixelCanvas& cv, float frontX, int railY, int frameIdx,
                           std::vector<std::pair<int, int>>& outWindowCenters) {
    outWindowCenters.clear();
    int fx = static_cast<int>(std::round(frontX));
    float wheelAngle = frontX * 0.14f;

    // 3 Passenger Coaches trailing to the left of the locomotive (each 78px wide)
    for (int c = 0; c < 3; ++c) {
        int cx = fx - 94 - (c + 1) * 80;
        if (cx + 78 < -10 || cx > cv.W + 10) continue;

        // Underframe + bogies
        cv.fillRect(cx, railY - 6, 76, 4, Color::hex(0x111520));
        cv.fillCircle(cx + 12, railY - 3, 3, Color::hex(0x283244));
        cv.fillCircle(cx + 22, railY - 3, 3, Color::hex(0x283244));
        cv.fillCircle(cx + 54, railY - 3, 3, Color::hex(0x283244));
        cv.fillCircle(cx + 64, railY - 3, 3, Color::hex(0x283244));

        // Coach dark-emerald / midnight-blue livery body
        cv.fillRect(cx, railY - 34, 76, 28, Color::hex(0x162436));
        cv.fillRect(cx, railY - 35, 76, 3, Color::hex(0x2A384D)); // roof
        cv.fillRect(cx, railY - 12, 76, 2, Color::hex(0x9C783C)); // brass trim stripe

        // Door on right end of coach
        cv.fillRect(cx + 63, railY - 30, 9, 22, Color::hex(0x203047));
        cv.fillRect(cx + 65, railY - 28, 5, 8, Color::hex(0xFFD27D));

        // 4 Illuminated Passenger Windows
        for (int w = 0; w < 4; ++w) {
            int wx = cx + 6 + w * 14;
            int wy = railY - 28;
            cv.fillRect(wx - 1, wy - 1, 11, 12, Color::hex(0x0D131F));
            cv.fillRect(wx, wy, 9, 10, Color::hex(0xFFCC6E));
            cv.fillRect(wx + 1, wy + 1, 7, 8, Color::hex(0xFFF0BE));
            // Subtle passenger head silhouette inside some windows
            if ((c + w) % 2 == 0) {
                cv.fillRect(wx + 3, wy + 4, 3, 6, Color::hex(0x3D2A24));
            }
            outWindowCenters.push_back({wx + 4, wy + 5});
            cv.drawRadialGlow(static_cast<float>(wx + 4), static_cast<float>(wy + 5), 14.0f, 12.0f, Color::hex(0xFFB347), 0.18f);
        }

        // Red glowing tail-lantern on last coach (c == 2)
        if (c == 2) {
            cv.fillRect(cx - 2, railY - 22, 3, 4, Color::hex(0xFF2E3B));
            cv.drawRadialGlow(static_cast<float>(cx - 1), static_cast<float>(railY - 20), 10.0f, 10.0f, Color::hex(0xFF2838), 0.65f);
        }
    }

    // Main Steam Locomotive (92px long, facing right at fx)
    int lx = fx - 92;
    if (fx > -20 && lx < cv.W + 20) {
        // Tender (coal car) behind cab
        cv.fillRect(lx, railY - 26, 24, 20, Color::hex(0x161B26));
        cv.fillRect(lx + 2, railY - 29, 18, 3, Color::hex(0x0C0F16)); // coal mound
        cv.fillCircle(lx + 7, railY - 3, 3, Color::hex(0x303A4D));
        cv.fillCircle(lx + 17, railY - 3, 3, Color::hex(0x303A4D));

        // Locomotive Cab
        cv.fillRect(lx + 25, railY - 37, 22, 31, Color::hex(0x1B2230));
        cv.fillRect(lx + 23, railY - 39, 26, 3, Color::hex(0x2D384D));
        cv.fillRect(lx + 29, railY - 33, 12, 10, Color::hex(0xFFB44C)); // glowing cab firelight

        // Boiler Barrel + Brass Bands
        cv.fillRect(lx + 47, railY - 31, 38, 19, Color::hex(0x1E2533));
        cv.fillRect(lx + 47, railY - 31, 38, 4, Color::hex(0x2E384D)); // top highlight
        cv.fillRect(lx + 56, railY - 31, 2, 19, Color::hex(0xB88B44));
        cv.fillRect(lx + 70, railY - 31, 2, 19, Color::hex(0xB88B44));
        cv.fillRect(lx + 76, railY - 31, 9, 19, Color::hex(0x121620)); // smokebox

        // Smokestack + Steam Dome
        cv.fillRect(lx + 60, railY - 36, 8, 5, Color::hex(0x242C3D));
        cv.fillRect(lx + 77, railY - 41, 6, 10, Color::hex(0x141822));
        cv.fillRect(lx + 76, railY - 42, 8, 2, Color::hex(0x2A3447));

        // Cowcatcher
        for (int k = 0; k < 8; ++k) {
            cv.drawLine(lx + 85, railY - 12 + k, lx + 86 + k, railY - 2, Color::hex(0x222938));
        }

        // Front Golden Headlamp + Massive Sweeping Beam
        int lampX = lx + 86;
        int lampY = railY - 27;
        cv.fillRect(lampX - 1, lampY - 2, 4, 5, Color::hex(0xFFEFA8));
        cv.drawRadialGlow(static_cast<float>(lampX + 1), static_cast<float>(lampY), 18.0f, 16.0f, Color::hex(0xFFCE6B), 0.70f);
        // Horizontal-angled volumetric headlight beam cutting through snow
        for (int dx = 0; dx < 120; ++dx) {
            float t = static_cast<float>(dx) / 120.0f;
            int hw = static_cast<int>(2.0f + t * 24.0f);
            float str = (1.0f - t) * (1.0f - t) * 0.34f;
            for (int dy = -hw; dy <= hw; ++dy) {
                float edge = 1.0f - std::abs(static_cast<float>(dy)) / static_cast<float>(hw + 1);
                cv.addPixel(lampX + 2 + dx, lampY + dy + static_cast<int>(t * 6.0f), Color::hex(0xFFD57E), str * edge);
            }
        }

        // 3 Rotating Spoked Drive Wheels + Coupling Side Rod
        int wheelY = railY - 6;
        int wheelXs[3] = {lx + 34, lx + 52, lx + 70};
        for (int w = 0; w < 3; ++w) {
            cv.fillCircle(wheelXs[w], wheelY, 6, Color::hex(0x181C26));
            cv.drawCircleOutline(wheelXs[w], wheelY, 6, Color::hex(0x505D75));
            int sx = static_cast<int>(std::round(std::cos(wheelAngle) * 5.0f));
            int sy = static_cast<int>(std::round(std::sin(wheelAngle) * 5.0f));
            cv.drawLine(wheelXs[w] - sx, wheelY - sy, wheelXs[w] + sx, wheelY + sy, Color::hex(0x7484A3));
            cv.drawLine(wheelXs[w] + sy, wheelY - sx, wheelXs[w] - sy, wheelY + sx, Color::hex(0x7484A3));
        }
        // Reciprocating steel coupling rod
        int rodOffX = static_cast<int>(std::round(std::cos(wheelAngle) * 4.0f));
        int rodOffY = static_cast<int>(std::round(std::sin(wheelAngle) * 4.0f));
        cv.drawLine(wheelXs[0] + rodOffX, wheelY + rodOffY, wheelXs[2] + rodOffX, wheelY + rodOffY, Color::hex(0xB9C7DE));
        cv.drawLine(wheelXs[0] + rodOffX, wheelY + rodOffY + 1, wheelXs[2] + rodOffX, wheelY + rodOffY + 1, Color::hex(0x6D7C96));

        // Exhaust steam puffs emitted from smokestack
        for (int p = 0; p < 18; ++p) {
            float age = std::fmod(static_cast<float>(frameIdx) * 0.08f + static_cast<float>(p) * 0.14f, 2.5f);
            float px = static_cast<float>(lx + 79) - age * 26.0f - 4.0f * std::sin(age * 3.0f + p);
            float py = static_cast<float>(railY - 43) - age * 14.0f;
            int rad = static_cast<int>(2.0f + age * 4.5f);
            float alpha = clampf(1.0f - age / 2.5f, 0.0f, 1.0f) * 0.42f;
            Color steamCol = lerpColor(Color::hex(0x9BAEC9), Color::hex(0x4A5973), clampf(age * 0.4f, 0.0f, 1.0f));
            cv.fillCircle(static_cast<int>(px), static_cast<int>(py), rad, steamCol, alpha);
        }
    }
}

// 3-Plane Parallax Snowfall (deterministic per frame + flake ID)
inline void drawSnowfall(PixelCanvas& cv, int frameIdx, float windSpeed, float densityScale = 1.0f) {
    float t = static_cast<float>(frameIdx) / static_cast<float>(FPS);
    int totalFlakes = static_cast<int>(150.0f * densityScale);
    for (int i = 0; i < totalFlakes; ++i) {
        uint32_t seed = static_cast<uint32_t>(i * 977 + 13);
        int layer = i % 3; // 0: far slow, 1: mid, 2: foreground fast
        float speedY = (layer == 0) ? 14.0f : ((layer == 1) ? 26.0f : 42.0f);
        float speedX = windSpeed * ((layer == 0) ? 0.5f : ((layer == 1) ? 1.0f : 1.6f));
        float x0 = hash01(seed) * static_cast<float>(cv.W);
        float y0 = hash01(seed + 1) * static_cast<float>(cv.H);
        float wobble = std::sin(t * 2.5f + hash01(seed + 2) * 10.0f) * (layer == 0 ? 1.0f : 2.5f);

        int fx = static_cast<int>(std::fmod(x0 + speedX * t + wobble + 1000.0f, static_cast<float>(cv.W)));
        int fy = static_cast<int>(std::fmod(y0 + speedY * t + 1000.0f, static_cast<float>(cv.H)));

        Color flakeCol = (layer == 0) ? Color::hex(0x7B94B8) : ((layer == 1) ? Color::hex(0xBDD3F0) : Color::hex(0xF2F7FF));
        float alpha = (layer == 0) ? 0.55f : ((layer == 1) ? 0.80f : 0.95f);
        cv.blendPixel(fx, fy, flakeCol, alpha);
        if (layer == 2) {
            cv.blendPixel(fx + 1, fy, flakeCol, alpha * 0.6f);
        }
    }
}

inline void drawBreathPuff(PixelCanvas& cv, int x, int y, float cycle) {
    // cycle in [0, 1)
    if (cycle < 0.0f || cycle > 0.65f) return;
    float u = cycle / 0.65f;
    int px = x + static_cast<int>(u * 6.0f);
    int py = y - static_cast<int>(u * 7.0f);
    int r = (u < 0.3f) ? 1 : 2;
    cv.fillCircle(px, py, r, Color::hex(0xDCEBFF), (1.0f - u) * 0.55f);
}

// ============================================================================
// 7. FOUR-ACT CINEMATIC DIRECTION (960 FRAMES / 40 SECONDS)
// ============================================================================
inline void renderAct1(PixelCanvas& cv, int frameIdx, float tAct) {
    // Act I (0.0 -> 10.0s): Warm Trackside Cafe + Slow Pan Down + Ticket Close-Up Insert
    bool isCloseUpInsert = (tAct >= 5.8f && tAct < 8.2f);

    if (!isCloseUpInsert) {
        // Pan smoothly down from frosted upper window (panY = -18 -> 0) over first 2.6 seconds
        int panY = static_cast<int>(std::round(-18.0f * (1.0f - smoothstep(0.0f, 2.6f, tAct))));

        // Warm mahogany wood interior wall
        cv.drawDitheredVerticalGradient(0, cv.H, Color::hex(0x1C0E0A), Color::hex(0x2D160E), 10.0f);
        for (int x = 0; x < cv.W; x += 18) {
            cv.drawLine(x, 0, x, cv.H, Color::hex(0x140906), 0.7f);
        }

        // Frosted Window on Right (shows blizzard outside & distant train glow at 8.2s+)
        int winX = 166, winY = 24 + panY, winW = 92, winH = 72;
        cv.fillRect(winX - 4, winY - 4, winW + 8, winH + 8, Color::hex(0x170B08));
        cv.fillRect(winX, winY, winW, winH, Color::hex(0x0A1326));
        // Snowstorm inside window pane
        for (int i = 0; i < 45; ++i) {
            float sx = hash01(i * 31u + 5) * winW;
            float sy = std::fmod(hash01(i * 47u + 9) * winH + tAct * 18.0f, static_cast<float>(winH));
            cv.putPixel(winX + static_cast<int>(sx), winY + static_cast<int>(sy), Color::hex(0xBED6F5));
        }
        // Distant pine tops outside window
        for (int px = 0; px < winW; px += 10) {
            cv.drawLine(winX + px, winY + winH - 1, winX + px + 4, winY + winH - 12, Color::hex(0x121F38));
        }
        // At 8.2s -> 10.0s, cold-blue + golden headlight sweeps across outside window snow
        if (tAct > 8.1f) {
            float pulse = smoothstep(8.1f, 8.7f, tAct) * (1.0f - smoothstep(9.1f, 9.8f, tAct));
            cv.drawRadialGlow(static_cast<float>(winX + 25), static_cast<float>(winY + 46), 44.0f, 30.0f, Color::hex(0xFFE088), 0.65f * pulse);
        }
        // Window wooden mullions + frost corners
        cv.fillRect(winX + winW / 2 - 1, winY, 2, winH, Color::hex(0x2B1610));
        cv.fillRect(winX, winY + winH / 2 - 1, winW, 2, Color::hex(0x2B1610));

        // Hanging Edison Bulb Lamp over booth
        int lampX = 96, lampY = 34 + panY;
        cv.drawLine(lampX, 0, lampX, lampY, Color::hex(0x0B0807));
        cv.fillRect(lampX - 6, lampY, 13, 4, Color::hex(0x241712));
        cv.fillRect(lampX - 2, lampY + 4, 5, 4, Color::hex(0xFFDF8E));
        cv.drawLightCone(static_cast<float>(lampX), static_cast<float>(lampY + 5),
                         static_cast<float>(lampX), static_cast<float>(128 + panY), 76.0f,
                         Color::hex(0xFFAA47), 0.32f);

        // Floor & Wooden Café Booth Table
        int floorY = 128 + panY;
        cv.fillRect(0, floorY, cv.W, cv.H - floorY, Color::hex(0x1E100A));
        // Booth seats
        cv.fillRect(48, floorY - 18, 14, 18, Color::hex(0x4E1E1C));
        cv.fillRect(130, floorY - 18, 14, 18, Color::hex(0x4E1E1C));

        // Seated Characters: Arthur (left, facing right), Clara (right, facing left)
        bool blink = (frameIdx % 92) >= 89;
        bool lookWindow = (tAct >= 8.3f);
        drawCharacter(cv, 71, floorY, false, 0, false, false, blink, ArmPose::Idle, false, frameIdx / 6, true);
        drawCharacter(cv, 121, floorY, true, 0, false, !lookWindow, blink, ArmPose::Idle, true, frameIdx / 6, true);

        // Wooden Table over legs
        cv.fillRect(80, floorY - 18, 32, 3, Color::hex(0x6E3B23));
        cv.fillRect(94, floorY - 15, 4, 15, Color::hex(0x3D1E11));

        // Two steaming teacups + Clara's suitcase beside booth
        cv.fillRect(85, floorY - 21, 4, 3, Color::hex(0xEFE3D0));
        cv.fillRect(103, floorY - 21, 4, 3, Color::hex(0xEFE3D0));
        for (int s = 0; s < 2; ++s) {
            int cx = (s == 0) ? 87 : 105;
            float phase = std::fmod(tAct * 1.4f + s * 0.6f, 1.0f);
            cv.blendPixel(cx + static_cast<int>(std::sin(phase * 6.0f)), floorY - 23 - static_cast<int>(phase * 8.0f),
                          Color::hex(0xFFEBD2), (1.0f - phase) * 0.7f);
        }
        // Suitcase on floor beside Clara
        cv.fillRect(132, floorY - 9, 12, 9, Color::hex(0x7A4728));
        cv.fillRect(134, floorY - 11, 8, 2, Color::hex(0x4E2C18));

        // Ticket sliding gently across table (2.6s -> 5.8s)
        float slideU = smoothstep(2.6f, 4.4f, tAct);
        int tickX = static_cast<int>(lerpf(101.0f, 94.0f, slideU));
        cv.fillRect(tickX, floorY - 19, 5, 1, Color::hex(0xFFF3D4));

        // Title Card overlay (0.4s -> 2.4s)
        if (tAct >= 0.3f && tAct <= 2.6f) {
            float a = smoothstep(0.3f, 0.9f, tAct) * (1.0f - smoothstep(2.0f, 2.6f, tAct));
            drawBitmapTextCentered(cv, 22, "THE LAST SNOW TRAIN", Color::hex(0xFFE8BF), a);
        }
    } else {
        // UPGRADE: Dramatic Macro Pixel-Art Close-Up Insert (5.8s -> 8.2s)
        // Table planks close-up + steaming mug rim + ticket + Arthur's hand reaching & pulling back
        cv.drawDitheredVerticalGradient(0, cv.H, Color::hex(0x2B140C), Color::hex(0x4A2515), 8.0f);
        for (int y = 24; y < 140; y += 22) {
            cv.drawLine(0, y, cv.W, y, Color::hex(0x1D0D07));
        }
        cv.drawRadialGlow(142.0f, 76.0f, 110.0f, 70.0f, Color::hex(0xFFAB4A), 0.32f);

        // Ceramic teacup on upper-right
        cv.fillCircle(216, 46, 18, Color::hex(0x2B1810));
        cv.fillCircle(216, 44, 16, Color::hex(0xEFE3D0));
        cv.fillCircle(216, 44, 12, Color::hex(0x6B3A1E));

        // Crisp Train Ticket at center-right
        int tx = 148, ty = 68;
        cv.fillRect(tx + 2, ty + 2, 48, 22, Color::hex(0x180B06), 0.6f); // shadow
        cv.fillRect(tx, ty, 48, 22, Color::hex(0xF5E7C9));
        cv.fillRect(tx + 2, ty + 2, 44, 18, Color::hex(0xEAD8B4));
        cv.fillRect(tx + 4, ty + 5, 16, 2, Color::hex(0xA63434)); // red stamp
        cv.fillRect(tx + 4, ty + 11, 36, 2, Color::hex(0x3D352B));
        cv.fillRect(tx + 4, ty + 15, 24, 2, Color::hex(0x3D352B));

        // Arthur's hand entering from left, hovering with hesitation, then pulling back
        float u = (tAct - 5.8f) / 2.4f;
        float reach = (u < 0.45f) ? smoothstep(0.0f, 0.45f, u) : (1.0f - smoothstep(0.58f, 1.0f, u));
        int tremble = (u >= 0.42f && u <= 0.60f && (frameIdx % 4 < 2)) ? 1 : 0;
        int hx = static_cast<int>(lerpf(25.0f, 118.0f, reach));
        int hy = 72 + tremble;
        // Coat cuff + hand silhouette
        cv.fillRect(0, hy + 2, hx - 12, 22, Color::hex(0x1D283D));
        cv.fillRect(hx - 14, hy + 4, 24, 16, Color::hex(0xEAC2A6));
        cv.fillRect(hx + 8, hy + 6, 14, 4, Color::hex(0xEAC2A6)); // fingers reaching
        cv.fillRect(hx + 8, hy + 11, 12, 4, Color::hex(0xDFB192));
    }

    if (tAct >= 3.2f && tAct <= 6.6f) {
        float a = smoothstep(3.2f, 3.6f, tAct) * (1.0f - smoothstep(6.1f, 6.6f, tAct));
        drawBitmapTextCentered(cv, 132, "23:45 - THE LAST TRAIN LEAVES AT MIDNIGHT.", Color::hex(0xFFF2D6), a);
    }
}

inline void renderAct2(PixelCanvas& cv, int frameIdx, float tAct) {
    // Act II (10.0 -> 20.0s): Tracking Shot Along Snowy Platform Under 3 Amber Lamps
    float walkPhase = clampf(tAct / 6.4f, 0.0f, 1.0f); // Walking 0..6.4s, stop at 6.4s
    float camX = lerpf(0.0f, 165.0f, smoothstep(0.0f, 7.2f, tAct));
    int icx = static_cast<int>(std::round(camX));

    // Midnight Sky + Stars + Parallax Pine Forest
    cv.drawDitheredVerticalGradient(0, 108, Color::hex(0x060A14), Color::hex(0x121E36), 14.0f);
    for (int s = 0; s < 26; ++s) {
        int sx = static_cast<int>(hash01(s * 71u) * cv.W - icx * 0.1f);
        sx = ((sx % cv.W) + cv.W) % cv.W;
        int sy = 14 + static_cast<int>(hash01(s * 97u) * 52.0f);
        float tw = ((frameIdx + s * 5) % 40 < 20) ? 0.55f : 0.90f;
        cv.blendPixel(sx, sy, Color::hex(0xC9DCFF), tw);
    }

    drawPineForest(cv, 108, camX, Color::hex(0x0C1526), Color::hex(0x101B30), frameIdx / 3);

    // Steel Railroad Tracks in background below platform edge
    int trackY = 114;
    cv.fillRect(0, 108, cv.W, 8, Color::hex(0x111724));
    cv.drawLine(0, trackY, cv.W, trackY, Color::hex(0x46546E));
    cv.drawLine(0, trackY + 2, cv.W, trackY + 2, Color::hex(0x2B3447));

    // Snowy Platform Floor (y = 116..160)
    int platY = 118;
    cv.fillRect(0, 116, cv.W, 2, Color::hex(0x3D4C66)); // platform stone lip
    cv.drawDitheredVerticalGradient(118, cv.H, Color::hex(0xB8CCE6), Color::hex(0x768EAD), 10.0f);

    // 3 Iron Streetlamps across the 460px world
    int lampWorldXs[3] = {72, 224, 376};
    for (int i = 0; i < 3; ++i) {
        int lx = lampWorldXs[i] - icx;
        if (lx > -48 && lx < cv.W + 48) {
            float flicker = 1.0f + 0.04f * std::sin(tAct * 9.0f + i * 2.1f);
            drawStreetLamp(cv, lx, platY + 2, flicker);
        }
    }

    // Wooden Bench at world x = 354
    int benchX = 354 - icx;
    if (benchX > -40 && benchX < cv.W + 20) {
        drawWoodenBench(cv, benchX, platY + 2, false, frameIdx);
    }

    // Character positions in world space (walking from x=46 -> x=336)
    float arthurWX = lerpf(46.0f, 336.0f, walkPhase);
    float claraWX = arthurWX + 18.0f;
    bool walking = (tAct < 6.4f);
    int strideIdx = (frameIdx / 3) % 6;

    // Persistent pixel footprints pressed into snow behind characters
    int maxSteps = static_cast<int>((arthurWX - 46.0f) / 7.0f);
    for (int s = 0; s < maxSteps; ++s) {
        int fpx = 44 + s * 7 - icx;
        if (fpx >= 0 && fpx < cv.W) {
            cv.fillRect(fpx, platY + 5, 3, 1, Color::hex(0x7087A8));
            cv.fillRect(fpx + 12, platY + 7, 3, 1, Color::hex(0x7087A8));
        }
    }

    bool blink = (frameIdx % 88) >= 85;
    ArmPose arthurArm = walking ? ArmPose::Suitcase : ((tAct >= 7.2f) ? ArmPose::ReachLetter : ArmPose::Idle);
    drawCharacter(cv, static_cast<int>(arthurWX) - icx, platY + 6, false, strideIdx, walking, false, blink, arthurArm, false, frameIdx / 4);
    drawCharacter(cv, static_cast<int>(claraWX) - icx, platY + 7, true, (strideIdx + 2) % 6, walking, false, blink, ArmPose::Idle, true, frameIdx / 4);

    // Suitcase set on snow beside Arthur once stopped
    if (!walking) {
        int sx = static_cast<int>(arthurWX) - icx + 9;
        cv.fillRect(sx, platY + 1, 10, 6, Color::hex(0x0B0E18));
        cv.fillRect(sx + 1, platY + 2, 8, 4, Color::hex(0x7A4728));
    }

    // Cold Breath Puffs
    float breathA = std::fmod(tAct * 0.45f, 1.0f);
    float breathC = std::fmod(tAct * 0.45f + 0.5f, 1.0f);
    drawBreathPuff(cv, static_cast<int>(arthurWX) - icx + 5, platY - 17, breathA);
    drawBreathPuff(cv, static_cast<int>(claraWX) - icx + 5, platY - 16, breathC);

    // Distant pinprick train headlight igniting on left tracks at tAct >= 8.2s
    if (tAct >= 8.2f) {
        float u = smoothstep(8.2f, 10.0f, tAct);
        float hx = lerpf(8.0f, 34.0f, u);
        cv.drawRadialGlow(hx, static_cast<float>(trackY - 4), 6.0f + u * 26.0f, 5.0f + u * 18.0f,
                          Color::hex(0xFFD574), 0.35f + u * 0.95f);
        cv.fillCircle(static_cast<int>(hx), trackY - 4, 1 + static_cast<int>(u * 2.0f), Color::hex(0xFFF8D6));
    }

    drawSnowfall(cv, frameIdx, 18.0f, 1.0f);

    if (tAct >= 1.2f && tAct <= 4.2f) {
        float a = smoothstep(1.2f, 1.6f, tAct) * (1.0f - smoothstep(3.8f, 4.2f, tAct));
        drawBitmapTextCentered(cv, 132, "YOU STILL DON'T HAVE TO GO.", Color::hex(0xE8F1FF), a);
    } else if (tAct >= 4.8f && tAct <= 8.0f) {
        float a = smoothstep(4.8f, 5.2f, tAct) * (1.0f - smoothstep(7.5f, 8.0f, tAct));
        drawBitmapTextCentered(cv, 132, "I PROMISED I'D COME BACK IN SPRING.", Color::hex(0xFFE2D6), a);
    }
}

inline void renderAct3(PixelCanvas& cv, int frameIdx, float tAct) {
    // Act III (20.0 -> 32.0s): Hero Train Arrival + Close-Up Window Letter Exchange + Departure
    bool isWindowCloseUp = (tAct >= 6.8f && tAct < 9.3f);

    if (!isWindowCloseUp) {
        // Subtle 1px camera rumble during heavy locomotive braking (3.0s -> 4.6s)
        int shakeY = (tAct >= 2.8f && tAct <= 4.6f && (frameIdx % 3 == 0)) ? 1 : 0;

        cv.drawDitheredVerticalGradient(0, 106, Color::hex(0x060A14), Color::hex(0x13213B), 14.0f);
        drawPineForest(cv, 104, 165.0f, Color::hex(0x0C1526), Color::hex(0x111E33), frameIdx / 2);

        int railY = 114 + shakeY;
        cv.fillRect(0, 104, cv.W, 12, Color::hex(0x0E1420));
        cv.drawLine(0, railY, cv.W, railY, Color::hex(0x4E5E7A));

        // Train Motion: Enters from left -> stops at 4.5s -> departs right at 9.3s -> 12.0s
        // Align Coach #1 door/windows cleanly around x = 158..210 when stopped
        float trainFrontX;
        if (tAct < 4.5f) {
            trainFrontX = lerpf(-10.0f, 355.0f, easeOutCubic(tAct / 4.5f));
        } else if (tAct < 9.3f) {
            trainFrontX = 355.0f;
        } else {
            trainFrontX = lerpf(355.0f, 640.0f, easeInCubic((tAct - 9.3f) / 2.7f));
        }

        std::vector<std::pair<int, int>> winCenters;
        drawSteamTrain(cv, trainFrontX, railY, frameIdx, winCenters);

        // Snowy Platform Foreground + Streetlamp + Bench
        int platY = 118 + shakeY;
        cv.fillRect(0, 116 + shakeY, cv.W, 2, Color::hex(0x3D4C66));
        cv.drawDitheredVerticalGradient(platY, cv.H, Color::hex(0xB4C9E4), Color::hex(0x7089AA), 10.0f);

        // UPGRADE: Moving warm rectangular light spills projected from passing carriage windows onto platform snow!
        for (const auto& wc : winCenters) {
            if (wc.first > -10 && wc.first < cv.W + 10) {
                cv.fillRect(wc.first - 4, platY + 2, 9, 10, Color::hex(0xFFBE5C), 0.22f);
                cv.drawRadialGlow(static_cast<float>(wc.first), static_cast<float>(platY + 6), 12.0f, 6.0f, Color::hex(0xFFA83B), 0.22f);
            }
        }

        drawStreetLamp(cv, 62, platY + 2, 1.0f + 0.03f * std::sin(tAct * 11.0f));
        bool scarfOnBench = (tAct >= 5.1f);
        drawWoodenBench(cv, 84, platY + 2, scarfOnBench, frameIdx);

        // Brake steam bursts sweeping horizontally across platform at braking (4.0s -> 5.6s)
        if (tAct >= 3.8f && tAct <= 5.8f) {
            float u = (tAct - 3.8f) / 2.0f;
            float alpha = std::sin(u * PI) * 0.45f;
            for (int b = 0; b < 8; ++b) {
                int bx = 40 + b * 28 + static_cast<int>(u * 18.0f);
                int by = platY - 2 + (b % 3) * 2;
                cv.fillCircle(bx, by, 7 + (b % 4) * 2, Color::hex(0xE2EEFF), alpha);
            }
        }

        // Character Choreography in Act III
        bool blink = (frameIdx % 85) >= 82;
        if (tAct < 4.5f) {
            // Waiting as train thunders in
            drawCharacter(cv, 126, platY + 6, false, 0, false, false, blink, ArmPose::Idle, false, frameIdx / 3);
            drawCharacter(cv, 146, platY + 7, true, 0, false, false, blink, ArmPose::Idle, true, frameIdx / 3);
        } else if (tAct < 6.8f) {
            // 4.5 -> 5.2s: Clara steps back to bench, leaves crimson scarf; 5.2 -> 6.8s: boards train door (x ~ 170)
            if (tAct < 5.2f) {
                float u = (tAct - 4.5f) / 0.7f;
                int cx = static_cast<int>(lerpf(146.0f, 114.0f, u));
                drawCharacter(cv, 126, platY + 6, false, 0, false, true, blink, ArmPose::Idle, false, frameIdx / 3);
                drawCharacter(cv, cx, platY + 7, true, (frameIdx / 2) % 6, true, true, blink, ArmPose::Idle, false, frameIdx / 3);
            } else {
                float u = (tAct - 5.2f) / 1.5f;
                int cx = static_cast<int>(lerpf(114.0f, 174.0f, u));
                bool onSteps = (u > 0.85f);
                drawCharacter(cv, 126, platY + 6, false, 0, false, false, blink, ArmPose::ReachLetter, false, frameIdx / 3);
                if (!onSteps) {
                    drawCharacter(cv, cx, platY + 7, true, (frameIdx / 2) % 6, true, false, blink, ArmPose::Suitcase, false, frameIdx / 3);
                }
            }
        } else {
            // Departure (9.3s -> 12.0s): Arthur stands waving in swirling steam as train leaves
            drawCharacter(cv, 152, platY + 6, false, 0, false, false, blink, ArmPose::WaveRaised, false, frameIdx / 3);
        }

        drawSnowfall(cv, frameIdx, 36.0f, 1.35f);
    } else {
        // UPGRADE: Tight Close-Up on Glowing Carriage Window (6.8s -> 9.3s)
        // Shows Clara behind warm frosted glass, Arthur handing up the sealed letter, and Clara's hand pressed on glass
        cv.drawDitheredVerticalGradient(0, cv.H, Color::hex(0x0B1324), Color::hex(0x16243B), 12.0f);

        // Dark green-navy steel carriage siding filling frame
        cv.fillRect(0, 16, cv.W, 134, Color::hex(0x18263A));
        cv.fillRect(0, 118, cv.W, 6, Color::hex(0xA68142)); // brass waist trim

        // Large warm illuminated carriage window frame
        int wx = 78, wy = 28, ww = 128, wh = 82;
        cv.fillRect(wx - 4, wy - 4, ww + 8, wh + 8, Color::hex(0x0D1422));
        cv.drawDitheredVerticalGradient(wy, wy + wh, Color::hex(0xFFD57E), Color::hex(0xE89B42), 10.0f);
        cv.drawRadialGlow(142.0f, 68.0f, 95.0f, 65.0f, Color::hex(0xFFBD54), 0.35f);

        // Clara inside window (macro pixel portrait)
        int cx = 148, cy = 44;
        // Coat & hair
        cv.fillRect(cx - 22, cy + 32, 44, 34, Color::hex(0xD8CFC2));
        cv.fillRect(cx - 14, cy + 32, 28, 34, Color::hex(0xA69C8E));
        cv.fillRect(cx - 14, cy + 2, 28, 28, Color::hex(0x3B2322)); // beret/hair
        cv.fillRect(cx - 10, cy + 8, 20, 22, Color::hex(0xF5D2BA)); // face
        bool blink = (frameIdx % 48) >= 45;
        cv.fillRect(cx - 6, cy + 16, 3, blink ? 1 : 3, Color::hex(0x141824));
        cv.fillRect(cx + 3, cy + 16, 3, blink ? 1 : 3, Color::hex(0x141824));

        // Window glass frost edges + horizontal sash (half-open at bottom)
        float u = (tAct - 6.8f) / 2.5f;
        // Arthur's hand reaches from lower-left foreground with the sealed letter (0.0 -> 0.55)
        if (u < 0.62f) {
            float reach = smoothstep(0.0f, 0.42f, u);
            int hx = static_cast<int>(lerpf(22.0f, 108.0f, reach));
            int hy = static_cast<int>(lerpf(145.0f, 92.0f, reach));
            cv.drawLine(0, 155, hx, hy + 8, Color::hex(0x1E2A40));
            cv.fillRect(0, hy + 4, hx, 18, Color::hex(0x1E2A40));
            cv.fillRect(hx - 4, hy, 14, 12, Color::hex(0xEAC2A6));
            // Sealed envelope transferred
            if (u < 0.48f) {
                cv.fillRect(hx + 6, hy - 10, 18, 12, Color::hex(0xFFF3D8));
                cv.fillRect(hx + 13, hy - 5, 4, 4, Color::hex(0xDC2F40));
            }
        }
        // Clara's palm presses gently against the warm glass (0.45 -> 1.0)
        if (u >= 0.42f) {
            float pAlpha = smoothstep(0.42f, 0.65f, u);
            cv.fillRect(112, 74, 12, 16, Color::hex(0xF5D2BA), pAlpha);
            cv.fillRect(112, 68, 2, 7, Color::hex(0xF5D2BA), pAlpha);
            cv.fillRect(115, 66, 2, 9, Color::hex(0xF5D2BA), pAlpha);
            cv.fillRect(118, 67, 2, 8, Color::hex(0xF5D2BA), pAlpha);
            cv.fillRect(121, 70, 2, 6, Color::hex(0xF5D2BA), pAlpha);
        }

        // Diagonal glass reflection sheen
        cv.drawLine(wx + 8, wy + 70, wx + 50, wy + 10, Color::hex(0xFFF9E6), 0.35f);
        cv.drawLine(wx + 18, wy + 75, wx + 66, wy + 12, Color::hex(0xFFF9E6), 0.25f);
        drawSnowfall(cv, frameIdx, 30.0f, 0.7f);
    }

    if (tAct >= 6.2f && tAct <= 9.4f) {
        float a = smoothstep(6.2f, 6.6f, tAct) * (1.0f - smoothstep(8.9f, 9.4f, tAct));
        drawBitmapTextCentered(cv, 132, "READ THIS AFTER YOU CROSS THE RIVER.", Color::hex(0xFFF3D4), a);
    }
}

inline void renderAct4(PixelCanvas& cv, int frameIdx, float tAct) {
    // Act IV (32.0 -> 40.0s): Rule-of-Thirds Lonely Platform + Shrinking Red Tail-Light + Crimson Scarf
    // Subtle haunting camera drift rightward (0 -> 10px) at end
    float drift = smoothstep(4.0f, 8.0f, tAct) * 10.0f;
    int icx = static_cast<int>(std::round(drift));

    cv.drawDitheredVerticalGradient(0, 106, Color::hex(0x050811), Color::hex(0x101B30), 14.0f);
    drawPineForest(cv, 104, 165.0f + drift, Color::hex(0x0B1322), Color::hex(0x0F192E), frameIdx / 4);

    // Tracks receding across right two-thirds of frame
    int railY = 114;
    cv.fillRect(0, 104, cv.W, 12, Color::hex(0x0C111C));
    cv.drawLine(0, railY, cv.W, railY, Color::hex(0x3E4B63));

    // Shrinking red tail-lantern on tracks (0.0s -> 3.4s)
    if (tAct < 3.6f) {
        float u = tAct / 3.6f;
        int tx = static_cast<int>(lerpf(195.0f, 282.0f, u)) - icx;
        float glowSize = lerpf(16.0f, 3.0f, u);
        float str = (1.0f - u) * 0.90f;
        cv.drawRadialGlow(static_cast<float>(tx), static_cast<float>(railY - 12), glowSize, glowSize, Color::hex(0xFF2838), str);
        cv.putPixel(tx, railY - 12, Color::hex(0xFF5460));
    }

    // Platform snow
    int platY = 118;
    cv.fillRect(0, 116, cv.W, 2, Color::hex(0x38465E));
    cv.drawDitheredVerticalGradient(platY, cv.H, Color::hex(0xAEC4E0), Color::hex(0x6982A3), 10.0f);

    // Left-Third Composition: Streetlamp (x=62), Bench with bright Crimson Scarf (x=76), Arthur
    drawStreetLamp(cv, 62 - icx, platY + 2, 1.0f + 0.05f * std::sin(tAct * 8.0f));
    drawWoodenBench(cv, 76 - icx, platY + 2, true, frameIdx);

    bool blink = (frameIdx % 96) >= 93;
    if (tAct < 3.4f) {
        // Waving until red light vanishes
        drawCharacter(cv, 114 - icx, platY + 6, false, 0, false, false, blink, ArmPose::WaveRaised, false, frameIdx / 4);
    } else if (tAct < 5.6f) {
        // Lowers arm, turns toward bench, takes 2 slow steps toward the crimson scarf
        float u = smoothstep(3.8f, 5.6f, tAct);
        bool walking = (tAct >= 3.8f && tAct <= 5.5f);
        int ax = static_cast<int>(lerpf(114.0f, 88.0f, u)) - icx;
        drawCharacter(cv, ax, platY + 6, false, (frameIdx / 4) % 6, walking, true, blink, ArmPose::Idle, false, frameIdx / 4);
    } else {
        // Sits quietly beside the crimson scarf on the bench as snow softens the tracks
        drawCharacter(cv, 85 - icx, platY + 5, false, 0, false, false, blink, ArmPose::Idle, false, frameIdx / 4, true);
    }

    drawSnowfall(cv, frameIdx, 14.0f, 1.05f);

    if (tAct >= 2.2f && tAct <= 5.8f) {
        float a = smoothstep(2.2f, 2.7f, tAct) * (1.0f - smoothstep(5.3f, 5.8f, tAct));
        drawBitmapTextCentered(cv, 132, "SOME GOODBYES NEVER REALLY LEAVE.", Color::hex(0xDCEBFF), a);
    }
}

// ============================================================================
// 8. FULL FRAME COMPOSITOR, BAYER DITHER QUANTIZATION & INTEGER UPSCALER
// ============================================================================
inline void renderFrameToRGB24(int frameIdx, PixelCanvas& cv, std::vector<uint8_t>& rgbOut, int outW, int outH, int scale) {
    float t = static_cast<float>(frameIdx) / static_cast<float>(FPS);
    cv.clear(Color(0, 0, 0));

    float fade = 1.0f;
    if (t < 10.0f) {
        renderAct1(cv, frameIdx, t);
        if (t < 0.8f) fade = smoothstep(0.0f, 0.8f, t);
        if (t > 9.4f) fade = 1.0f - smoothstep(9.4f, 10.0f, t);
    } else if (t < 20.0f) {
        renderAct2(cv, frameIdx, t - 10.0f);
        if (t < 10.4f) fade = smoothstep(10.0f, 10.4f, t);
    } else if (t < 32.0f) {
        renderAct3(cv, frameIdx, t - 20.0f);
    } else {
        renderAct4(cv, frameIdx, t - 32.0f);
        if (t > 38.8f) fade = 1.0f - smoothstep(38.8f, 40.0f, t);
    }

    // 12px native cinema letterbox bars (top & bottom)
    for (int y = 0; y < 12; ++y) {
        for (int x = 0; x < NATIVE_W; ++x) {
            cv.putPixel(x, y, Color(0, 0, 0), true);
            cv.putPixel(x, NATIVE_H - 1 - y, Color(0, 0, 0), true);
        }
    }

    // Apply Bayer 4x4 ordered dither quantization on native 284x160 pixels,
    // then crisp exact integer nearest-neighbor upscale into output RGB24 buffer.
    std::memset(rgbOut.data(), 0, rgbOut.size());
    const int xOffset = (outW - NATIVE_W * scale) / 2;
    const int yOffset = (outH - NATIVE_H * scale) / 2;

    #pragma omp parallel for schedule(dynamic, 16)
    for (int ny = 0; ny < NATIVE_H; ++ny) {
        for (int nx = 0; nx < NATIVE_W; ++nx) {
            int nIdx = ny * NATIVE_W + nx;
            Color c = cv.buf[nIdx] * fade;

            uint8_t r8, g8, b8;
            if (cv.uiMask[nIdx]) {
                r8 = static_cast<uint8_t>(clampf(c.r, 0.0f, 1.0f) * 255.0f + 0.5f);
                g8 = static_cast<uint8_t>(clampf(c.g, 0.0f, 1.0f) * 255.0f + 0.5f);
                b8 = static_cast<uint8_t>(clampf(c.b, 0.0f, 1.0f) * 255.0f + 0.5f);
            } else {
                // Retro pixel-art palette quantization + Bayer dither
                constexpr float Q = 28.0f;
                float d = bayer4x4(nx, ny) / Q;
                float qr = std::floor(clampf(c.r + d, 0.0f, 1.0f) * Q + 0.5f) / Q;
                float qg = std::floor(clampf(c.g + d, 0.0f, 1.0f) * Q + 0.5f) / Q;
                float qb = std::floor(clampf(c.b + d, 0.0f, 1.0f) * Q + 0.5f) / Q;
                r8 = static_cast<uint8_t>(qr * 255.0f + 0.5f);
                g8 = static_cast<uint8_t>(qg * 255.0f + 0.5f);
                b8 = static_cast<uint8_t>(qb * 255.0f + 0.5f);
            }

            for (int sy = 0; sy < scale; ++sy) {
                int oy = yOffset + ny * scale + sy;
                if (oy < 0 || oy >= outH) continue;
                for (int sx = 0; sx < scale; ++sx) {
                    int ox = xOffset + nx * scale + sx;
                    if (ox < 0 || ox >= outW) continue;
                    int outIdx = (oy * outW + ox) * 3;
                    rgbOut[outIdx + 0] = r8;
                    rgbOut[outIdx + 1] = g8;
                    rgbOut[outIdx + 2] = b8;
                }
            }
        }
    }
}

} // namespace snowtrain

// ============================================================================
// 9. CLI ENTRYPOINT & FFMPEG RGB24 PIPE
// ============================================================================
int main(int argc, char** argv) {
    bool previewMode = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--preview") previewMode = true;
        else if (arg == "--final") previewMode = false;
        else {
            std::fprintf(stderr, "Usage: %s [--final | --preview]\n", argv[0]);
            return 1;
        }
    }

    // Final: 854x480 (3x exact upscale of 284x160 + 1px side borders)
    // Preview: 568x320 (2x exact upscale of 284x160)
    const int W = previewMode ? 568 : 854;
    const int H = previewMode ? 320 : 480;
    const int scale = previewMode ? 2 : 3;
    const std::string outFile = previewMode ? "last_snow_train_preview.mp4" : "last_snow_train.mp4";

    std::fprintf(stderr, "============================================================\n");
    std::fprintf(stderr, "  THE LAST SNOW TRAIN | 40.0s 2D Pixel-Art Dramatic Short\n");
    std::fprintf(stderr, "  Mode: %s | %dx%d @ %d FPS (%d frames) | Scale: %dx\n",
                 previewMode ? "PREVIEW" : "FINAL", W, H, snowtrain::FPS, snowtrain::TOTAL_FRAMES, scale);
    std::fprintf(stderr, "  Output: %s\n", outFile.c_str());
    std::fprintf(stderr, "============================================================\n");

    char cmd[512];
    std::snprintf(
        cmd, sizeof(cmd),
        "ffmpeg -y -f rawvideo -pix_fmt rgb24 -s %dx%d -r %d -i - -c:v libx264 -preset fast -crf 16 -pix_fmt yuv420p %s",
        W, H, snowtrain::FPS, outFile.c_str()
    );

    FILE* pipe = POPEN_FN(cmd, POPEN_MODE);
    if (!pipe) {
        std::fprintf(stderr, "ERROR: Failed to open FFmpeg pipe. Ensure ffmpeg is on PATH.\n");
        return 1;
    }

    snowtrain::PixelCanvas canvas;
    std::vector<uint8_t> rgbOut(W * H * 3);
    const auto tStart = std::chrono::steady_clock::now();

    for (int f = 0; f < snowtrain::TOTAL_FRAMES; ++f) {
        snowtrain::renderFrameToRGB24(f, canvas, rgbOut, W, H, scale);
        if (std::fwrite(rgbOut.data(), 1, rgbOut.size(), pipe) != rgbOut.size()) {
            std::fprintf(stderr, "\nERROR: Failed writing frame %d to FFmpeg.\n", f);
            PCLOSE_FN(pipe);
            return 1;
        }

        const auto tNow = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(tNow - tStart).count();
        double fps = static_cast<double>(f + 1) / std::max(elapsed, 1e-6);
        double eta = static_cast<double>(snowtrain::TOTAL_FRAMES - f - 1) / std::max(fps, 1e-6);
        std::fprintf(stderr, "\rFrame %3d/%3d | %5.1f%% | %6.1f fps | ETA %02dm %02ds  ",
                     f + 1, snowtrain::TOTAL_FRAMES,
                     100.0 * (f + 1) / snowtrain::TOTAL_FRAMES,
                     fps, static_cast<int>(eta) / 60, static_cast<int>(eta) % 60);
        std::fflush(stderr);
    }

    int rc = PCLOSE_FN(pipe);
    double totalSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
    std::fprintf(stderr, "\nCompleted in %.2fs -> %s (FFmpeg exit %d)\n", totalSec, outFile.c_str(), rc);
    return rc == 0 ? 0 : 1;
}