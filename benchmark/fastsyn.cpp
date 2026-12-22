#include "workers.h"
// Native 128 x 128 synthetic camera paths, z-up world, OpenCV axes.
// c++ -std=c++17 -O3 -ffp-contract=fast -shared -fPIC fastsyn.cpp -o libfastsyn.so
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>

namespace {
using Byte = std::uint8_t;
// Clang/GCC vector extension, BGR plus one spare lane.
using Color = float __attribute__((vector_size(16)));
constexpr int W = 128;
constexpr int N = W * W;
constexpr int FrameBytes = 3 * N;

inline float clamp(float x, float upper = 1.f) {
    return std::min(upper, std::max(0.f, x));
}
inline float sq(float x) { return x * x; }
inline float norm(float x, float y) { return std::sqrt(x * x + y * y); }
inline Color mix(Color a, Color b, float t) { return a + (b - a) * t; }

// Fourth-root compression approximates log-space averaging with a cheap inverse.
inline Color encode(Color x) {
    for (int i = 0; i < 4; ++i) x[i] = std::sqrt(std::sqrt(x[i] + 10.f));
    return x;
}
inline Color decode(Color x) {
    x *= x;
    return x * x - 10.f;
}
inline void store(Byte* p, Color x) {
    for (int c = 0; c < 3; ++c) p[c] = Byte(clamp(x[c] + .5f, 255.f));
}
inline Color sample(const Color* base, int w, float u, float v) {
    u = clamp(u, w - 1.0001f);
    v = clamp(v, w - 1.0001f);
    int x = int(u), y = int(v);
    const Color* p = base + y * w + x;
    return mix(mix(p[0], p[1], u - x), mix(p[w], p[w + 1], u - x), v - y);
}

// The four mip levels, sky color, and two lighting profiles come only from
// the input image. No state is shared across clips.
struct Scene {
    Color pixels[N + N/4 + N/16 + N/64];
    Color shadow[W], local[W], sky = {};
    float neutral[N], blue = 0.f;

    explicit Scene(const Byte* image) {
        Color reciprocal[W] = {}, root[W] = {}, meanR = {}, meanL = {};
        float gray[N], smooth[N];
        float lo = 255.f, hi = 0.f;
        for (int i = 0; i < N; ++i) {
            const Byte* p = image + 3*i;
            Color v = {float(p[0]), float(p[1]), float(p[2]), 0.f};
            pixels[i] = encode(v);
            if (i < 16 * W) {
                float weight = clamp((v[0] - v[2] - 5) / 28) * clamp((v[0] - 80) / 60);
                sky += v * weight;
                blue += weight;
            }
            reciprocal[i/W] += 1.f / (v + 2.f);
            Color t;
            for (int j = 0; j < 4; ++j) t[j] = std::sqrt(v[j]);
            root[i/W] += t;
            gray[i] = v[0] * .114f + v[1] * .587f + v[2] * .299f;
            lo = std::min(lo, gray[i]);
            hi = std::max(hi, gray[i]);
            float range = std::max({v[0], v[1], v[2]}) - std::min({v[0], v[1], v[2]});
            smooth[i] = clamp(1.f - range / 60.f);
        }
        sky = encode(sky * (.76f / std::max(blue, 1.f)));
        blue = .9f * clamp(blue / (16.f * W * .4f)) * clamp((hi - lo) / 40.f);
        for (int y = 0; y < W; ++y) {
            reciprocal[y] *= 1.f / W;
            root[y] *= 1.f / W;
            meanR += reciprocal[y] * (1.f / W);
            meanL += root[y] * (1.f / W);
        }
        // A regularized harmonic mean resists specular highlights in dark
        // scenes. Blend toward the brighter root mean as illumination rises.
        float coeff[65], total = 0;
        for (int t = -32; t <= 32; ++t) {
            coeff[t+32] = std::exp(-.005f * t * t);
            total += coeff[t+32];
        }
        for (int y = 0; y < W; ++y) {
            Color a = {}, b = {};
            for (int t = -32; t <= 32; ++t) {
                int row = std::clamp(y + t, 0, W - 1);
                a += reciprocal[row] * coeff[t+32];
                b += root[row] * coeff[t+32];
            }
            a = mix(a / total, meanR, .1f);
            b = mix(b / total, meanL, .1f);
            shadow[y] = 1.f / a - 2.f;
            local[y] = b * b;
            float lum = .5f * shadow[y][1] + .25f * (shadow[y][0] + shadow[y][2]);
            shadow[y] = mix(shadow[y], local[y], .6f * clamp((lum - 40.f) / 45.f));
        }
        equipment(gray, smooth);
        Color* prev = pixels;
        for (int w = W; w > 16; w /= 2) {
            Color* cur = prev + w*w;
            for (int y = 0; y < w; y += 2) {
                for (int x = 0; x < w; x += 2) {
                    auto p = prev + y*w + x;
                    cur[(y/2)*(w/2) + x/2] = (p[0] + p[1] + p[w] + p[w+1]) * .25f;
                }
            }
            prev = cur;
        }
    }

    // A weak foreground cue for smooth metallic equipment along the edges.
    void equipment(const float* gray, float* smooth) {
        float tmp[N];
        for (int y = 1; y < W - 1; ++y) {
            for (int x = 1; x < W - 1; ++x) {
                int i = y*W + x;
                float neighbors = .125f * (gray[i-1] + gray[i+1] + gray[i-W] + gray[i+W]
                    + gray[i-W-1] + gray[i-W+1] + gray[i+W-1] + gray[i+W+1]);
                smooth[i] *= clamp(1 - std::abs(gray[i] - neighbors) / 17);
            }
        }
        for (int y = 0; y < W; ++y) {
            float sum = 0;
            for (int x = -8; x < 8; ++x) sum += smooth[y*W + std::max(0, x)];
            for (int x = 0; x < W; ++x) {
                sum += smooth[y*W + std::min(W-1, x+8)];
                tmp[y*W+x] = sum / 17;
                sum -= smooth[y*W + std::max(0, x-8)];
            }
        }
        for (int x = 0; x < W; ++x) {
            float sum = 0;
            for (int y = -8; y < 8; ++y) sum += tmp[std::max(0, y)*W + x];
            float side = clamp((std::abs((x + .5f) / W - .5f) - .16f) / .16f);
            for (int y = 0; y < W; ++y) {
                sum += tmp[std::min(W-1, y+8)*W + x];
                float lower = clamp(((y + .5f) / W - .1f) / .3f);
                neutral[y*W+x] = side * lower * clamp(sum / 17) * .45f;
                sum -= tmp[std::max(0, y-8)*W + x];
            }
        }
    }

    // Blur the projected scene as parallax uncertainty grows.
    inline Color filtered(float u, float v, float spread) const {
        if (spread <= 5) return sample(pixels, W, u, v);
        float x = u + .5f, y = v + .5f;
        if (spread > 30) return sample(pixels + N + N/4 + N/16, 16, x/8 - .5f, y/8 - .5f);
        if (spread > 15) return sample(pixels + N + N/4, 32, x/4 - .5f, y/4 - .5f);
        Color half = sample(pixels + N, 64, x/2 - .5f, y/2 - .5f);
        return mix(sample(pixels, W, u, v), half, .1f * spread - .5f);
    }
};

// A nearby camera pivot is evidence for an over-the-shoulder camera.
// Approximate the attached foreground by an ellipsoid and tapered torso.
struct Orbit {
    float weight = 0, side = 0;
    float center, mid, rx, ry, dx, dy, ox, oy;

    void infer(float a, float b, const float t[3], float f, float g, float c, float d) {
        // Solve (I - R) p = t on camera x,z using the yaw block.
        float det = a*a + b*b;
        if (det <= .0001f || std::abs(t[1]) >= .075f) return;
        float u = (a*t[0] + b*t[2]) / det;
        float z = (a*t[2] - b*t[0]) / det;
        if (z <= .12f || z >= .9f) return;
        weight = clamp((.92f - norm(u, z)) / .4f);
        side = std::abs(u);
        weight *= clamp(side / (.35f*z));
        // Tangent bounds for a perspective projection with a lateral offset.
        constexpr float radius = .10f, halfHeight = .115f;
        float z2 = z*z - std::min(radius*radius, .5f*z*z);
        center = c + f*u*z/z2;
        mid = d - .007f*g/z;
        rx = z2 / (f*radius*std::sqrt(z2 + u*u));
        ry = std::sqrt(z2) / (g*halfHeight);
        dx = z/f;
        dy = z/g;
        ox = -c*dx - u;
        oy = -d*dy;
    }

    inline float mask(float x, float y) const {
        float r = norm((x - center)*rx, (y - mid)*ry);
        float head = clamp(.5f + (1 - r) / .21f);
        float lateral = std::abs(dx*x + ox), below = dy*y + oy;
        float neck = clamp((.061f - lateral) / .018f + .5f) * clamp((below - .035f) / .018f);
        float shoulder = clamp((.18f - lateral) / .019f + .5f)
                       * clamp((below - .117f - lateral*.23f) / .025f);
        return weight * std::max({head, neck, shoulder});
    }
};

struct View {
    // Inverse warp q = (A * pixel + shift / depth), then divide by q.z.
    float A[3][3], shift[3], down[3], invHeight[3];
    float f, g, c, d, fx, fy, cx, cy, cos0, sin0;
    float travel, steady, fade, smooth, sideHold[W];
    int anchorWidth;
    Color profile[W];
    Orbit orbit;

    View(const Scene& scene, const double* start, const double* now,
         const double* k0, const double* k) {
        f = k0[0]; g = k0[4]; c = k0[2] - .5; d = k0[5] - .5;
        fx = 1.f/k[0]; fy = 1.f/k[4]; cx = k[2] - .5; cy = k[5] - .5;
        float r[3][3] = {}, t[3] = {};
        for (int i = 0; i < 3; ++i) {
            for (int m = 0; m < 3; ++m) {
                for (int j = 0; j < 3; ++j) r[i][j] += start[4*m+i] * now[4*m+j];
                t[i] += start[4*m+i] * (now[m*4+3] - start[m*4+3]);
            }
        }
        float trace = r[0][0] + r[1][1] + r[2][2];
        float angle = std::acos(std::clamp((trace - 1) * .5f, -1.f, 1.f));
        travel = std::sqrt(sq(t[0]) + sq(t[1]) + sq(t[2]));
        fade = 1.f / (1 + 2.75f * clamp(travel + angle));
        smooth = clamp(travel * .5f) / 40;
        float h = start[11] >= 1.3 && start[11] <= 2. ? float(start[11]) : 1.6f;
        float dz = float(now[11] - start[11]);
        invHeight[0] = 1.f / std::max(.5f, h + dz);
        invHeight[1] = 1.f / std::max(.5f, h*.9f + dz);
        invHeight[2] = 1.f / std::max(.5f, h*1.1f + dz);
        down[0] = -now[8]*fx;
        down[1] = -now[9]*fy;
        down[2] = -now[10] - down[0]*cx - down[1]*cy;
        sin0 = float(start[10]);
        cos0 = std::sqrt(std::max(0.f, 1.f - sq(sin0)));
        for (int i = 0; i < 3; ++i) {
            A[i][0] = r[i][0] * fx;
            A[i][1] = r[i][1] * fy;
            A[i][2] = r[i][2] - A[i][0]*cx - A[i][1]*cy;
        }
        shift[0] = t[0]*f + c*t[2];
        shift[1] = t[1]*g + d*t[2];
        shift[2] = t[2];
        for (int i = 0; i < 3; ++i) {
            A[0][i] = f*A[0][i] + c*A[2][i];
            A[1][i] = g*A[1][i] + d*A[2][i];
        }
        orbit.infer(1 - r[0][0], r[0][2], t, f, g, c, d);
        steady = orbit.weight + (1 - orbit.weight)/(1 + sq(travel / .9f));
        float light = steady * (.5f + .5f * orbit.weight * clamp(orbit.side / .15f));
        light *= 1 + .15f * orbit.weight * clamp((orbit.side - .08f) / .12f);
        for (int i = 0; i < W; ++i) {
            profile[i] = encode(mix(scene.shadow[i], scene.local[i], light));
            sideHold[i] = 1 - clamp(travel/3) * clamp(2*(.85f - std::abs(i - c)/f));
        }
        float blur = .05f + .55f * (travel + angle) * (1 - orbit.weight);
        anchorWidth = blur < .55f ? 128 : blur < 1.2f ? 64 : blur < 2.5f ? 32 : 16;
    }

    inline Color background(const Scene& scene, float vertical, float ray2) const {
        float horizontal = std::sqrt(std::max(0.f, ray2 - sq(vertical)));
        float tangent = (vertical*cos0 + horizontal*sin0) /
                        std::max(.001f, horizontal*cos0 - vertical*sin0);
        float elevation = g*tangent + d;
        if (elevation < 0) return mix(profile[0], scene.sky, scene.blue * clamp(-elevation/16));
        float row = clamp(elevation, W - 1.0001f);
        int i = int(row);
        return mix(profile[i], profile[i+1], row - i);
    }
};

template<int Step, int Planes, bool Attached>
void draw(const Scene& scene, const View& view, Byte* dest) {
    static_assert(Step == 1 || Step == 2);
    constexpr int M = W / Step;
    constexpr int count = Step == 1 ? M : M + 1;
    constexpr float invDepth[3] = {.04f, .02f, 1.f/15};
    constexpr float weights[3] = {Planes == 1 ? 1.f : .5f, .25f, .25f};
    Color rows[2][M+1];
    const auto& a = view.A;
    const auto& t = view.shift;
    const Color* anchor = scene.pixels;
    int width = W;
    while (width > view.anchorWidth) {
        anchor += width*width;
        width /= 2;
    }
    float scale = float(width) / W;
    for (int j = 0; j < count; ++j) {
        Color* line = rows[j%2];
        int y = std::min(W-1, j*Step);
        float ox = a[0][1]*y + a[0][2], oy = a[1][1]*y + a[1][2], oz = a[2][1]*y + a[2][2];
        float rayBase = 1 + sq((y - view.cy) * view.fy);
        float downBase = view.down[1]*y + view.down[2];
        for (int i = 0; i < count; ++i) {
            int x = std::min(W-1, i*Step);
            float down = downBase + view.down[0]*x;
            Color bg = view.background(scene, down, rayBase + sq((x - view.cx) * view.fx));
            Color result = bg;
            float xu = ox + a[0][0]*x, yv = oy + a[1][0]*x, zz = oz + a[2][0]*x;
            for (int m = 0; m < Planes; ++m) {
                // Intersect the ground or the backdrop, whichever is nearer.
                float rho = std::max(invDepth[m], down * view.invHeight[m]);
                float den = zz + t[2]*rho;
                if (den < .01f) continue;
                float iz = 1.f / den;
                float u = (xu + t[0]*rho)*iz, v = (yv + t[1]*rho)*iz;
                float edge = 64.5f - std::max(std::abs(u - 63.5f), std::abs(v - 63.5f));
                if (edge <= 0) continue;
                float spread = norm(t[0] - u*t[2], t[1] - v*t[2]) * rho * iz;
                float trust = clamp(edge * view.fade)/(1 + spread * view.smooth);
                if constexpr (Attached) {
                    // Suppress the displaced copy of the foreground.
                    trust *= 1 - view.orbit.mask(u, v) * (.4f + .6f*view.steady)
                                 * clamp(norm(u - x, v - y) / 7);
                }
                result += (scene.filtered(u, v, spread) - bg) * (trust * weights[m]);
            }
            result = decode(result);
            float hold = scene.neutral[y*W+x] * view.sideHold[x];
            if constexpr (Attached) {
                float body = view.orbit.mask(x, y);
                hold += body * (.12f + .88f*view.steady - hold);
            }
            if (hold > .0001f) {
                Color fixed = width == W ? anchor[y*W+x]
                    : sample(anchor, width, (x + .5f)*scale - .5f, (y + .5f)*scale - .5f);
                result = mix(result, decode(fixed), hold);
            }
            if constexpr (Step == 1) {
                store(dest, result);
                dest += 3;
            } else {
                line[i] = result;
            }
        }
        if constexpr (Step == 2) {
            if (j == 0) continue;
            // Interpolate between samples, retaining exact edge positions.
            Color* prev = rows[1 - j%2];
            for (int dy = 0; dy < 2; ++dy) {
                float alpha = dy * (j == M ? 1.f : .5f);
                Color left = mix(prev[0], line[0], alpha);
                for (int i = 0; i < M; ++i) {
                    Color right = mix(prev[i+1], line[i+1], alpha);
                    store(dest, left);
                    store(dest+3, i+1 == M ? right : (left + right)*.5f);
                    dest += 6;
                    left = right;
                }
            }
        }
    }
}

inline bool initial(const double* a, const double* b, int n) {
    for (int j = 0; j < n; ++j) if (std::abs(a[j] - b[j]) > 1e-5) return false;
    return true;
}
} // namespace

extern "C" void fastsyn(const Byte* image, const double* cam, const double* k,
                        int frames, Byte* base, int workers) {
    auto scene = std::make_unique<Scene>(image);
    render_frames(frames, workers, [&](int i) {
        Byte* output = base + size_t(i)*FrameBytes;
        const double* now = cam + 16*i;
        const double* lens = k + 9*i;
        if (initial(cam, now, 16) && initial(k, lens, 9)) {
            std::memcpy(output, image, FrameBytes);
            return;
        }
        // Exact repeated cameras have identical static-scene projections.
        if (workers == 1 && i && !std::memcmp(now, now-16, 16*sizeof(double)) &&
                 !std::memcmp(lens, lens-9, 9*sizeof(double))) {
            std::memcpy(output, output - FrameBytes, FrameBytes);
            return;
        }
        View view(*scene, cam, now, k, lens);
        // Small baselines need only one surface estimate. As translation
        // increases, average three geometries and relax spatial resolution.
        if (view.orbit.weight > 0) draw<1, 1, true>(*scene, view, output);
        else if (view.travel < .35f) draw<1, 1, false>(*scene, view, output);
        else if (view.travel < 3.f) draw<1, 3, false>(*scene, view, output);
        else draw<2, 3, false>(*scene, view, output);
    });
}
