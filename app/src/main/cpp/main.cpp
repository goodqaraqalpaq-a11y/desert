#include <android/log.h>
#include <android/input.h>
#include <android/native_activity.h>
#include <android_native_app_glue.h>
#include <EGL/egl.h>
#include <GLES3/gl3.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <vector>

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "DesertRaceway", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "DesertRaceway", __VA_ARGS__)

static constexpr float PI = 3.14159265359f;
static constexpr float TAU = 6.28318530718f;
static constexpr int TRACK_N = 1200;
static constexpr int AI_COUNT = 12;
static constexpr int TOTAL_CARS = AI_COUNT + 1;
static constexpr int LAPS = 3;

// ==================== Math ====================
struct Vec3 {
    float x = 0, y = 0, z = 0;
    Vec3() = default;
    Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    static float dot(const Vec3& a, const Vec3& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
    static Vec3 cross(const Vec3& a, const Vec3& b) {
        return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
    }
    float lenSq() const { return x*x + y*y + z*z; }
    float len() const { return std::sqrt(lenSq()); }
    Vec3 norm() const {
        float l = len();
        return l > 1e-6f ? Vec3{x/l, y/l, z/l} : Vec3{0, 1, 0};
    }
    static Vec3 lerp(const Vec3& a, const Vec3& b, float t) {
        return {a.x + (b.x - a.x)*t, a.y + (b.y - a.y)*t, a.z + (b.z - a.z)*t};
    }
};

struct Mat4 {
    float m[16] = {};
    static Mat4 identity() {
        Mat4 r; r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f; return r;
    }
    static Mat4 mul(const Mat4& a, const Mat4& b) {
        Mat4 r;
        for (int c = 0; c < 4; ++c)
            for (int row = 0; row < 4; ++row)
                r.m[c*4+row] = a.m[0*4+row]*b.m[c*4+0] + a.m[1*4+row]*b.m[c*4+1]
                             + a.m[2*4+row]*b.m[c*4+2] + a.m[3*4+row]*b.m[c*4+3];
        return r;
    }
    static Mat4 perspective(float fovDeg, float aspect, float zNear, float zFar) {
        float f = 1.0f / std::tan(fovDeg * PI / 360.0f);
        Mat4 r;
        r.m[0] = f / aspect;
        r.m[5] = f;
        r.m[10] = (zFar + zNear) / (zNear - zFar);
        r.m[11] = -1.0f;
        r.m[14] = (2.0f * zFar * zNear) / (zNear - zFar);
        return r;
    }
    static Mat4 lookAt(const Vec3& eye, const Vec3& center, const Vec3& up) {
        Vec3 f = (center - eye).norm();
        Vec3 s = Vec3::cross(f, up).norm();
        Vec3 u = Vec3::cross(s, f);
        Mat4 r = identity();
        r.m[0] = s.x; r.m[4] = s.y; r.m[8]  = s.z;
        r.m[1] = u.x; r.m[5] = u.y; r.m[9]  = u.z;
        r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z;
        r.m[12] = -Vec3::dot(s, eye);
        r.m[13] = -Vec3::dot(u, eye);
        r.m[14] = Vec3::dot(f, eye);
        return r;
    }
    static Mat4 modelTRS(const Vec3& pos, float yaw, float pitch) {
        float cy = std::cos(yaw), sy = std::sin(yaw);
        float cp = std::cos(pitch), sp = std::sin(pitch);
        Mat4 ry = identity();
        ry.m[0] = cy; ry.m[2] = -sy; ry.m[8] = sy; ry.m[10] = cy;
        Mat4 rx = identity();
        rx.m[5] = cp; rx.m[6] = sp; rx.m[9] = -sp; rx.m[10] = cp;
        Mat4 t = identity();
        t.m[12] = pos.x; t.m[13] = pos.y; t.m[14] = pos.z;
        return mul(t, mul(ry, rx));
    }
};

struct Color {
    float r, g, b;
    static Color hex(uint32_t c, float mul = 1.0f) {
        return {((c >> 16) & 0xFF) / 255.0f * mul,
                ((c >> 8) & 0xFF) / 255.0f * mul,
                (c & 0xFF) / 255.0f * mul};
    }
    static Color hsl(float h, float s, float l) {
        h = h - std::floor(h);
        float c = (1.0f - std::fabs(2.0f * l - 1.0f)) * s;
        float x = c * (1.0f - std::fabs(std::fmod(h * 6.0f, 2.0f) - 1.0f));
        float m = l - c * 0.5f;
        float r = 0, g = 0, b = 0;
        if (h < 1/6.f)      { r = c; g = x; }
        else if (h < 2/6.f) { r = x; g = c; }
        else if (h < 3/6.f) { g = c; b = x; }
        else if (h < 4/6.f) { g = x; b = c; }
        else if (h < 5/6.f) { r = x; b = c; }
        else                { r = c; b = x; }
        return {r + m, g + m, b + m};
    }
};

// ==================== Noise & RNG ====================
static int64_t gSeed = 7;
static float rnd(float a = 0.0f, float b = 1.0f) {
    gSeed = (gSeed * 16807) % 2147483647;
    return a + (b - a) * (float(gSeed) / 2147483647.0f);
}
static float hash2(float x, float y) {
    float s = std::sin(x * 127.1f + y * 311.7f) * 43758.5453f;
    return s - std::floor(s);
}
static float noise2(float x, float y) {
    float ix = std::floor(x), iy = std::floor(y);
    float fx = x - ix, fy = y - iy;
    float u = fx * fx * (3.0f - 2.0f * fx);
    float v = fy * fy * (3.0f - 2.0f * fy);
    float a = hash2(ix, iy), b = hash2(ix + 1, iy);
    float c = hash2(ix, iy + 1), d = hash2(ix + 1, iy + 1);
    return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}
static float fbm(float x, float y, int oct = 4) {
    float s = 0, a = 0.5f;
    for (int k = 0; k < oct; ++k) {
        s += a * noise2(x, y);
        x *= 2.03f; y *= 2.03f; a *= 0.5f;
    }
    return s;
}
static int wrapIdx(int i) { return ((i % TRACK_N) + TRACK_N) % TRACK_N; }

// ==================== Mesh Builder ====================
struct Vertex {
    float x, y, z;
    float nx, ny, nz;
    float r, g, b;
};

struct MeshGL {
    GLuint vao = 0, vbo = 0;
    GLsizei count = 0;
    void upload(const std::vector<Vertex>& verts) {
        if (!vao) glGenVertexArrays(1, &vao);
        if (!vbo) glGenBuffers(1, &vbo);
        count = static_cast<GLsizei>(verts.size());
        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, verts.size() * sizeof(Vertex), verts.data(), GL_STATIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)0);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)(3 * sizeof(float)));
        glEnableVertexAttribArray(2);
        glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)(6 * sizeof(float)));
        glBindVertexArray(0);
    }
    void draw() const {
        if (count <= 0) return;
        glBindVertexArray(vao);
        glDrawArrays(GL_TRIANGLES, 0, count);
    }
    void destroy() {
        if (vbo) { glDeleteBuffers(1, &vbo); vbo = 0; }
        if (vao) { glDeleteVertexArrays(1, &vao); vao = 0; }
        count = 0;
    }
};

static void pushTri(std::vector<Vertex>& out, const Vec3& a, const Vec3& b, const Vec3& c, const Color& col) {
    Vec3 n = Vec3::cross(b - a, c - a).norm();
    out.push_back({a.x, a.y, a.z, n.x, n.y, n.z, col.r, col.g, col.b});
    out.push_back({b.x, b.y, b.z, n.x, n.y, n.z, col.r, col.g, col.b});
    out.push_back({c.x, c.y, c.z, n.x, n.y, n.z, col.r, col.g, col.b});
}
static void pushQuad(std::vector<Vertex>& out, const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d, const Color& col) {
    pushTri(out, a, b, c, col);
    pushTri(out, a, c, d, col);
}
static void pushBox(std::vector<Vertex>& out, const Vec3& center, const Vec3& size, float yaw, const Color& col) {
    float hx = size.x * 0.5f, hy = size.y * 0.5f, hz = size.z * 0.5f;
    float cy = std::cos(yaw), sy = std::sin(yaw);
    auto tr = [&](float lx, float ly, float lz) -> Vec3 {
        return {center.x + lx * cy + lz * sy, center.y + ly, center.z - lx * sy + lz * cy};
    };
    Vec3 p0 = tr(-hx,-hy,-hz), p1 = tr( hx,-hy,-hz), p2 = tr( hx, hy,-hz), p3 = tr(-hx, hy,-hz);
    Vec3 p4 = tr(-hx,-hy, hz), p5 = tr( hx,-hy, hz), p6 = tr( hx, hy, hz), p7 = tr(-hx, hy, hz);
    pushQuad(out, p4, p5, p6, p7, col); // +Z
    pushQuad(out, p1, p0, p3, p2, col); // -Z
    pushQuad(out, p5, p1, p2, p6, col); // +X
    pushQuad(out, p0, p4, p7, p3, col); // -X
    pushQuad(out, p7, p6, p2, p3, col); // +Y
    pushQuad(out, p0, p1, p5, p4, col); // -Y
}
static void pushCylinder(std::vector<Vertex>& out, const Vec3& base, float rBot, float rTop, float h, int segs, const Color& col) {
    for (int i = 0; i < segs; ++i) {
        float a0 = i * TAU / segs, a1 = (i + 1) * TAU / segs;
        Vec3 b0{base.x + std::cos(a0)*rBot, base.y, base.z + std::sin(a0)*rBot};
        Vec3 b1{base.x + std::cos(a1)*rBot, base.y, base.z + std::sin(a1)*rBot};
        Vec3 t0{base.x + std::cos(a0)*rTop, base.y + h, base.z + std::sin(a0)*rTop};
        Vec3 t1{base.x + std::cos(a1)*rTop, base.y + h, base.z + std::sin(a1)*rTop};
        pushQuad(out, b0, b1, t1, t0, col);
        pushTri(out, {base.x, base.y + h, base.z}, t0, t1, col);
    }
}

// ==================== Shaders ====================
static const char* SKY_VS = R"(#version 300 es
layout(location=0) in vec3 aPos;
uniform mat4 uVP;
out vec3 vDir;
void main() {
    vDir = aPos;
    vec4 p = uVP * vec4(aPos, 1.0);
    gl_Position = p.xyww;
})";

static const char* SKY_FS = R"(#version 300 es
precision mediump float;
in vec3 vDir;
uniform vec3 uSunDir;
out vec4 fragColor;
float h(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
float n(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);
 return mix(mix(h(i),h(i+vec2(1,0)),f.x),mix(h(i+vec2(0,1)),h(i+vec2(1,1)),f.x),f.y);}
void main() {
    vec3 v = normalize(vDir);
    float y = v.y;
    vec3 hz = vec3(0.95, 0.68, 0.47);
    vec3 c = mix(hz, vec3(0.16, 0.38, 0.78), pow(clamp(y, 0.0, 1.0), 0.45));
    if (y < 0.0) c = mix(hz, vec3(0.38, 0.23, 0.14), clamp(-y * 5.0, 0.0, 1.0));
    vec2 p = v.xz / (max(y, 0.0) + 0.12) * 1.6;
    float cl = n(p) * 0.55 + n(p * 2.1) * 0.30 + n(p * 4.3) * 0.15;
    c = mix(c, vec3(1.0, 0.90, 0.80), smoothstep(0.55, 0.80, cl) * smoothstep(0.0, 0.15, y));
    float s = max(dot(v, uSunDir), 0.0);
    c += vec3(1.0, 0.65, 0.35) * pow(s, 12.0) * 0.42;
    c += vec3(1.8, 1.5, 1.1) * smoothstep(0.9985, 0.9996, s);
    fragColor = vec4(c, 1.0);
})";

static const char* WORLD_VS = R"(#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNorm;
layout(location=2) in vec3 aCol;
uniform mat4 uModel;
uniform mat4 uVP;
out vec3 vWorld;
out vec3 vNorm;
out vec3 vCol;
void main() {
    vec4 wp = uModel * vec4(aPos, 1.0);
    vWorld = wp.xyz;
    vNorm = mat3(uModel) * aNorm;
    vCol = aCol;
    gl_Position = uVP * wp;
})";

static const char* WORLD_FS = R"(#version 300 es
precision mediump float;
in vec3 vWorld;
in vec3 vNorm;
in vec3 vCol;
uniform vec3 uSunDir;
uniform vec3 uCamPos;
uniform vec3 uFogCol;
uniform float uFogNear;
uniform float uFogFar;
uniform float uGloss;
out vec4 fragColor;
void main() {
    vec3 N = normalize(vNorm);
    vec3 V = normalize(uCamPos - vWorld);
    float ndl = max(dot(N, uSunDir), 0.0);
    float hemi = N.y * 0.5 + 0.5;
    vec3 ambient = mix(vec3(0.45, 0.30, 0.20), vec3(0.60, 0.68, 0.80), hemi) * 0.62;
    vec3 lit = vCol * (ambient + vec3(1.05, 0.90, 0.72) * ndl * 0.95);
    if (uGloss > 0.01) {
        vec3 H = normalize(uSunDir + V);
        float spec = pow(max(dot(N, H), 0.0), 48.0) * 0.85 * uGloss;
        float fres = pow(1.0 - max(dot(N, V), 0.0), 3.0) * 0.45 * uGloss;
        vec3 skyRef = mix(vec3(0.95, 0.68, 0.47), vec3(0.32, 0.56, 0.92), clamp(reflect(-V, N).y * 0.8 + 0.2, 0.0, 1.0));
        lit = mix(lit, skyRef, fres) + vec3(1.0, 0.95, 0.85) * spec;
    }
    float dist = length(uCamPos - vWorld);
    float fog = clamp((dist - uFogNear) / (uFogFar - uFogNear), 0.0, 1.0);
    fragColor = vec4(mix(lit, uFogCol, fog), 1.0);
})";

static const char* HUD_VS = R"(#version 300 es
layout(location=0) in vec2 aPos;
layout(location=1) in vec4 aCol;
uniform vec2 uRes;
out vec4 vCol;
void main() {
    vec2 ndc = (aPos / uRes) * 2.0 - 1.0;
    gl_Position = vec4(ndc.x, -ndc.y, 0.0, 1.0);
    vCol = aCol;
})";

static const char* HUD_FS = R"(#version 300 es
precision mediump float;
in vec4 vCol;
out vec4 fragColor;
void main() { fragColor = vCol; })";

static GLuint compileShader(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[512];
        glGetShaderInfoLog(s, sizeof(log), nullptr, log);
        LOGE("Shader compile error: %s", log);
    }
    return s;
}
static GLuint linkProgram(const char* vs, const char* fs) {
    GLuint p = glCreateProgram();
    GLuint v = compileShader(GL_VERTEX_SHADER, vs);
    GLuint f = compileShader(GL_FRAGMENT_SHADER, fs);
    glAttachShader(p, v);
    glAttachShader(p, f);
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[512];
        glGetProgramInfoLog(p, sizeof(log), nullptr, log);
        LOGE("Program link error: %s", log);
    }
    glDeleteShader(v);
    glDeleteShader(f);
    return p;
}

// ==================== Car Presets ====================
struct CarSpec {
    uint32_t color;
    float L, H, hood, deck, cb, ce, rf, rr;
    bool wing;
    bool hasStripe;
    uint32_t stripe;
};
static const CarSpec CAR_SPECS[8] = {
    {0xffb800, 4.50f, 1.18f, 0.75f, 0.90f, 1.00f, -1.40f,  0.05f, -0.45f, false, false, 0},
    {0xd0120c, 4.55f, 1.20f, 0.80f, 0.92f, 0.90f, -1.35f,  0.00f, -0.55f, true,  true,  0x111111},
    {0xe8eaee, 4.55f, 1.30f, 0.84f, 0.92f, 0.80f, -1.70f,  0.05f, -0.60f, true,  true,  0x111111},
    {0x1238c8, 4.70f, 1.37f, 0.93f, 1.02f, 0.80f, -1.60f,  0.00f, -0.80f, true,  false, 0},
    {0x57129a, 5.00f, 1.45f, 0.98f, 1.04f, 0.55f, -1.60f, -0.10f, -1.00f, false, true,  0x111111},
    {0x108a2c, 4.80f, 1.40f, 0.93f, 1.02f, 0.70f, -1.55f, -0.05f, -0.85f, false, false, 0},
    {0x141418, 4.55f, 1.20f, 0.74f, 0.90f, 1.15f, -1.35f,  0.20f, -0.35f, false, false, 0},
    {0xf4f4f4, 4.65f, 1.08f, 0.70f, 0.72f, 1.00f, -0.85f,  0.30f, -0.20f, true,  true,  0xd0120c},
};

static void buildCarMesh(MeshGL& mesh, const CarSpec& sp, const Color& bodyCol, int segs) {
    std::vector<Vertex> v;
    float L = sp.L, H = sp.H, h = L * 0.5f, ax = L * 0.31f;
    Color dk = Color::hex(0x141418);
    Color glass = Color::hex(0x223344);
    Color chrome = Color::hex(0x9a9da3);
    Color headL = Color::hex(0xffe099);
    Color tailL = Color::hex(0xff2010);

    float Kz[6] = {-h, -h + 0.35f, sp.ce, sp.cb, h - 0.7f, h};
    float Ky[6] = {sp.deck * 0.92f, sp.deck, sp.deck + 0.03f, sp.hood, sp.hood * 0.86f, sp.hood * 0.74f};
    auto topY = [&](float z) {
        int i = 0;
        while (i < 4 && z > Kz[i + 1]) i++;
        float t = std::clamp((z - Kz[i]) / (Kz[i + 1] - Kz[i]), 0.0f, 1.0f);
        return Ky[i] + (Ky[i + 1] - Ky[i]) * t;
    };

    // Sculpted body via cross-section loft
    struct Ring { Vec3 p[8]; };
    std::vector<Ring> rings(segs + 1);
    for (int i = 0; i <= segs; ++i) {
        float z = -h + L * (float(i) / segs);
        float t = topY(z);
        float low = 0.22f, fl = 0.0f;
        for (float zw : {-ax, ax}) {
            float d = std::fabs(z - zw);
            if (d < 0.42f) low = 0.36f + std::sqrt(std::max(0.0f, 0.1764f - d*d));
            fl = std::max(fl, 1.0f - d / 0.65f);
        }
        float w = 0.97f * (1.0f - 0.2f * std::pow(std::fabs(z) / h, 5.0f)) + 0.05f * fl;
        float sh = std::max(t - 0.06f, low + 0.07f);
        rings[i].p[0] = {-w * 0.82f, 0.20f, z};
        rings[i].p[1] = {-w, low, z};
        rings[i].p[2] = {-w * 0.95f, sh, z};
        rings[i].p[3] = {-w * 0.58f, t, z};
        rings[i].p[4] = { w * 0.58f, t, z};
        rings[i].p[5] = { w * 0.95f, sh, z};
        rings[i].p[6] = { w, low, z};
        rings[i].p[7] = { w * 0.82f, 0.20f, z};
    }
    for (int i = 0; i < segs; ++i) {
        for (int k = 1; k < 6; ++k) {
            pushQuad(v, rings[i].p[k], rings[i].p[k+1], rings[i+1].p[k+1], rings[i+1].p[k], bodyCol);
        }
        pushQuad(v, rings[i].p[6], rings[i].p[7], rings[i+1].p[7], rings[i+1].p[6], dk);
        pushQuad(v, rings[i].p[0], rings[i].p[1], rings[i+1].p[1], rings[i+1].p[0], dk);
        pushQuad(v, rings[i].p[7], rings[i].p[0], rings[i+1].p[0], rings[i+1].p[7], dk);
    }
    // Front & rear caps
    for (int end : {0, segs}) {
        const auto& r = rings[end];
        Vec3 c{0, (0.20f + r.p[3].y) * 0.5f, r.p[0].z};
        for (int k = 0; k < 8; ++k) {
            Vec3 a = r.p[k], b = r.p[(k+1)%8];
            if (end == 0) pushTri(v, c, a, b, bodyCol);
            else          pushTri(v, c, b, a, bodyCol);
        }
    }
    // Cabin & roof
    float cLen = std::max(0.6f, sp.cb - sp.ce);
    float cMid = (sp.cb + sp.ce) * 0.5f;
    float roofY = std::max(H, std::max(sp.hood, sp.deck) + 0.35f);
    pushBox(v, {0, (roofY + std::min(sp.hood, sp.deck)) * 0.5f, cMid}, {1.52f, roofY - std::min(sp.hood, sp.deck), cLen * 0.85f}, 0, glass);
    pushBox(v, {0, roofY, (sp.rf + sp.rr) * 0.5f}, {1.26f, 0.08f, std::max(0.5f, sp.rf - sp.rr + 0.35f)}, 0, bodyCol);

    // Stripe
    if (sp.hasStripe) {
        Color st = Color::hex(sp.stripe);
        pushBox(v, {0, sp.hood * 0.92f + 0.04f, (h + sp.cb) * 0.5f}, {0.34f, 0.03f, h - sp.cb - 0.1f}, 0, st);
        pushBox(v, {0, sp.deck + 0.04f, (-h + sp.ce) * 0.5f}, {0.34f, 0.03f, sp.ce - (-h) - 0.1f}, 0, st);
        pushBox(v, {0, roofY + 0.045f, (sp.rf + sp.rr) * 0.5f}, {0.34f, 0.02f, std::max(0.4f, sp.rf - sp.rr + 0.3f)}, 0, st);
    }
    // Headlights & taillights & rear wing
    for (float s : {-1.0f, 1.0f}) {
        pushBox(v, {s * 0.58f, sp.hood * 0.72f - 0.04f, h + 0.02f}, {0.34f, 0.09f, 0.06f}, 0, headL);
        pushBox(v, {s * 0.58f, sp.deck - 0.14f, -h - 0.02f}, {0.36f, 0.09f, 0.06f}, 0, tailL);
        pushBox(v, {s * 0.45f, 0.30f, -h - 0.03f}, {0.14f, 0.10f, 0.14f}, 0, chrome);
    }
    if (sp.wing) {
        pushBox(v, {0, sp.deck + 0.30f, -h + 0.24f}, {1.78f, 0.07f, 0.36f}, 0, dk);
        pushBox(v, {-0.55f, sp.deck + 0.15f, -h + 0.24f}, {0.07f, 0.30f, 0.14f}, 0, dk);
        pushBox(v, { 0.55f, sp.deck + 0.15f, -h + 0.24f}, {0.07f, 0.30f, 0.14f}, 0, dk);
    }
    // 4 wheels
    for (float sx : {-0.94f, 0.94f}) {
        for (float sz : {-ax, ax}) {
            pushBox(v, {sx, 0.36f, sz}, {0.30f, 0.68f, 0.68f}, 0, dk);
            pushBox(v, {sx + (sx > 0 ? 0.02f : -0.02f), 0.36f, sz}, {0.30f, 0.40f, 0.40f}, 0, chrome);
        }
    }
    // Soft dark contact shadow plate underneath car
    pushBox(v, {0, 0.03f, 0}, {2.4f, 0.02f, L + 0.3f}, 0, {0.05f, 0.04f, 0.03f});
    mesh.upload(v);
}

// ==================== Tiny Bitmap Font (3x5) ====================
struct Glyph { char ch; uint8_t row[5]; };
static const Glyph FONT[] = {
    {'0',{7,5,5,5,7}}, {'1',{2,6,2,2,7}}, {'2',{7,1,7,4,7}}, {'3',{7,1,7,1,7}}, {'4',{5,5,7,1,1}},
    {'5',{7,4,7,1,7}}, {'6',{7,4,7,5,7}}, {'7',{7,1,2,2,2}}, {'8',{7,5,7,5,7}}, {'9',{7,5,7,1,7}},
    {'A',{2,5,7,5,5}}, {'B',{6,5,6,5,6}}, {'C',{7,4,4,4,7}}, {'D',{6,5,5,5,6}}, {'E',{7,4,7,4,7}},
    {'F',{7,4,7,4,4}}, {'G',{7,4,5,5,7}}, {'H',{5,5,7,5,5}}, {'I',{7,2,2,2,7}}, {'K',{5,6,4,6,5}},
    {'L',{4,4,4,4,7}}, {'M',{5,7,7,5,5}}, {'N',{5,7,7,7,5}}, {'O',{7,5,5,5,7}}, {'P',{7,5,7,4,4}},
    {'R',{6,5,6,5,5}}, {'S',{7,4,7,1,7}}, {'T',{7,2,2,2,2}}, {'U',{5,5,5,5,7}}, {'V',{5,5,5,5,2}},
    {'W',{5,5,7,7,5}}, {'Y',{5,5,2,2,2}}, {'/',{1,1,2,4,4}}, {':',{0,2,0,2,0}}, {'.',{0,0,0,0,2}},
    {'-',{0,0,7,0,0}}, {'+',{0,2,7,2,0}}, {' ',{0,0,0,0,0}},
};
static const uint8_t* getGlyph(char c) {
    if (c >= 'a' && c <= 'z') c = char(c - 32);
    for (const auto& g : FONT) if (g.ch == c) return g.row;
    return FONT[sizeof(FONT)/sizeof(FONT[0]) - 1].row;
}

struct HudVert { float x, y, r, g, b, a; };

struct HudBatch {
    std::vector<HudVert> v;
    GLuint vao = 0, vbo = 0;
    void clear() { v.clear(); }
    void rect(float x, float y, float w, float h, float r, float g, float b, float a) {
        HudVert p0{x,y,r,g,b,a}, p1{x+w,y,r,g,b,a}, p2{x+w,y+h,r,g,b,a}, p3{x,y+h,r,g,b,a};
        v.push_back(p0); v.push_back(p1); v.push_back(p2);
        v.push_back(p0); v.push_back(p2); v.push_back(p3);
    }
    void line(float x0, float y0, float x1, float y1, float thick, float r, float g, float b, float a) {
        float dx = x1 - x0, dy = y1 - y0;
        float l = std::hypot(dx, dy);
        if (l < 0.5f) return;
        float nx = -dy / l * (thick * 0.5f), ny = dx / l * (thick * 0.5f);
        HudVert p0{x0+nx,y0+ny,r,g,b,a}, p1{x1+nx,y1+ny,r,g,b,a}, p2{x1-nx,y1-ny,r,g,b,a}, p3{x0-nx,y0-ny,r,g,b,a};
        v.push_back(p0); v.push_back(p1); v.push_back(p2);
        v.push_back(p0); v.push_back(p2); v.push_back(p3);
    }
    void circle(float cx, float cy, float rad, int segs, float r, float g, float b, float a) {
        for (int i = 0; i < segs; ++i) {
            float a0 = i * TAU / segs, a1 = (i + 1) * TAU / segs;
            v.push_back({cx, cy, r, g, b, a});
            v.push_back({cx + std::cos(a0)*rad, cy + std::sin(a0)*rad, r, g, b, a});
            v.push_back({cx + std::cos(a1)*rad, cy + std::sin(a1)*rad, r, g, b, a});
        }
    }
    void tri(float x0, float y0, float x1, float y1, float x2, float y2, float r, float g, float b, float a) {
        v.push_back({x0,y0,r,g,b,a}); v.push_back({x1,y1,r,g,b,a}); v.push_back({x2,y2,r,g,b,a});
    }
    void text(float x, float y, float scale, const char* s, float r, float g, float b, float a) {
        float cx = x;
        for (; *s; ++s) {
            const uint8_t* rows = getGlyph(*s);
            for (int ry = 0; ry < 5; ++ry)
                for (int rx = 0; rx < 3; ++rx)
                    if (rows[ry] & (1 << (2 - rx)))
                        rect(cx + rx * scale, y + ry * scale, scale * 0.92f, scale * 0.92f, r, g, b, a);
            cx += 4.0f * scale;
        }
    }
    void flush(GLuint prog, GLint uRes, float w, float h) {
        if (v.empty()) return;
        if (!vao) glGenVertexArrays(1, &vao);
        if (!vbo) glGenBuffers(1, &vbo);
        glUseProgram(prog);
        glUniform2f(uRes, w, h);
        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, v.size() * sizeof(HudVert), v.data(), GL_STREAM_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(HudVert), (void*)0);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, sizeof(HudVert), (void*)(2 * sizeof(float)));
        glDrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(v.size()));
    }
    void destroy() {
        if (vbo) { glDeleteBuffers(1, &vbo); vbo = 0; }
        if (vao) { glDeleteVertexArrays(1, &vao); vao = 0; }
    }
};

// ==================== Touch Button ====================
struct Btn { float cx, cy, rad, w, h; bool round; };

// ==================== Game State ====================
struct AICar {
    int num = 11;
    float skill = 0.9f;
    float s = 0, lat = 0, lane = 0, v = 0, fin = 0;
    Vec3 pos;
    float yaw = 0;
    bool visible = true;
};

struct AppState {
    android_app* app = nullptr;
    EGLDisplay display = EGL_NO_DISPLAY;
    EGLSurface surface = EGL_NO_SURFACE;
    EGLContext context = EGL_NO_CONTEXT;
    int width = 1280, height = 720;
    bool ready = false;
    bool animating = false;

    // Shaders
    GLuint skyProg = 0, worldProg = 0, hudProg = 0;
    GLint skyVP = -1, skySun = -1;
    GLint wModel = -1, wVP = -1, wSun = -1, wCam = -1, wFogCol = -1, wFogNear = -1, wFogFar = -1, wGloss = -1;
    GLint hRes = -1;

    // Meshes
    MeshGL skyMesh, worldMatteMesh, worldPropsMesh;
    MeshGL playerCars[8], aiCars[AI_COUNT];
    HudBatch hud;

    // Track
    Vec3 P[TRACK_N], F[TRACK_N], R[TRACK_N];
    float W[TRACK_N];
    float vl[TRACK_N];
    Vec3 minB, maxB, mid, pitC;
    Vec3 sizeB;
    Vec3 sunDir = Vec3(-1.0f, 0.48f, 0.6f).norm();

    // Gameplay
    int curCar = 0, idx = 0, mode = 0;
    float heading = 0, vel = 0, steerOut = 0;
    Vec3 carPos, camPos, camLook;
    float camFov = 62.0f;
    bool snapCam = true;
    int raceState = 0; // 0=count, 1=race, 2=done
    float countdown = 3.6f, raceTime = 0, prog = 0, lastIdx = 0, lapStart = 0, bestLap = 0, pen = 0, cut = 0;
    int lapsDone = 0, gear = 1;
    float rpm = 0;
    AICar ai[AI_COUNT];

    // Touch controls
    bool keyL = false, keyR = false, keyU = false, keyD = false;
    Btn btnL, btnR, btnU, btnD, btnCar, btnCam, btnRst, btnRestart;

    double lastTime = 0;
    int finishRank = 1;
    float finishTotal = 0;
};

static double nowSec() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static bool isPit(int i) { return i < 45 || i > TRACK_N - 45; }
static Vec3 trackAt(const AppState& st, int i, float off, float h = 0.0f) {
    return {st.P[i].x + st.R[i].x * off, st.P[i].y + h, st.P[i].z + st.R[i].z * off};
}
static std::pair<int, float> nearestTrack(const AppState& st, const Vec3& v) {
    int best = 0; float bd = 1e18f;
    for (int i = 0; i < TRACK_N; i += 2) {
        float dx = v.x - st.P[i].x, dz = v.z - st.P[i].z;
        float q = dx*dx + dz*dz;
        if (q < bd) { bd = q; best = i; }
    }
    return {best, std::sqrt(bd)};
}

static Vec3 catmullRom(const Vec3& p0, const Vec3& p1, const Vec3& p2, const Vec3& p3, float t) {
    float t2 = t * t, t3 = t2 * t;
    return {
        0.5f * ((2*p1.x) + (-p0.x+p2.x)*t + (2*p0.x-5*p1.x+4*p2.x-p3.x)*t2 + (-p0.x+3*p1.x-3*p2.x+p3.x)*t3),
        0,
        0.5f * ((2*p1.z) + (-p0.z+p2.z)*t + (2*p0.z-5*p1.z+4*p2.z-p3.z)*t2 + (-p0.z+3*p1.z-3*p2.z+p3.z)*t3)
    };
}

static void buildTrack(AppState& st) {
    static const int M[] = {
        750,548,900,595,1040,645,1125,680,1100,710,975,712,700,615,450,535,220,455,160,415,
        180,380,250,362,380,352,520,335,600,305,585,272,510,240,495,200,540,166,660,155,
        800,178,900,148,1040,108,1200,115,1350,145,1460,188,1465,222,1420,255,1330,268,1240,250,
        1120,215,960,203,862,212,855,240,960,244,1030,265,978,296,1000,325,1080,320,1200,295,
        1340,298,1430,325,1400,366,1300,374,1150,346,1060,366,960,420,870,440,760,420,620,385,
        480,385,392,408,430,434,550,478
    };
    const int nCtrl = sizeof(M) / (2 * sizeof(int));
    std::vector<Vec3> ctrl(nCtrl);
    for (int i = 0; i < nCtrl; ++i)
        ctrl[i] = {float(M[i*2] - 768), 0.0f, float(M[i*2+1] - 430) * 1.6f};

    // High-res sample for arc-length parameterization
    const int S = nCtrl * 60;
    std::vector<Vec3> smp(S);
    std::vector<float> arc(S + 1, 0.0f);
    for (int i = 0; i < S; ++i) {
        float u = float(i) / S * nCtrl;
        int idx0 = int(u) % nCtrl;
        float lt = u - std::floor(u);
        smp[i] = catmullRom(ctrl[(idx0 + nCtrl - 1) % nCtrl], ctrl[idx0], ctrl[(idx0 + 1) % nCtrl], ctrl[(idx0 + 2) % nCtrl], lt);
        if (i > 0) arc[i] = arc[i - 1] + (smp[i] - smp[i - 1]).len();
    }
    arc[S] = arc[S - 1] + (smp[0] - smp[S - 1]).len();
    float totalLen = arc[S];
    float scale = 4800.0f / totalLen;

    int curS = 0;
    for (int i = 0; i < TRACK_N; ++i) {
        float target = float(i) / TRACK_N * totalLen;
        while (curS < S - 1 && arc[curS + 1] < target) curS++;
        float seg = std::max(1e-5f, arc[curS + 1] - arc[curS]);
        float t = (target - arc[curS]) / seg;
        Vec3 p = Vec3::lerp(smp[curS], smp[(curS + 1) % S], t) * scale;
        float a = float(i) / TRACK_N * TAU;
        p.y = 22.5f * (1.0f - std::cos(a));
        st.P[i] = p;
        st.W[i] = 14.0f + 2.0f * std::cos(a * 3.0f);
    }
    st.minB = {1e9f, 0, 1e9f}; st.maxB = {-1e9f, 0, -1e9f};
    for (int i = 0; i < TRACK_N; ++i) {
        Vec3 f = st.P[wrapIdx(i + 1)] - st.P[wrapIdx(i - 1)];
        f.y = 0; f = f.norm();
        st.F[i] = f;
        st.R[i] = {-f.z, 0.0f, f.x};
        st.minB.x = std::min(st.minB.x, st.P[i].x);
        st.minB.z = std::min(st.minB.z, st.P[i].z);
        st.maxB.x = std::max(st.maxB.x, st.P[i].x);
        st.maxB.z = std::max(st.maxB.z, st.P[i].z);
    }
    st.minB.x -= 300; st.minB.z -= 300;
    st.maxB.x += 300; st.maxB.z += 300;
    st.sizeB = st.maxB - st.minB;
    st.mid = (st.minB + st.maxB) * 0.5f;
    st.pitC = trackAt(st, 0, -45.0f);

    // Precompute AI corner speed limit
    for (int i = 0; i < TRACK_N; ++i) {
        float d = Vec3::dot(st.F[i], st.F[wrapIdx(i + 8)]);
        float ang = std::acos(std::clamp(d, -1.0f, 1.0f));
        st.vl[i] = std::min(78.0f, std::sqrt(700.0f / std::max(ang, 0.005f)));
    }
    for (int k = 2 * TRACK_N; k >= 0; --k) {
        int i = k % TRACK_N;
        st.vl[i] = std::min(st.vl[i], std::sqrt(st.vl[wrapIdx(i + 1)] * st.vl[wrapIdx(i + 1)] + 180.0f));
    }
}

static float groundHeight(const AppState& st, float x, float z) {
    float best = 1e12f, by = 0, s = 0, w = 0, low = 1e9f;
    for (int i = 0; i < TRACK_N; i += 4) {
        float dx = x - st.P[i].x, dz = z - st.P[i].z;
        float d = dx*dx + dz*dz + 1.0f;
        if (d < best) { best = d; by = st.P[i].y; }
        if (d < 900.0f) low = std::min(low, st.P[i].y);
        float k = 1.0f / (d * d);
        s += st.P[i].y * k; w += k;
    }
    if (low < 1e9f) return low - 1.2f;
    float far = std::clamp((std::sqrt(best) - 30.0f) / 60.0f, 0.0f, 1.0f);
    float y = by + (s / w - by) * far - 1.2f + far * fbm(x * 0.008f, z * 0.008f, 4) * 28.0f;
    if (std::hypot(x - st.pitC.x, z - st.pitC.z) < 120.0f) y = st.P[0].y - 1.0f;
    return y;
}

static void buildWorld(AppState& st) {
    std::vector<Vertex> mv, pv;
    gSeed = 7;

    auto rib = [&](float af, float ao, float ah, float bf, float bo, float bh,
                   int from, int count, auto colorFn, std::vector<Vertex>& out) {
        for (int s = 0; s < count; ++s) {
            int i = wrapIdx(from + s), j = wrapIdx(i + 1);
            int32_t hex = colorFn(i);
            if (hex < 0) continue;
            Color col = Color::hex(uint32_t(hex));
            Vec3 A = trackAt(st, i, af * st.W[i] * 0.5f + ao, ah);
            Vec3 B = trackAt(st, i, bf * st.W[i] * 0.5f + bo, bh);
            Vec3 C = trackAt(st, j, af * st.W[j] * 0.5f + ao, ah);
            Vec3 D = trackAt(st, j, bf * st.W[j] * 0.5f + bo, bh);
            pushQuad(out, A, B, D, C, col);
        }
    };

    auto bend = [&](int i) {
        float d = Vec3::dot(st.F[i], st.F[wrapIdx(i + 6)]);
        return std::acos(std::clamp(d, -1.0f, 1.0f)) > 0.12f;
    };

    // Road & shoulders & curbs & barriers
    rib(-1, 0, 0,  1, 0, 0,  0, TRACK_N, [](int){ return 0x35353a; }, mv);
    for (float s : {-1.0f, 1.0f}) {
        rib(s, 0, -0.05f, s, s*5, -0.1f, 0, TRACK_N, [](int){ return 0xb98a5c; }, mv);
        rib(s, s*5, -0.1f, s, s*11, -3.0f, 0, TRACK_N, [](int){ return 0xa87a50; }, mv);
        rib(s*0.93f, 0, 0.04f, s*0.97f, 0, 0.04f, 0, TRACK_N, [](int){ return 0xeeeeea; }, mv);
        rib(s, 0, 0.06f, s, s*1.6f, 0.06f, 0, TRACK_N, [&](int i){ return bend(i) ? (i % 2 ? 0xc9201b : 0xf2f2ee) : -1; }, mv);
        rib(s, s*4, 0, s, s*4, 1.1f, 0, TRACK_N, [&](int i){ return (s < 0 && isPit(i)) ? -1 : ((i/3)%2 ? 0xc9201b : 0xe8e6e0); }, mv);
    }
    rib(-1, -13, 0.03f, -1, -4.5f, 0.03f, TRACK_N - 45, 90, [](int){ return 0x5a5856; }, mv);
    rib(-1, -2.5f, 0, -1, -2.5f, 1.0f, TRACK_N - 28, 56, [](int){ return 0xdddddd; }, mv);

    // Desert terrain heightfield (80x80 for blazing fast load & FPS)
    const int G = 80;
    std::vector<Vec3> gp((G + 1) * (G + 1));
    std::vector<Color> gc((G + 1) * (G + 1));
    for (int gz = 0; gz <= G; ++gz) {
        for (int gx = 0; gx <= G; ++gx) {
            float x = st.minB.x + (float(gx) / G) * st.sizeB.x;
            float z = st.minB.z + (float(gz) / G) * st.sizeB.z;
            float y = groundHeight(st, x, z);
            gp[gz*(G+1)+gx] = {x, y, z};
            float shade = 0.7f + fbm(x * 0.018f, z * 0.018f, 3) * 0.6f;
            gc[gz*(G+1)+gx] = Color::hex(0xd6a06a, shade);
        }
    }
    for (int gz = 0; gz < G; ++gz) {
        for (int gx = 0; gx < G; ++gx) {
            int i0 = gz*(G+1)+gx, i1 = i0+1, i2 = i0+(G+1), i3 = i2+1;
            Color c = gc[i0];
            pushQuad(mv, gp[i0], gp[i2], gp[i3], gp[i1], c);
        }
    }

    // Tunnel
    Vec3 tnPos = {(1240 - 768) * (4800.0f / 4800.0f) * 0.0f, 0, 0}; (void)tnPos;
    // Approximate tunnel position in scaled world space using track fraction
    int tn = wrapIdx(int(TRACK_N * 0.56f));
    for (int k = 0; k < 10; ++k) {
        float a0 = PI * (1.0f - float(k) / 10.0f);
        float a1 = PI * (1.0f - float(k + 1) / 10.0f);
        float c0 = std::cos(a0), s0 = std::sin(a0), c1 = std::cos(a1), s1 = std::sin(a1);
        rib(c0, 5*c0, 9*s0, c1, 5*c1, 9*s1, tn - 18, 36, [](int){ return 0x4a3326; }, pv);
        rib(c0, 17*c0, 19*s0, c1, 17*c1, 19*s1, tn - 18, 36, [&](int){ return k%2 ? 0x9d5a36 : 0xaf6a40; }, pv);
    }
    for (int s = -15; s <= 15; s += 3) {
        pushBox(pv, trackAt(st, wrapIdx(tn + s), 0, 8.6f), {1.6f, 0.35f, 0.7f}, 0, Color::hex(0xffd58a));
    }

    // Stone arch over track
    {
        int ai = wrapIdx(int(TRACK_N * 0.28f));
        float yaw = std::atan2(st.F[ai].x, st.F[ai].z);
        for (int k = 0; k < 10; ++k) {
            float a = PI * (float(k) + 0.5f) / 10.0f;
            float r = st.W[ai] * 0.5f + 8.0f;
            Vec3 p = trackAt(st, ai, std::cos(a) * r, std::sin(a) * r * 0.85f);
            pushBox(pv, p, {4.5f, 5.0f, 4.5f}, yaw, Color::hex(0xa9633b));
        }
    }

    // Start/finish buildings, tower, grandstand, checkered line, gantry
    float h0 = std::atan2(st.F[0].x, st.F[0].z);
    auto bPos = [&](float lx, float ly, float lz) -> Vec3 {
        float cy = std::cos(h0), sy = std::sin(h0);
        return {st.P[0].x + lx * cy + lz * sy, st.P[0].y + ly, st.P[0].z - lx * sy + lz * cy};
    };
    for (int k = -3; k <= 3; ++k) {
        pushBox(pv, bPos(34, 4, k * 22.0f), {14, 8, 21}, h0, Color::hex(0xd9d6cf));
        pushBox(pv, bPos(26.9f, 5.6f, k * 22.0f), {0.4f, 2, 19}, h0, Color::hex(0x2d4a63));
        pushBox(pv, bPos(26.9f, 1.8f, k * 22.0f), {0.4f, 3.6f, 9}, h0, Color::hex(0x222222));
        pushBox(pv, bPos(33, 8.3f, k * 22.0f), {18, 0.5f, 22}, h0, Color::hex(0x8d9096));
    }
    for (int r = 0; r < 6; ++r)
        for (int k = -2; k <= 2; ++k)
            pushBox(pv, bPos(-17 - r * 1.6f, (r + 1) * 0.5f, k * 22.0f), {1.6f, float(r + 1), 20}, h0, Color::hex(r%2 ? 0x8c8984 : 0x3b6088));
    pushBox(pv, bPos(44, 15, 100), {7, 30, 7}, h0, Color::hex(0x9a9690));
    pushBox(pv, bPos(44, 32, 100), {11, 4, 11}, h0, Color::hex(0x2d4a63));
    pushBox(pv, bPos(44, 34.5f, 100), {13, 1, 13}, h0, Color::hex(0x222222));
    pushBox(pv, bPos(-11.5f, 5, 25), {1, 10, 1}, h0, Color::hex(0x777a80));
    pushBox(pv, bPos( 11.5f, 5, 25), {1, 10, 1}, h0, Color::hex(0x777a80));
    pushBox(pv, bPos(0, 11, 25), {24, 3, 0.8f}, h0, Color::hex(0x18181b));
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 2; ++j)
            if ((i + j) % 2 == 0)
                pushBox(pv, bPos(i - 7.5f, 0.08f, j + 4.0f), {1, 0.04f, 1}, h0, Color::hex(0xffffff));

    // Desert rocks (low-poly mesa boulders)
    static const uint32_t rCols[3] = {0xa55f38, 0xb56d40, 0x955334};
    auto addRock = [&](float x, float z, float r, float h, int k) {
        if (nearestTrack(st, {x, 0, z}).second < r * 1.4f + 18.0f) return;
        if (std::hypot(x - st.pitC.x, z - st.pitC.z) < 115.0f + r) return;
        float y = groundHeight(st, x, z);
        pushCylinder(pv, {x, y - 2.0f, z}, r, r * 0.65f, h + 2.0f, 6, Color::hex(rCols[k % 3], rnd(0.85f, 1.15f)));
    };
    for (int i = 0; i < 180; ++i) {
        float x = st.minB.x + rnd() * st.sizeB.x;
        float z = st.minB.z + rnd() * st.sizeB.z;
        float rad = (i < 70) ? rnd(22, 46) : rnd(6, 18);
        float hh  = (i < 70) ? rnd(18, 42) : rnd(4, 16);
        addRock(x, z, rad, hh, i);
    }

    // Desert cacti
    Color cac = Color::hex(0x3f6b2f);
    for (int i = 0; i < 110; ++i) {
        float x = st.minB.x + rnd() * st.sizeB.x;
        float z = st.minB.z + rnd() * st.sizeB.z;
        if (nearestTrack(st, {x, 0, z}).second < 24.0f) continue;
        if (std::hypot(x - st.pitC.x, z - st.pitC.z) < 120.0f) continue;
        float y = groundHeight(st, x, z);
        float hh = rnd(4.0f, 6.5f);
        pushCylinder(pv, {x, y, z}, 0.55f, 0.45f, hh, 5, cac);
        pushBox(pv, {x + 1.0f, y + hh * 0.6f, z}, {1.6f, 0.45f, 0.45f}, rnd(0, TAU), cac);
    }

    st.worldMatteMesh.upload(mv);
    st.worldPropsMesh.upload(pv);

    // Sky dome cube
    std::vector<Vertex> sv;
    pushBox(sv, {0, 0, 0}, {2, 2, 2}, 0, {1, 1, 1});
    st.skyMesh.upload(sv);
}

static void startRace(AppState& st) {
    st.raceState = 0;
    st.countdown = 3.6f;
    st.raceTime = st.lapStart = st.pen = st.cut = st.vel = 0.0f;
    st.lapsDone = 0;
    auto slot = [](int k) -> std::pair<int, float> {
        return {wrapIdx(-3 - (k / 2) * 3 - (k % 2)), (k % 2) ? 3.5f : -3.5f};
    };
    for (int k = 0; k < AI_COUNT; ++k) {
        auto [i, l] = slot(k < 7 ? k : k + 1);
        st.ai[k].s = float(i - TRACK_N);
        st.ai[k].lat = l;
        st.ai[k].lane = l * 0.6f;
        st.ai[k].v = 0;
        st.ai[k].fin = 0;
    }
    auto [i, l] = slot(7);
    st.idx = i;
    st.lastIdx = float(i);
    st.prog = float(i - TRACK_N);
    st.heading = std::atan2(st.F[i].x, st.F[i].z);
    st.carPos = trackAt(st, i, l, 0.02f);
    st.snapCam = true;
}

static void layoutButtons(AppState& st) {
    float w = float(st.width), h = float(st.height);
    float sc = std::clamp(h / 720.0f, 0.75f, 1.8f);
    float br = 68.0f * sc;
    st.btnL = {26*sc + br, h - 24*sc - br, br, 0, 0, true};
    st.btnR = {26*sc + br * 3.15f, h - 24*sc - br, br, 0, 0, true};
    st.btnD = {w - 26*sc - br * 3.1f, h - 20*sc - br * 0.85f, br * 0.82f, 0, 0, true};
    st.btnU = {w - 26*sc - br, h - 38*sc - br, br * 1.05f, 0, 0, true};

    float bw = 96 * sc, bh = 44 * sc, mg = 14 * sc;
    float mapBottom = mg + 96 * sc;
    st.btnCar = {w - mg - bw * 2.15f, mapBottom + 8*sc, 0, bw, bh, false};
    st.btnCam = {w - mg - bw,         mapBottom + 8*sc, 0, bw, bh, false};
    st.btnRst = {w - mg - bw * 1.55f, mapBottom + bh + 16*sc, 0, bw * 1.1f, bh, false};
    st.btnRestart = {w * 0.5f - 100*sc, h * 0.62f, 0, 200*sc, 56*sc, false};
}

static bool hitBtn(const Btn& b, float x, float y) {
    if (b.round) return std::hypot(x - b.cx, y - b.cy) <= b.rad * 1.25f;
    return x >= b.cx && x <= b.cx + b.w && y >= b.cy && y <= b.cy + b.h;
}

static void initGL(AppState& st) {
    const EGLint attribs[] = {
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
        EGL_SURFACE_TYPE, EGL_WINDOW_BIT,
        EGL_BLUE_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_RED_SIZE, 8,
        EGL_DEPTH_SIZE, 24,
        EGL_NONE
    };
    st.display = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    eglInitialize(st.display, nullptr, nullptr);
    EGLConfig config;
    EGLint numConfigs;
    eglChooseConfig(st.display, attribs, &config, 1, &numConfigs);
    EGLint format;
    eglGetConfigAttrib(st.display, config, EGL_NATIVE_VISUAL_ID, &format);
    ANativeWindow_setBuffersGeometry(st.app->window, 0, 0, format);
    st.surface = eglCreateWindowSurface(st.display, config, st.app->window, nullptr);
    const EGLint ctxAttribs[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
    st.context = eglCreateContext(st.display, config, nullptr, ctxAttribs);
    eglMakeCurrent(st.display, st.surface, st.surface, st.context);
    eglSwapInterval(st.display, 1);

    eglQuerySurface(st.display, st.surface, EGL_WIDTH, &st.width);
    eglQuerySurface(st.display, st.surface, EGL_HEIGHT, &st.height);
    glViewport(0, 0, st.width, st.height);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    st.skyProg = linkProgram(SKY_VS, SKY_FS);
    st.skyVP = glGetUniformLocation(st.skyProg, "uVP");
    st.skySun = glGetUniformLocation(st.skyProg, "uSunDir");

    st.worldProg = linkProgram(WORLD_VS, WORLD_FS);
    st.wModel = glGetUniformLocation(st.worldProg, "uModel");
    st.wVP = glGetUniformLocation(st.worldProg, "uVP");
    st.wSun = glGetUniformLocation(st.worldProg, "uSunDir");
    st.wCam = glGetUniformLocation(st.worldProg, "uCamPos");
    st.wFogCol = glGetUniformLocation(st.worldProg, "uFogCol");
    st.wFogNear = glGetUniformLocation(st.worldProg, "uFogNear");
    st.wFogFar = glGetUniformLocation(st.worldProg, "uFogFar");
    st.wGloss = glGetUniformLocation(st.worldProg, "uGloss");

    st.hudProg = linkProgram(HUD_VS, HUD_FS);
    st.hRes = glGetUniformLocation(st.hudProg, "uRes");

    buildTrack(st);
    buildWorld(st);
    for (int k = 0; k < 8; ++k)
        buildCarMesh(st.playerCars[k], CAR_SPECS[k], Color::hex(CAR_SPECS[k].color), 36);
    for (int k = 0; k < AI_COUNT; ++k) {
        st.ai[k].num = 11 + k;
        st.ai[k].skill = 0.86f + hash2(float(k), 9.0f) * 0.14f;
        Color col = Color::hsl(std::fmod(k * 0.137f, 1.0f), 0.8f, (k % 5) ? 0.45f : 0.8f);
        buildCarMesh(st.aiCars[k], CAR_SPECS[k % 8], col, 14);
    }

    layoutButtons(st);
    startRace(st);
    st.lastTime = nowSec();
    st.ready = true;
    LOGI("Desert Raceway initialized (%dx%d)", st.width, st.height);
}

static void termGL(AppState& st) {
    if (st.display != EGL_NO_DISPLAY) {
        eglMakeCurrent(st.display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        if (st.context != EGL_NO_CONTEXT) eglDestroyContext(st.display, st.context);
        if (st.surface != EGL_NO_SURFACE) eglDestroySurface(st.display, st.surface);
        eglTerminate(st.display);
    }
    st.display = EGL_NO_DISPLAY;
    st.context = EGL_NO_CONTEXT;
    st.surface = EGL_NO_SURFACE;
    st.ready = false;
    st.animating = false;
}

static void updateGame(AppState& st, float dt) {
    float steer = (st.keyL ? 1.0f : 0.0f) - (st.keyR ? 1.0f : 0.0f);
    st.steerOut = steer;

    if (st.raceState == 0) {
        st.countdown -= dt;
        if (st.countdown <= 0.0f) st.raceState = 1;
    }
    bool go = (st.raceState != 0);
    if (go) st.raceTime += dt;

    if (st.keyU && go) st.vel += (st.vel < 0 ? 30.0f : 15.0f * std::max(0.0f, 1.0f - st.vel / 80.0f)) * dt;
    if (st.keyD && go) st.vel -= (st.vel > 0 ? 32.0f : 8.0f) * dt;
    st.vel -= st.vel * (st.keyU ? 0.04f : 0.25f) * dt;
    st.vel = std::max(-10.0f, st.vel);

    float signV = st.vel >= 0 ? 1.0f : -1.0f;
    st.heading += steer * signV * std::min(std::fabs(st.vel) / 9.0f, 1.0f) * 1.7f / (1.0f + std::fabs(st.vel) / 38.0f) * dt;
    st.carPos.x += std::sin(st.heading) * st.vel * dt;
    st.carPos.z += std::cos(st.heading) * st.vel * dt;

    float bd = 1e18f; int bi = st.idx;
    for (int s = -15; s <= 15; ++s) {
        int i = wrapIdx(st.idx + s);
        float dx = st.carPos.x - st.P[i].x, dz = st.carPos.z - st.P[i].z;
        float d = dx*dx + dz*dz;
        if (d < bd) { bd = d; bi = i; }
    }
    st.idx = bi;
    Vec3 f = st.F[st.idx], r = st.R[st.idx];
    float dx = st.carPos.x - st.P[st.idx].x, dz = st.carPos.z - st.P[st.idx].z;
    float lat = dx * r.x + dz * r.z;
    float al  = dx * f.x + dz * f.z;
    float maxLat = st.W[st.idx] * 0.5f + 3.0f;
    float minLat = isPit(st.idx) ? -st.W[st.idx] * 0.5f - 12.0f : -maxLat;
    float cl = std::clamp(lat, minLat, maxLat);
    if (cl != lat) {
        st.carPos.x += r.x * (cl - lat);
        st.carPos.z += r.z * (cl - lat);
        st.vel *= 1.0f - 1.2f * dt;
        float d = std::atan2(f.x, f.z) - st.heading;
        d = std::atan2(std::sin(d), std::cos(d));
        if (std::fabs(d) < 1.6f) st.heading += d * 3.0f * dt;
    }
    if (std::fabs(lat) > st.W[st.idx] * 0.5f + 1.6f && !isPit(st.idx))
        st.vel *= 1.0f - 0.7f * dt;

    float slope = (st.P[wrapIdx(st.idx + 1)].y - st.P[wrapIdx(st.idx - 1)].y) / 8.0f;
    st.carPos.y = st.P[st.idx].y + slope * al + 0.03f;

    st.prog += wrapIdx(st.idx - int(st.lastIdx) + TRACK_N / 2) - TRACK_N / 2;
    st.lastIdx = float(st.idx);

    // AI update (zero allocations)
    for (int k = 0; k < AI_COUNT; ++k) {
        AICar& a = st.ai[k];
        int i = wrapIdx(int(std::floor(a.s)));
        float want = go ? st.vl[i] * a.skill * 0.85f : 0.0f;
        float lane = a.lane;
        for (int j = 0; j < AI_COUNT; ++j) {
            if (j == k) continue;
            const AICar& o = st.ai[j];
            float d = wrapIdx(int(o.s - a.s) + TRACK_N / 2) - TRACK_N / 2;
            if (d > 0 && d < 6 && std::fabs(o.lat - a.lat) < 2.8f) {
                lane = o.lat + (o.lat > 0 ? -3.6f : 3.6f);
                if (d < 1.6f && std::fabs(o.lat - a.lat) < 2.1f) want = std::min(want, o.v * 0.95f);
            }
        }
        {
            float d = wrapIdx(int(st.prog - a.s) + TRACK_N / 2) - TRACK_N / 2;
            if (d > 0 && d < 6 && std::fabs(lat - a.lat) < 2.8f) {
                lane = lat + (lat > 0 ? -3.6f : 3.6f);
                if (d < 1.6f && std::fabs(lat - a.lat) < 2.1f) want = std::min(want, st.vel * 0.95f);
            }
        }
        a.v += std::clamp(want - a.v, -32.0f * dt, 12.0f * (1.0f - a.v / 90.0f) * dt);
        a.s += a.v * dt * 0.25f;
        float lim = st.W[i] * 0.5f - 1.3f;
        a.lat += std::clamp(std::clamp(lane, -lim, lim) - a.lat, -4.0f * dt, 4.0f * dt);
        if (a.fin <= 0 && a.s >= LAPS * TRACK_N) a.fin = st.raceTime;
        float frac = a.s - std::floor(a.s);
        Vec3 A = trackAt(st, i, a.lat, 0.02f);
        Vec3 B = trackAt(st, wrapIdx(i + 1), a.lat, 0.02f);
        a.pos = Vec3::lerp(A, B, frac);
        a.yaw = std::atan2(st.F[i].x, st.F[i].z);

        float cdx = st.carPos.x - a.pos.x, cdz = st.carPos.z - a.pos.z;
        float dd = std::hypot(cdx, cdz);
        a.visible = (dd < 320.0f || st.mode == 5);
        if (dd < 2.6f && dd > 0.01f) {
            st.carPos.x += cdx / dd * (2.6f - dd);
            st.carPos.z += cdz / dd * (2.6f - dd);
            st.vel *= 1.0f - 1.5f * dt;
        }
    }

    if (st.raceState == 1) {
        st.cut = (std::fabs(lat) > st.W[st.idx] * 0.5f + 1.8f && !isPit(st.idx)) ? st.cut + dt : 0.0f;
        if (st.cut > 1.2f) { st.pen += 2.0f; st.cut = -3.0f; }
        if (int(std::floor(st.prog / TRACK_N)) > st.lapsDone) {
            st.lapsDone++;
            float lt = st.raceTime - st.lapStart;
            st.lapStart = st.raceTime;
            if (st.bestLap <= 0 || lt < st.bestLap) st.bestLap = lt;
            if (st.lapsDone >= LAPS) {
                st.raceState = 2;
                st.finishTotal = st.raceTime + st.pen;
                int rank = 1;
                for (int k = 0; k < AI_COUNT; ++k) {
                    float at = st.ai[k].fin > 0 ? st.ai[k].fin : st.raceTime + (LAPS * TRACK_N - st.ai[k].s) * 4.0f / (55.0f * st.ai[k].skill);
                    if (at < st.finishTotal) rank++;
                }
                st.finishRank = rank;
            }
        }
    }

    static const float gears[7] = {0, 18, 30, 42, 54, 66, 82};
    float spd = std::fabs(st.vel);
    st.gear = 1;
    while (st.gear < 6 && spd > gears[st.gear]) st.gear++;
    st.rpm = std::min(1.0f, 0.2f + 0.8f * (spd - gears[st.gear - 1]) / (gears[st.gear] - gears[st.gear - 1]));
    if (!go && st.keyU) st.rpm = 0.8f;

    // Camera
    Vec3 fw{std::sin(st.heading), 0, std::cos(st.heading)};
    Vec3 left{fw.z, 0, -fw.x};
    if (st.mode == 5) {
        st.camPos = {st.mid.x, 1500.0f, st.mid.z + 1100.0f};
        st.camLook = st.mid;
    } else if (st.mode == 1) {
        st.camPos = st.carPos + fw * 0.9f; st.camPos.y += 1.28f;
        st.camLook = st.carPos + fw * 20.0f; st.camLook.y += 0.9f;
    } else if (st.mode == 2) {
        st.camPos = st.carPos + fw * -0.1f + left * 0.3f; st.camPos.y += 1.1f;
        st.camLook = st.carPos + fw * 20.0f; st.camLook.y += 0.8f;
    } else if (st.mode == 3) {
        st.camPos = st.carPos + left * 8.0f; st.camPos.y += 1.8f;
        st.camLook = st.carPos; st.camLook.y += 0.6f;
    } else if (st.mode == 4) {
        int ti = wrapIdx((st.idx / 60) * 60 + 40);
        st.camPos = trackAt(st, ti, st.W[ti] * 0.5f + 3.0f, 4.0f);
        st.camLook = st.carPos;
    } else {
        Vec3 want = st.carPos + fw * -8.5f; want.y += 3.3f;
        float k = st.snapCam ? 1.0f : 1.0f - std::exp(-9.0f * dt);
        st.camPos = Vec3::lerp(st.camPos, want, k);
        st.camLook = st.carPos + fw * 6.0f; st.camLook.y += 1.0f;
    }
    st.snapCam = false;
    float targetFov = (st.mode == 4) ? 40.0f : (st.mode == 5 ? 62.0f : 62.0f + std::fabs(st.vel) * 0.08f);
    st.camFov += (targetFov - st.camFov) * std::min(1.0f, dt * 4.0f);
}

static void renderFrame(AppState& st) {
    if (!st.ready) return;
    glViewport(0, 0, st.width, st.height);
    glClearColor(0.62f, 0.77f, 0.88f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    float aspect = float(st.width) / std::max(1, st.height);
    Mat4 proj = Mat4::perspective(st.camFov, aspect, (st.mode == 1 || st.mode == 2) ? 0.2f : 1.0f, 6000.0f);
    Mat4 view = Mat4::lookAt(st.camPos, st.camLook, {0, 1, 0});
    Mat4 vp = Mat4::mul(proj, view);

    // 1. Sky dome (no translation)
    Mat4 viewNoTrans = view;
    viewNoTrans.m[12] = viewNoTrans.m[13] = viewNoTrans.m[14] = 0.0f;
    Mat4 skyVP = Mat4::mul(proj, viewNoTrans);
    glDepthMask(GL_FALSE);
    glUseProgram(st.skyProg);
    glUniformMatrix4fv(st.skyVP, 1, GL_FALSE, skyVP.m);
    glUniform3f(st.skySun, st.sunDir.x, st.sunDir.y, st.sunDir.z);
    st.skyMesh.draw();
    glDepthMask(GL_TRUE);

    // 2. World (road, desert, rocks, cacti, tunnel, buildings)
    glUseProgram(st.worldProg);
    glUniformMatrix4fv(st.wVP, 1, GL_FALSE, vp.m);
    glUniform3f(st.wSun, st.sunDir.x, st.sunDir.y, st.sunDir.z);
    glUniform3f(st.wCam, st.camPos.x, st.camPos.y, st.camPos.z);
    glUniform3f(st.wFogCol, 0.86f, 0.74f, 0.61f);
    glUniform1f(st.wFogNear, st.mode == 5 ? 3000.0f : 500.0f);
    glUniform1f(st.wFogFar,  st.mode == 5 ? 8000.0f : 2600.0f);
    Mat4 id = Mat4::identity();
    glUniformMatrix4fv(st.wModel, 1, GL_FALSE, id.m);
    glUniform1f(st.wGloss, 0.0f);
    st.worldMatteMesh.draw();
    st.worldPropsMesh.draw();

    // 3. Cars (glossy sky reflection + Blinn-Phong highlight)
    glUniform1f(st.wGloss, 1.0f);
    float slope = (st.P[wrapIdx(st.idx + 1)].y - st.P[wrapIdx(st.idx - 1)].y) / 8.0f;
    float pitch = -std::atan(slope * (std::sin(st.heading) * st.F[st.idx].x + std::cos(st.heading) * st.F[st.idx].z));
    Mat4 pm = Mat4::modelTRS(st.carPos, st.heading, pitch);
    glUniformMatrix4fv(st.wModel, 1, GL_FALSE, pm.m);
    st.playerCars[st.curCar].draw();

    for (int k = 0; k < AI_COUNT; ++k) {
        if (!st.ai[k].visible) continue;
        Mat4 am = Mat4::modelTRS(st.ai[k].pos, st.ai[k].yaw, 0.0f);
        glUniformMatrix4fv(st.wModel, 1, GL_FALSE, am.m);
        st.aiCars[k].draw();
    }

    // 4. HUD & Touch Controls
    glDisable(GL_DEPTH_TEST);
    st.hud.clear();
    float w = float(st.width), h = float(st.height);
    float sc = std::clamp(h / 720.0f, 0.75f, 1.8f);
    char buf[64];

    // Top-left info box
    st.hud.rect(14*sc, 14*sc, 210*sc, 98*sc, 0.10f, 0.08f, 0.07f, 0.68f);
    st.hud.rect(14*sc, 14*sc, 5*sc, 98*sc, 0.88f, 0.20f, 0.17f, 1.0f);
    std::snprintf(buf, sizeof(buf), "%d KMH", int(std::round(std::fabs(st.vel) * 3.6f)));
    st.hud.text(28*sc, 22*sc, 4.6f*sc, buf, 1, 1, 1, 1);

    int pos = 1;
    for (int k = 0; k < AI_COUNT; ++k) if (st.ai[k].s > st.prog) pos++;
    std::snprintf(buf, sizeof(buf), "POS %d/%d", pos, TOTAL_CARS);
    st.hud.text(28*sc, 52*sc, 3.0f*sc, buf, 1, 0.9f, 0.55f, 1);

    int curLap = std::min(LAPS, st.lapsDone + 1);
    std::snprintf(buf, sizeof(buf), "L%d/%d %d:%04.1f", curLap, LAPS, int(st.raceTime/60), std::fmod(st.raceTime, 60.0f));
    st.hud.text(28*sc, 72*sc, 2.6f*sc, buf, 0.9f, 0.9f, 0.9f, 1);

    // RPM bar + Gear
    char gch[4] = {st.vel < -1.0f ? 'R' : char('0' + st.gear), 0};
    st.hud.text(182*sc, 52*sc, 4.0f*sc, gch, 1, 1, 1, 1);
    st.hud.rect(28*sc, 95*sc, 180*sc, 9*sc, 0, 0, 0, 0.65f);
    if (st.rpm > 0.85f) st.hud.rect(28*sc, 95*sc, 180*sc * st.rpm, 9*sc, 1.0f, 0.23f, 0.19f, 1.0f);
    else                st.hud.rect(28*sc, 95*sc, 180*sc * st.rpm, 9*sc, 0.49f, 0.88f, 0.29f, 1.0f);

    // Top-right minimap
    float mw = 148*sc, mh = 96*sc, mx = w - 14*sc - mw, my = 14*sc;
    st.hud.rect(mx, my, mw, mh, 0.10f, 0.08f, 0.07f, 0.68f);
    float mk = std::min((mw - 16*sc) / st.sizeB.x, (mh - 14*sc) / st.sizeB.z);
    auto mpX = [&](float x){ return mx + mw*0.5f + (x - st.mid.x) * mk; };
    auto mpY = [&](float z){ return my + mh*0.5f + (z - st.mid.z) * mk; };
    for (int i = 0; i < TRACK_N; i += 10) {
        int j = wrapIdx(i + 10);
        st.hud.line(mpX(st.P[i].x), mpY(st.P[i].z), mpX(st.P[j].x), mpY(st.P[j].z), 2.5f*sc, 1, 1, 1, 0.9f);
    }
    for (int k = 0; k < AI_COUNT; ++k) {
        int i = wrapIdx(int(std::floor(st.ai[k].s)));
        st.hud.circle(mpX(st.P[i].x), mpY(st.P[i].z), 3.0f*sc, 8, 1.0f, 0.84f, 0.04f, 1.0f);
    }
    st.hud.circle(mpX(st.carPos.x), mpY(st.carPos.z), 4.2f*sc, 10, 1.0f, 0.23f, 0.19f, 1.0f);

    // Top-right buttons
    auto drawRectBtn = [&](const Btn& b, const char* label) {
        st.hud.rect(b.cx, b.cy, b.w, b.h, 0.10f, 0.08f, 0.07f, 0.72f);
        st.hud.text(b.cx + 16*sc, b.cy + 14*sc, 3.0f*sc, label, 1, 1, 1, 1);
    };
    drawRectBtn(st.btnCar, "CAR");
    drawRectBtn(st.btnCam, "CAM");
    drawRectBtn(st.btnRst, "RESET");

    // Touch pedals / steering
    auto drawPad = [&](const Btn& b, bool on, int dir) {
        float cr = on ? 0.88f : 0.11f, cg = on ? 0.20f : 0.09f, cb = on ? 0.17f : 0.08f;
        float ca = on ? 0.88f : 0.45f;
        st.hud.circle(b.cx, b.cy, b.rad, 24, cr, cg, cb, ca);
        float a = b.rad * 0.34f;
        if (dir == 0) st.hud.tri(b.cx - a, b.cy, b.cx + a*0.7f, b.cy - a, b.cx + a*0.7f, b.cy + a, 1, 1, 1, 0.92f); // left
        if (dir == 1) st.hud.tri(b.cx + a, b.cy, b.cx - a*0.7f, b.cy - a, b.cx - a*0.7f, b.cy + a, 1, 1, 1, 0.92f); // right
        if (dir == 2) st.hud.tri(b.cx, b.cy + a, b.cx - a, b.cy - a*0.7f, b.cx + a, b.cy - a*0.7f, 1, 1, 1, 0.92f); // down
        if (dir == 3) st.hud.tri(b.cx, b.cy - a, b.cx - a, b.cy + a*0.7f, b.cx + a, b.cy + a*0.7f, 1, 1, 1, 0.92f); // up
    };
    drawPad(st.btnL, st.keyL, 0);
    drawPad(st.btnR, st.keyR, 1);
    drawPad(st.btnD, st.keyD, 2);
    drawPad(st.btnU, st.keyU, 3);

    // Countdown / Finish overlay
    if (st.raceState == 0) {
        const char* txt = st.countdown > 2.6f ? "3" : (st.countdown > 1.6f ? "2" : (st.countdown > 0.6f ? "1" : "GO"));
        float s = 14.0f * sc;
        float tw = std::strlen(txt) * 4.0f * s;
        st.hud.text(w * 0.5f - tw * 0.5f, h * 0.34f, s, txt, 1, 1, 1, 1);
    } else if (st.raceState == 2) {
        st.hud.rect(w * 0.5f - 180*sc, h * 0.28f, 360*sc, 190*sc, 0.08f, 0.07f, 0.06f, 0.85f);
        std::snprintf(buf, sizeof(buf), "FINISH %d/%d", st.finishRank, TOTAL_CARS);
        st.hud.text(w * 0.5f - 140*sc, h * 0.34f, 5.2f*sc, buf, 1, 0.9f, 0.4f, 1);
        std::snprintf(buf, sizeof(buf), "TIME %d:%04.1f", int(st.finishTotal/60), std::fmod(st.finishTotal, 60.0f));
        st.hud.text(w * 0.5f - 120*sc, h * 0.44f, 4.0f*sc, buf, 1, 1, 1, 1);
        st.hud.rect(st.btnRestart.cx, st.btnRestart.cy, st.btnRestart.w, st.btnRestart.h, 0.88f, 0.20f, 0.17f, 1.0f);
        st.hud.text(st.btnRestart.cx + 38*sc, st.btnRestart.cy + 16*sc, 4.2f*sc, "AGAIN", 1, 1, 1, 1);
    }

    st.hud.flush(st.hudProg, st.hRes, w, h);
    glEnable(GL_DEPTH_TEST);

    eglSwapBuffers(st.display, st.surface);
}

static void updateTouches(AppState& st, AInputEvent* ev) {
    int action = AMotionEvent_getAction(ev) & AMOTION_EVENT_ACTION_MASK;
    int ptrIdx = (AMotionEvent_getAction(ev) & AMOTION_EVENT_ACTION_POINTER_INDEX_MASK) >> AMOTION_EVENT_ACTION_POINTER_INDEX_SHIFT;
    int count = AMotionEvent_getPointerCount(ev);

    // Handle discrete button taps on down
    if (action == AMOTION_EVENT_ACTION_DOWN || action == AMOTION_EVENT_ACTION_POINTER_DOWN) {
        float x = AMotionEvent_getX(ev, ptrIdx);
        float y = AMotionEvent_getY(ev, ptrIdx);
        if (hitBtn(st.btnCar, x, y)) { st.curCar = (st.curCar + 1) % 8; startRace(st); }
        else if (hitBtn(st.btnCam, x, y)) { st.mode = (st.mode + 1) % 6; st.snapCam = true; }
        else if (hitBtn(st.btnRst, x, y)) { st.vel = 0; st.heading = std::atan2(st.F[st.idx].x, st.F[st.idx].z); st.carPos = trackAt(st, st.idx, 0, 0.02f); st.snapCam = true; }
        else if (st.raceState == 2 && hitBtn(st.btnRestart, x, y)) { startRace(st); }
    }

    st.keyL = st.keyR = st.keyU = st.keyD = false;
    for (int i = 0; i < count; ++i) {
        if ((action == AMOTION_EVENT_ACTION_UP || action == AMOTION_EVENT_ACTION_POINTER_UP || action == AMOTION_EVENT_ACTION_CANCEL) && i == ptrIdx)
            continue;
        float x = AMotionEvent_getX(ev, i);
        float y = AMotionEvent_getY(ev, i);
        if (hitBtn(st.btnL, x, y)) st.keyL = true;
        if (hitBtn(st.btnR, x, y)) st.keyR = true;
        if (hitBtn(st.btnU, x, y)) st.keyU = true;
        if (hitBtn(st.btnD, x, y)) st.keyD = true;
    }
}

static int32_t handleInput(android_app* app, AInputEvent* ev) {
    auto* st = static_cast<AppState*>(app->userData);
    if (AInputEvent_getType(ev) == AINPUT_EVENT_TYPE_MOTION) {
        updateTouches(*st, ev);
        return 1;
    }
    return 0;
}

static void handleCmd(android_app* app, int32_t cmd) {
    auto* st = static_cast<AppState*>(app->userData);
    switch (cmd) {
        case APP_CMD_INIT_WINDOW:
            if (app->window) initGL(*st);
            break;
        case APP_CMD_TERM_WINDOW:
            termGL(*st);
            break;
        case APP_CMD_GAINED_FOCUS:
            st->animating = true;
            st->lastTime = nowSec();
            break;
        case APP_CMD_LOST_FOCUS:
            st->animating = false;
            st->keyL = st->keyR = st->keyU = st->keyD = false;
            break;
        case APP_CMD_WINDOW_RESIZED:
            if (st->ready) {
                eglQuerySurface(st->display, st->surface, EGL_WIDTH, &st->width);
                eglQuerySurface(st->display, st->surface, EGL_HEIGHT, &st->height);
                layoutButtons(*st);
            }
            break;
    }
}

void android_main(android_app* app) {
    AppState st;
    st.app = app;
    app->userData = &st;
    app->onAppCmd = handleCmd;
    app->onInputEvent = handleInput;

    while (true) {
        int events;
        android_poll_source* source;
        while (ALooper_pollAll(st.animating ? 0 : -1, nullptr, &events, (void**)&source) >= 0) {
            if (source) source->process(app, source);
            if (app->destroyRequested) {
                termGL(st);
                return;
            }
        }
        if (st.ready && st.animating) {
            double t = nowSec();
            float dt = float(std::min(0.05, std::max(0.001, t - st.lastTime)));
            st.lastTime = t;
            updateGame(st, dt);
            renderFrame(st);
        }
    }
}
