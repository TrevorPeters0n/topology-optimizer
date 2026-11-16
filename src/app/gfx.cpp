#include "gfx.h"
#include <algorithm>
#include <stdexcept>

namespace gfx {

Mat4 mul(const Mat4& a, const Mat4& b) {
    Mat4 r;
    for (int c = 0; c < 4; ++c)
        for (int row = 0; row < 4; ++row) {
            float s = 0;
            for (int k = 0; k < 4; ++k) s += a.m[k * 4 + row] * b.m[c * 4 + k];
            r.m[c * 4 + row] = s;
        }
    return r;
}

Mat4 perspective(float fovy, float aspect, float zn, float zf) {
    Mat4 r;
    const float f = 1.0f / std::tan(0.5f * fovy);
    for (float& v : r.m) v = 0;
    r.m[0] = f / aspect;
    r.m[5] = f;
    r.m[10] = (zf + zn) / (zn - zf);
    r.m[11] = -1;
    r.m[14] = 2 * zf * zn / (zn - zf);
    return r;
}

static void cross(const float a[3], const float b[3], float o[3]) {
    o[0] = a[1] * b[2] - a[2] * b[1]; o[1] = a[2] * b[0] - a[0] * b[2]; o[2] = a[0] * b[1] - a[1] * b[0];
}
static void normalize(float v[3]) {
    const float l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (l > 0) { v[0] /= l; v[1] /= l; v[2] /= l; }
}

Mat4 lookAt(const float eye[3], const float at[3], const float up[3]) {
    float f[3] = {at[0] - eye[0], at[1] - eye[1], at[2] - eye[2]};
    normalize(f);
    float s[3]; cross(f, up, s); normalize(s);
    float u[3]; cross(s, f, u);
    Mat4 r;
    r.m[0] = s[0]; r.m[4] = s[1]; r.m[8] = s[2];
    r.m[1] = u[0]; r.m[5] = u[1]; r.m[9] = u[2];
    r.m[2] = -f[0]; r.m[6] = -f[1]; r.m[10] = -f[2];
    r.m[12] = -(s[0] * eye[0] + s[1] * eye[1] + s[2] * eye[2]);
    r.m[13] = -(u[0] * eye[0] + u[1] * eye[1] + u[2] * eye[2]);
    r.m[14] = f[0] * eye[0] + f[1] * eye[1] + f[2] * eye[2];
    return r;
}

void Camera::eye(float e[3]) const {
    e[0] = target[0] + distance * std::cos(pitch) * std::cos(yaw);
    e[1] = target[1] + distance * std::cos(pitch) * std::sin(yaw);
    e[2] = target[2] + distance * std::sin(pitch);
}

void Camera::orbit(float dx, float dy) {
    yaw -= 0.008f * dx;
    pitch = std::clamp(pitch + 0.008f * dy, -1.55f, 1.55f);
}

void Camera::pan(float dx, float dy, float viewportHeight) {
    // Move the target in the camera plane so the model follows the cursor.
    float e[3]; eye(e);
    float f[3] = {target[0] - e[0], target[1] - e[1], target[2] - e[2]};
    normalize(f);
    const float up[3] = {0, 0, 1};
    float s[3]; cross(f, up, s); normalize(s);
    float u[3]; cross(s, f, u);
    const float scale = 2.0f * distance * std::tan(0.5f * fovy) / std::max(viewportHeight, 1.0f);
    for (int a = 0; a < 3; ++a) target[a] += scale * (-dx * s[a] + dy * u[a]);
}

void Camera::zoom(float wheel) { distance = std::clamp(distance * std::pow(0.88f, wheel), 1e-3f, 1e7f); }

void Camera::fit(const double lo[3], const double hi[3]) {
    double r2 = 0;
    for (int a = 0; a < 3; ++a) {
        target[a] = float(0.5 * (lo[a] + hi[a]));
        r2 += 0.25 * (hi[a] - lo[a]) * (hi[a] - lo[a]);
    }
    distance = float(std::sqrt(r2) / std::sin(0.5 * fovy)) * 1.05f;
}

void Camera::ray(float px, float py, float w, float h, double origin[3], double dir[3]) const {
    float e[3]; eye(e);
    float f[3] = {target[0] - e[0], target[1] - e[1], target[2] - e[2]};
    normalize(f);
    const float up[3] = {0, 0, 1};
    float s[3]; cross(f, up, s); normalize(s);
    float u[3]; cross(s, f, u);
    const float ty = std::tan(0.5f * fovy), tx = ty * w / h;
    const float nx = 2.0f * (px + 0.5f) / w - 1.0f, ny = 1.0f - 2.0f * (py + 0.5f) / h;
    for (int a = 0; a < 3; ++a) {
        origin[a] = e[a];
        dir[a] = f[a] + nx * tx * s[a] + ny * ty * u[a];
    }
}

Mat4 Camera::view() const {
    float e[3]; eye(e);
    const float up[3] = {0, 0, 1};
    return lookAt(e, target, up);
}

Mat4 Camera::proj(float aspect) const { return perspective(fovy, aspect, distance * 0.01f, distance * 20.0f); }

Buffer::~Buffer() {
    if (vbo_) glDeleteBuffers(1, &vbo_);
    if (vao_) glDeleteVertexArrays(1, &vao_);
}

void Buffer::upload(const std::vector<Vertex>& v, GLenum primitive) {
    if (!vao_) { glGenVertexArrays(1, &vao_); glGenBuffers(1, &vbo_); }
    glBindVertexArray(vao_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(v.size() * sizeof(Vertex)), v.empty() ? nullptr : v.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)(6 * sizeof(float)));
    glBindVertexArray(0);
    count_ = GLsizei(v.size());
    prim_ = primitive;
}

void Buffer::draw() const {
    if (!count_) return;
    glBindVertexArray(vao_);
    glDrawArrays(prim_, 0, count_);
    glBindVertexArray(0);
}

static GLuint compile(GLenum type, const char* src) {
    const GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetShaderInfoLog(s, sizeof(log), nullptr, log);
        throw std::runtime_error(std::string("shader compile error: ") + log);
    }
    return s;
}

void Shader::build() {
    const char* vs =
        "#version 330 core\n"
        "layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNormal; layout(location=2) in vec3 aColor;\n"
        "uniform mat4 uVP; out vec3 vPos; out vec3 vNormal; out vec3 vColor;\n"
        "void main(){ vPos = aPos; vNormal = aNormal; vColor = aColor; gl_Position = uVP * vec4(aPos, 1.0); }\n";
    // Headlight shading: brightness from the angle between the surface and the view direction,
    // two-sided so inverted or open surfaces are still readable.
    const char* fs =
        "#version 330 core\n"
        "in vec3 vPos; in vec3 vNormal; in vec3 vColor; uniform vec3 uEye; uniform int uLit; out vec4 oColor;\n"
        "void main(){ vec3 c = vColor;\n"
        "  if (uLit != 0) { vec3 n = normalize(vNormal); vec3 v = normalize(uEye - vPos);\n"
        "    float d = abs(dot(n, v)); float up = 0.5 + 0.5 * n.z;\n"
        "    c *= 0.30 + 0.55 * d + 0.15 * up; }\n"
        "  oColor = vec4(c, 1.0); }\n";
    const GLuint v = compile(GL_VERTEX_SHADER, vs), f = compile(GL_FRAGMENT_SHADER, fs);
    prog_ = glCreateProgram();
    glAttachShader(prog_, v);
    glAttachShader(prog_, f);
    glLinkProgram(prog_);
    GLint ok = 0;
    glGetProgramiv(prog_, GL_LINK_STATUS, &ok);
    if (!ok) throw std::runtime_error("shader link error");
    glDeleteShader(v);
    glDeleteShader(f);
    uVP_ = glGetUniformLocation(prog_, "uVP");
    uEye_ = glGetUniformLocation(prog_, "uEye");
    uLit_ = glGetUniformLocation(prog_, "uLit");
}

void Shader::use(const Mat4& vp, const float eye[3], bool lit) const {
    glUseProgram(prog_);
    glUniformMatrix4fv(uVP_, 1, GL_FALSE, vp.m);
    glUniform3fv(uEye_, 1, eye);
    glUniform1i(uLit_, lit ? 1 : 0);
}

} // namespace gfx
