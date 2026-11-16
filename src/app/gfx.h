// Small OpenGL helpers for the viewer: matrices, shader, vertex buffers, orbit camera.
#pragma once
#include <glad/glad.h>
#include <cmath>
#include <string>
#include <vector>

namespace gfx {

struct Mat4 {
    float m[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}; // column-major
};
Mat4 mul(const Mat4& a, const Mat4& b);
Mat4 perspective(float fovyRad, float aspect, float zn, float zf);
Mat4 lookAt(const float eye[3], const float at[3], const float up[3]);

// Orbit camera, z up. Angles in radians.
struct Camera {
    float target[3] = {0, 0, 0};
    float distance = 100.0f;
    float yaw = -0.9f, pitch = 0.45f;
    float fovy = 0.6f;

    void eye(float e[3]) const;
    void orbit(float dx, float dy);          // mouse delta in pixels
    void pan(float dx, float dy, float viewportHeight);
    void zoom(float wheel);
    void fit(const double lo[3], const double hi[3]);
    // World-space ray through pixel (px, py) of a w x h viewport (origin top-left).
    void ray(float px, float py, float w, float h, double origin[3], double dir[3]) const;
    Mat4 view() const;
    Mat4 proj(float aspect) const;
};

// Interleaved position (3 floats) + normal (3 floats) + colour (3 floats).
struct Vertex { float p[3], n[3], c[3]; };

class Buffer {
public:
    ~Buffer();
    void upload(const std::vector<Vertex>& v, GLenum primitive);
    void draw() const;
    bool empty() const { return count_ == 0; }
    size_t vertexCount() const { return size_t(count_); }
private:
    GLuint vao_ = 0, vbo_ = 0;
    GLsizei count_ = 0;
    GLenum prim_ = GL_TRIANGLES;
};

class Shader {
public:
    void build();
    void use(const Mat4& viewProj, const float eye[3], bool lit) const;
private:
    GLuint prog_ = 0;
    GLint uVP_ = -1, uEye_ = -1, uLit_ = -1;
};

} // namespace gfx
