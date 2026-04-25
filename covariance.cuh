#include<stdint.h>
#include<cuda_runtime.h>
#include<math.h>

struct PolarAngles{
    int8_t theta1;
    int8_t theta2;
    int8_t theta3;
};

inline PolarAngles quaternion_to_polar(float qw, float qx, float qy, float qz){
    if(qw<0){
        qw = -qw;
        qx = -qx;
        qy = -qy;
        qz = -qz;
    }
    qw = fminf(1.0f, fmaxf(-1.0f, qw));
    float theta =   2.0f * acosf(qw);

    float s = sqrt(1- qw*qw);
    float ax, ay, az;
    if (s < 1e-6f) {
        ax = 0.0f; ay = 0.0f; az = 1.0f;
    } else {
        ax = qx / s;
        ay = qy / s;
        az = qz / s;
    }
    float phi = acosf(fminf(1.0f, fmaxf(-1.0f, az)));
    float psi = atan2f(ay, ax);
    if (psi < 0.0f) psi += 2.0f * M_PI;
    PolarAngles out;
    out.theta1 = (int8_t)roundf(theta * 127.0f / M_PI);
    out.theta2 = (int8_t)roundf(phi   * 127.0f / M_PI);
    out.theta3 = (int8_t)roundf(psi   * 127.0f / (2.0f * M_PI));
    return out;
}

__device__ inline float4 polar_to_quaternion(int8_t t1, int8_t t2, int8_t t3) {
    float theta = t1 * ((float)M_PI        / 127.0f);
    float phi   = t2 * ((float)M_PI        / 127.0f);
    float psi   = t3 * (2.0f * (float)M_PI / 127.0f);

    float sin_phi, cos_phi;
    float sin_psi, cos_psi;
    __sincosf(phi, &sin_phi, &cos_phi);
    __sincosf(psi, &sin_psi, &cos_psi);

    float ax = sin_phi * cos_psi;
    float ay = sin_phi * sin_psi;
    float az = cos_phi;

    float s, c;
    __sincosf(theta * 0.5f, &s, &c);

    return make_float4(
        ax * s,   // qx
        ay * s,   // qy
        az * s,   // qz
        c         // qw
    );
}


__device__ inline void reconstruct_covariance(
    float4 q,                        
    float sx, float sy, float sz,    
    float* cov                       
) {
    sx = __expf(sx);
    sy = __expf(sy);
    sz = __expf(sz);

    float qx=q.x, qy=q.y, qz=q.z, qw=q.w;

    float R00 = 1.0f - 2.0f*(qy*qy + qz*qz);
    float R01 = 2.0f*(qx*qy - qw*qz);
    float R02 = 2.0f*(qx*qz + qw*qy);

    float R10 = 2.0f*(qx*qy + qw*qz);
    float R11 = 1.0f - 2.0f*(qx*qx + qz*qz);
    float R12 = 2.0f*(qy*qz - qw*qx);

    float R20 = 2.0f*(qx*qz - qw*qy);
    float R21 = 2.0f*(qy*qz + qw*qx);
    float R22 = 1.0f - 2.0f*(qx*qx + qy*qy);

    float M00 = R00*sx,  M01 = R01*sy,  M02 = R02*sz;
    float M10 = R10*sx,  M11 = R11*sy,  M12 = R12*sz;
    float M20 = R20*sx,  M21 = R21*sy,  M22 = R22*sz;

    cov[0] = M00*M00 + M01*M01 + M02*M02;  // Σ_xx
    cov[1] = M00*M10 + M01*M11 + M02*M12;  // Σ_xy
    cov[2] = M00*M20 + M01*M21 + M02*M22;  // Σ_xz
    cov[3] = M10*M10 + M11*M11 + M12*M12;  // Σ_yy
    cov[4] = M10*M20 + M11*M21 + M12*M22;  // Σ_yz
    cov[5] = M20*M20 + M21*M21 + M22*M22;  // Σ_zz
}
