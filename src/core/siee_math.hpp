#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include "siee_types.hpp"

namespace field {

using V = std::array<double, Dim>;

inline double dot(const V& a, const V& b) {
    double s = 0.0;
    for (int i = 0; i < Dim; ++i) s += a[i] * b[i];
    return s;
}

inline double norm_sq(const V& a) { return dot(a, a); }

inline double norm(const V& a) { return std::sqrt(norm_sq(a)); }

inline V soft_cap_norm(V x, double max_norm = 16.0) {
    const double n2 = norm_sq(x);
    if (n2 > max_norm * max_norm) {
        const double scale = max_norm / std::sqrt(n2);
        for (int i = 0; i < Dim; ++i) x[i] *= scale;
    }
    return x;
}

inline V direction(K k) {
    V q{};
    const K h = mix(k + 17ULL);
    const double inv_s7 = 1.0 / std::sqrt(7.0);
    for (int i = 0; i < Dim; ++i) {
        q[i] = ((h >> i) & 1ULL) ? inv_s7 : -inv_s7;
    }
    return q;
}

// 7D Fano plane cross product: lines {{0,1,2},{0,3,4},{0,6,5},{1,3,5},{1,4,6},{2,3,6},{2,5,4}}.
inline V cross(const V& a, const V& b) {
    static constexpr int lines[7][3] = {
        {0, 1, 2}, {0, 3, 4}, {0, 6, 5}, {1, 3, 5}, {1, 4, 6}, {2, 3, 6}, {2, 5, 4}
    };
    V c{};
    for (const auto& l : lines) {
        for (int i = 0; i < 3; ++i) {
            const int u = l[i];
            const int v = l[(i + 1) % 3];
            const int w = l[(i + 2) % 3];
            c[w] += a[u] * b[v] - a[v] * b[u];
        }
    }
    return c;
}

// 7D non-associative bracket & Mobius twist T_g^2 = I.
struct Turn {
    V common{};
    V difference{};

    V value(double sign = 1.0) const {
        V r{};
        for (int i = 0; i < Dim; ++i) r[i] = common[i] + sign * difference[i];
        return r;
    }

    void flip() {
        for (auto& d : difference) d = -d;
    }

    void triad(const V& a, const V& b, const V& c, double parent_sign = 1.0) {
        const V l = cross(cross(a, b), c);
        const V r = cross(a, cross(b, c));
        for (int i = 0; i < Dim; ++i) {
            common[i] = 0.5 * (l[i] + r[i]);
            difference[i] = parent_sign * 0.5 * (l[i] - r[i]);
        }
    }
};

inline double value(double w, double d) {
    return (w * w * d) / (1.0 + w * d);
}

inline V mat_vec_7(const double A[Dim][Dim], const V& x) {
    V q{};
    for (int i = 0; i < Dim; ++i) {
        double s = 0.0;
        for (int j = 0; j < Dim; ++j) s += A[i][j] * x[j];
        q[i] = s;
    }
    return q;
}

// Exact 7x7 Cholesky inversion for strictly SPD matrix A (A >= I_7).
inline void invert_spd_7x7(const double A[Dim][Dim], double A_inv[Dim][Dim]) {
    double L[Dim][Dim]{};
    for (int i = 0; i < Dim; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i][j];
            for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
            if (i == j) {
                L[i][j] = std::sqrt(std::max(1e-15, s));
            } else {
                L[i][j] = s / L[j][j];
            }
        }
    }
    double Linv[Dim][Dim]{};
    for (int i = 0; i < Dim; ++i) {
        Linv[i][i] = 1.0 / L[i][i];
        for (int j = i + 1; j < Dim; ++j) {
            double s = 0.0;
            for (int k = i; k < j; ++k) s -= L[j][k] * Linv[k][i];
            Linv[j][i] = s / L[j][j];
        }
    }
    for (int i = 0; i < Dim; ++i) {
        for (int j = i; j < Dim; ++j) {
            double s = 0.0;
            for (int k = j; k < Dim; ++k) s += Linv[k][i] * Linv[k][j];
            A_inv[i][j] = s;
            A_inv[j][i] = s;
        }
    }
}

// Prior-anchored forgetting RLS Lens (k_eff & SIEECuriosity simultaneous update).
struct Lens {
    double G[Dim][Dim]{};
    double P[Dim][Dim]{};
    V b_vec{};
    V mean{};
    U updates{};
    U pad{};

    Lens() { reset(); }

    void reset() {
        for (int i = 0; i < Dim; ++i) {
            b_vec[i] = 0.0;
            mean[i] = 0.0;
            for (int j = 0; j < Dim; ++j) {
                G[i][j] = (i == j) ? 1.0 : 0.0;
                P[i][j] = (i == j) ? 1.0 : 0.0;
            }
        }
        updates = 0;
    }

    V act(const V& x) const { return mat_vec_7(P, x); }

    // Read-only preview of RLS step vector using prior-anchored pre-forgetting.
    V preview_step(const V& x, double lambda_base = 1.0) const {
        V v{};
        if (lambda_base >= 1.0) {
            v = act(x);
        } else {
            double G_pre[Dim][Dim]{};
            double P_pre[Dim][Dim]{};
            for (int i = 0; i < Dim; ++i) {
                for (int j = 0; j < Dim; ++j) {
                    G_pre[i][j] = lambda_base * G[i][j] + ((i == j) ? (1.0 - lambda_base) : 0.0);
                }
            }
            invert_spd_7x7(G_pre, P_pre);
            v = mat_vec_7(P_pre, x);
        }
        const double d = std::max(0.0, dot(x, v));
        V step{};
        const double inv = 1.0 / (1.0 + d);
        for (int i = 0; i < Dim; ++i) step[i] = v[i] * inv;
        return step;
    }

    // Apply prior-anchored forgetting G_pre = lambda * G + (1 - lambda) * I_7.
    void forget_step(double lambda_eff) {
        if (lambda_eff >= 1.0) return;
        const double om = 1.0 - lambda_eff;
        for (int i = 0; i < Dim; ++i) {
            b_vec[i] *= lambda_eff;
            for (int j = 0; j < Dim; ++j) {
                G[i][j] = lambda_eff * G[i][j] + ((i == j) ? om : 0.0);
            }
        }
        invert_spd_7x7(G, P);
        mean = mat_vec_7(P, b_vec);
    }

    // Stationary rank-1 update (pre-forgetting already applied if desired).
    V deposit_stationary(const V& x, double y) {
        const V v = act(x);
        const double d = std::max(0.0, dot(x, v));
        const double inv = 1.0 / (1.0 + d);
        V step{};
        for (int i = 0; i < Dim; ++i) step[i] = v[i] * inv;
        const double err = y - dot(mean, x);
        for (int i = 0; i < Dim; ++i) {
            mean[i] += step[i] * err;
            b_vec[i] += y * x[i];
            for (int j = 0; j < Dim; ++j) {
                G[i][j] += x[i] * x[j];
                P[i][j] -= step[i] * v[j];
            }
        }
        ++updates;
        if ((updates & 15u) == 0u) {
            invert_spd_7x7(G, P);
            mean = mat_vec_7(P, b_vec);
        } else {
            for (int i = 0; i < Dim; ++i) {
                for (int j = i + 1; j < Dim; ++j) {
                    const double sym = 0.5 * (P[i][j] + P[j][i]);
                    P[i][j] = sym;
                    P[j][i] = sym;
                }
            }
        }
        return step;
    }

    // Full prior-anchored adaptive k_eff update.
    V deposit(const V& x, double y, double lambda_base = 1.0,
              double lambda_min = 0.90, double k_cap = 64.0) {
        if (lambda_base < 1.0) {
            const V v0 = act(x);
            const double d0 = std::max(0.0, dot(x, v0));
            const double err0 = y - dot(mean, x);
            const double surprise = (err0 * err0) / (1.0 + d0);
            const double denom = k_cap + std::min(k_cap, surprise * k_cap);
            const double lambda_eff = std::max(lambda_min, lambda_base * k_cap / denom);
            forget_step(lambda_eff);
        }
        return deposit_stationary(x, y);
    }
};

// Unregularized QR Contact: R^T R = G_d on span(Q), R^T Z = Q^T sum d (y - p)^T.
struct Contact {
    int rank{};
    int pad{};
    V Q[Dim]{};
    double R[Dim][Dim]{};
    V Z[Dim]{};

    void reset() {
        rank = 0;
        for (int i = 0; i < Dim; ++i) {
            Q[i] = {};
            Z[i] = {};
            for (int j = 0; j < Dim; ++j) R[i][j] = 0.0;
        }
    }

    void update(const V& p, const V& q, const V& y_vec) {
        V d{};
        V e{};
        for (int j = 0; j < Dim; ++j) {
            d[j] = q[j] - p[j];
            e[j] = y_vec[j] - p[j];
        }
        const double d_norm = norm(d);
        if (d_norm <= 1e-15) return;

        double c[Dim]{};
        V res = d;
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i < rank; ++i) {
                const double dc = dot(Q[i], res);
                c[i] += dc;
                for (int j = 0; j < Dim; ++j) res[j] -= dc * Q[i][j];
            }
        }
        const double beta = norm(res);
        if (rank < Dim && beta > 1e-12 * std::max(1.0, d_norm)) {
            const double inv_b = 1.0 / beta;
            for (int j = 0; j < Dim; ++j) Q[rank][j] = res[j] * inv_b;
            c[rank] = beta;
            for (int j = 0; j < Dim; ++j) {
                R[rank][j] = 0.0;
                R[j][rank] = 0.0;
                Z[rank][j] = 0.0;
            }
            ++rank;
        }

        // Givens rotations to absorb c^T into R and e^T into Z.
        for (int i = 0; i < rank; ++i) {
            const double rho = std::hypot(R[i][i], c[i]);
            if (rho <= 1e-18) continue;
            const double cs = R[i][i] / rho;
            const double sn = c[i] / rho;
            R[i][i] = rho;
            c[i] = 0.0;
            for (int j = i + 1; j < rank; ++j) {
                const double r_ij = R[i][j];
                const double c_j = c[j];
                R[i][j] = cs * r_ij + sn * c_j;
                c[j] = -sn * r_ij + cs * c_j;
            }
            for (int j = 0; j < Dim; ++j) {
                const double z_ij = Z[i][j];
                const double e_j = e[j];
                Z[i][j] = cs * z_ij + sn * e_j;
                e[j] = -sn * z_ij + cs * e_j;
            }
        }
    }

    // Returns strictly the learned offset on span(Q); returns 0 when rank==0 or (q-p) perp Q.
    V read_offset(const V& p, const V& q) const {
        if (rank == 0) return {};
        V d{};
        for (int j = 0; j < Dim; ++j) d[j] = q[j] - p[j];
        double c[Dim]{};
        for (int i = 0; i < rank; ++i) c[i] = dot(Q[i], d);

        double s[Dim]{};
        for (int i = 0; i < rank; ++i) {
            double sum = c[i];
            for (int k = 0; k < i; ++k) sum -= R[k][i] * s[k];
            s[i] = (std::abs(R[i][i]) > 1e-15) ? (sum / R[i][i]) : 0.0;
        }
        V out{};
        for (int i = 0; i < rank; ++i) {
            for (int j = 0; j < Dim; ++j) out[j] += s[i] * Z[i][j];
        }
        return out;
    }
};

}  // namespace field
