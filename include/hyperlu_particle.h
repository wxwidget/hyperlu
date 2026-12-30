#ifndef HYPERLU_PARTICLE_H
#define HYPERLU_PARTICLE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C"
{
#endif

    /** Implicit diffusion with one identical spherical particle per axial cell.
     * Each unknown has a positive storage/dt coefficient. Each nonnegative
     * edge k between u and v adds k*(u-v) to row u and k*(v-u) to row v.
     * All arrays have the lengths below. Empty edge arrays may be NULL.
     */
    typedef struct
    {
        size_t cells, shells;
        const double *solid_mass;  /**< shells, center to surface */
        const double *radial;      /**< shells-1, shared radial conductances */
        const double *liquid_mass; /**< cells */
        const double *axial;       /**< cells-1, electrolyte conductances */
        const double *exchange;    /**< cells, surface to electrolyte */
    } HyperLUParticleSystem;

    /** Solve one real system. rhs and x have (shells+1)*cells entries in
     * shell-major order, followed by the electrolyte. rhs may equal x.
     * work needs 2*cells + 2*shells doubles. No other overlap is permitted.
     * Returns 0 on success, -1 on invalid arguments, -2 on numerical failure.
     * On failure discard x. Check the residual for ill-conditioned inputs.
     */
    int HyperLU_ParticleSolve(const HyperLUParticleSystem *system, const double *rhs, double *x,
                              double *work, size_t work_count);

#ifdef __cplusplus
}
#endif
#endif
