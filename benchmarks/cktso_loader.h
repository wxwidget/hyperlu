#ifndef HYPERLU_BENCH_CKTSO_LOADER_H
#define HYPERLU_BENCH_CKTSO_LOADER_H

#include <dlfcn.h>
#include <stdbool.h>
#include <stdio.h>

typedef void *ICktsoSolver;
typedef int (*cktso_create_t)(ICktsoSolver *, int **, const long long **);
typedef int (*cktso_analyze_t)(ICktsoSolver, bool, int, const int *, const int *, const double *, int);
typedef int (*cktso_factor_t)(ICktsoSolver, const double *, bool);
typedef int (*cktso_refactor_t)(ICktsoSolver, const double *);
typedef int (*cktso_solve_t)(ICktsoSolver, const double *, double *, bool, bool);
typedef int (*cktso_destroy_t)(ICktsoSolver);

static cktso_create_t   c_create;
static cktso_analyze_t  c_analyze;
static cktso_factor_t   c_factor;
static cktso_refactor_t c_refactor;
static cktso_solve_t    c_solve;
static cktso_destroy_t  c_destroy;

static int load_cktso(const char *path) {
    void *h = dlopen(path, RTLD_NOW);
    if (!h) {
        fprintf(stderr, "[bench_cktso] dlopen(%s) failed: %s\n", path, dlerror());
        return -1;
    }
    c_create   = (cktso_create_t)dlsym(h, "CKTSO_CreateSolver");
    c_analyze  = (cktso_analyze_t)dlsym(h, "CKTSO_Analyze");
    c_factor   = (cktso_factor_t)dlsym(h, "CKTSO_Factorize");
    c_refactor = (cktso_refactor_t)dlsym(h, "CKTSO_Refactorize");
    c_solve    = (cktso_solve_t)dlsym(h, "CKTSO_Solve");
    c_destroy  = (cktso_destroy_t)dlsym(h, "CKTSO_DestroySolver");
    if (!c_create || !c_analyze || !c_factor || !c_refactor || !c_solve || !c_destroy) {
        fprintf(stderr, "[bench_cktso] Missing required CKTSO_* symbols in %s\n", path);
        return -2;
    }
    return 0;
}

#endif
