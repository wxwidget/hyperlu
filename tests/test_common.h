#ifndef HYPERLU_TEST_COMMON_H
#define HYPERLU_TEST_COMMON_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "hyperlu.h"

/* Keep checks enabled when the library is built with NDEBUG. */
#define CHECK(expression) do { \
    if (!(expression)) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expression); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

static void check_vector(const double actual[], const double expected[], size_t n)
{
    for (size_t i = 0; i < n; ++i)
    {
        if (!(fabs(actual[i] - expected[i]) < 1e-10))
        {
            fprintf(stderr, "entry %zu: got %.17g, expected %.17g\n",
                    i, actual[i], expected[i]);
            exit(EXIT_FAILURE);
        }
    }
}

#endif
