#include <limits.h>
/* Real, sorted, duplicate-free CSR. ILU(0) with right-preconditioned
 * restarted GMRES (Saad and Schultz, 1986, doi:10.1137/0907058).
 * Experimental solution-only path. No public factor state is published. */
enum { RESTART = 8, CYCLES = 2 };
typedef struct {
    int *diag;
    double *lu, *work;
    int steps;
} Incomplete;

static void discard_ilu(Incomplete *p)
{
    free(p->diag);
    free(p->lu);
    free(p->work);
    *p = (Incomplete){0};
}

/* Negative results request a direct rebuild. Positions from earlier rows
 * are strictly below ap[i], so the index map needs no clearing per row. */
static int build_ilu(const SSMat *a, Incomplete *p)
{
    if (a->is_cplx || a->n <= 0 || a->nnz > INT_MAX) return -1;
    size_t n = a->n;
    p->diag = malloc(2*n*sizeof(int));
    p->lu = malloc(a->nnz*sizeof(double));
    p->work = calloc(n, (RESTART+2)*sizeof(double));
    if (!p->diag || !p->lu || !p->work) return -1;
    int *map = p->diag+n;
    for (int i=0; i<a->n; i++) map[i]=-1;
    double *v = p->lu;
    for (int i=0; i<a->n; i++) {
        int lo=a->ap[i], end=a->ap[i+1];
        double scale=0;
        for (int q=lo; q<end; q++) {
            int col=a->ai[q];
            if (col<0 || col>=a->n || (q>lo && col<=a->ai[q-1])) return -1;
            map[col]=q;
            v[q]=a->ax[q];
            if (!isfinite(v[q])) return -1;
            if (fabs(v[q])>scale) scale=fabs(v[q]);
        }
        int d=p->diag[i]=map[i];
        if (d<lo || fabs(v[d])<=1e-6*scale) return -1;
        for (int q=lo; q<d; q++) {
            int j=a->ai[q];
            double l=v[q]*=v[p->diag[j]];
            for (int k=p->diag[j]+1; k<a->ap[j+1]; k++) {
                int pos=map[a->ai[k]];
                if (pos>=lo) v[pos]-=l*v[k];
            }
        }
        if (!isfinite(v[d]) || fabs(v[d])<=1e-10*scale) return -1;
        v[d]=1/v[d];
        if (!isfinite(v[d])) return -1;
    }
    return 0;
}

static void apply_ilu(const SSMat *a, const Incomplete *p, double *z)
{
    for (int i=0; i<a->n; i++)
        for (int q=a->ap[i]; q<p->diag[i]; q++) z[i]-=p->lu[q]*z[a->ai[q]];
    for (int i=a->n-1; i>=0; i--) {
        for (int q=p->diag[i]+1; q<a->ap[i+1]; q++) z[i]-=p->lu[q]*z[a->ai[q]];
        z[i]*=p->lu[p->diag[i]];
    }
}

static double dot_ilu(const double *x, const double *y, size_t n)
{
    double s=0;
    for (size_t i=0; i<n; i++) s+=x[i]*y[i];
    return s;
}

/* Reuse x across steps. Projected residuals can only end an Arnoldi cycle.
 * Accept a solution solely after checking b-Ax in original coordinates. */
static int solve_ilu(const SSMat *a, Incomplete *p, const double *b, double *x, double tol)
{
    size_t n=a->n;
    double *v=p->work, *z=v+(RESTART+1)*n;
    double goal=sqrt(dot_ilu(b,b,n))*fmin(tol*0.1,1e-13);
    p->steps=0;
    for (int cycle=0; cycle<=CYCLES; cycle++) {
        double error=correction_error(a,b,x,v,tol);
        if (error<1) return p->steps;
        if (!isfinite(error) || cycle==CYCLES) return -1;
        double h[RESTART+1][RESTART]={0}, g[RESTART+1]={0}, c[RESTART], s[RESTART];
        g[0]=sqrt(dot_ilu(v,v,n));
        if (!(g[0]>0) || !isfinite(g[0])) return -1;
        for (size_t i=0; i<n; i++) v[i]/=g[0];
        int k=0;
        for (int j=0; j<RESTART; j++) {
            double *w=v+(j+1)*n;
            memcpy(z,v+j*n,n*sizeof(double));
            apply_ilu(a,p,z);
            for (size_t i=0; i<n; i++) {
                double sum=0;
                for (int q=a->ap[i]; q<a->ap[i+1]; q++) sum+=a->ax[q]*z[a->ai[q]];
                w[i]=sum;
            }
            for (int t=0; t<=j; t++) {
                double *u=v+t*n;
                h[t][j]=dot_ilu(u,w,n);
                for (size_t i=0; i<n; i++) w[i]-=h[t][j]*u[i];
            }
            double norm=h[j+1][j]=sqrt(dot_ilu(w,w,n));
            for (int t=0; t<j; t++) {
                double u=h[t][j], l=h[t+1][j];
                h[t][j]=c[t]*u+s[t]*l;
                h[t+1][j]=c[t]*l-s[t]*u;
            }
            double r=hypot(h[j][j],norm);
            if (!(r>0) || !isfinite(r)) return -1;
            c[j]=h[j][j]/r;
            s[j]=norm/r;
            h[j][j]=r;
            g[j+1]=-s[j]*g[j];
            g[j]*=c[j];
            k=j+1;
            p->steps++;
            if (fabs(g[j+1])<=goal || norm==0) break;
            for (size_t i=0; i<n; i++) w[i]/=norm;
        }
        memset(z,0,n*sizeof(double));
        for (int j=k-1; j>=0; j--) {
            for (int t=j+1; t<k; t++) g[j]-=h[j][t]*g[t];
            g[j]/=h[j][j];
            for (size_t i=0; i<n; i++) z[i]+=g[j]*v[j*n+i];
        }
        apply_ilu(a,p,z);
        for (size_t i=0; i<n; i++) x[i]+=z[i];
    }
    return -1;
}
