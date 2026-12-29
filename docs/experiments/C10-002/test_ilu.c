#include <assert.h>
#include <time.h>
#include "hyperlu.h"
#include "mm_loader.h"
#include "correction.h"
#include "ilu.h"

int main(void)
{
    /* Eliminating column zero produces two entries outside the pattern. */
    int ap[]={0,3,5,7}, ai[]={0,1,2,0,1,0,2};
    double ax[]={4,1,1,2,5,1,3}, b[]={6,7,4}, x[3]={0};
    SSMat a={.n=3,.nnz=7,.ap=ap,.ai=ai,.ax=ax};
    Incomplete p={0};
    assert(!build_ilu(&a,&p));
    assert(solve_ilu(&a,&p,b,x,1e-8)>0);
    for (int i=0;i<3;i++) assert(fabs(x[i]-1)<1e-12);
    ax[0]=6;
    b[0]=14; b[1]=9; b[2]=5;
    assert(solve_ilu(&a,&p,b,x,1e-8)>0);
    assert(fabs(x[0]-2)<1e-12 && fabs(x[1]-1)<1e-12 && fabs(x[2]-1)<1e-12);
    memset(b,0,sizeof b);
    memset(x,0,sizeof x);
    assert(solve_ilu(&a,&p,b,x,1e-8)==0);
    b[0]=NAN;
    assert(solve_ilu(&a,&p,b,x,1e-8)<0);
    discard_ilu(&p);
    ax[0]=0;
    assert(build_ilu(&a,&p)<0);
    discard_ilu(&p);
    ax[0]=1; ax[4]=2; /* Zero pivot after the first update. */
    assert(build_ilu(&a,&p)<0);
    discard_ilu(&p);
    a.is_cplx=1;
    assert(build_ilu(&a,&p)<0);
    discard_ilu(&p);
}
