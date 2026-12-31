# References

Cite HyperLU as *HyperLU contributors. HyperLU, sparse direct LU solver. Version identified by the Git commit used.* Include the repository URL and commit in benchmark reports. [HyperLU repository](https://github.com/wxwidget/hyperlu)

## Algorithms

- Pınar, A., and Aykanat, C. (2004). Fast optimal load balancing algorithms for 1D partitioning. *Journal of Parallel and Distributed Computing*, 64(8), 974–996. [HyperLU uses a heuristic over legal cuts](docs/experiments/C10-023/README.md).

- Brent, R. P. (1974). The parallel evaluation of general arithmetic expressions. *Journal of the ACM*, 21(2), 201–206. [DOI](https://doi.org/10.1145/321812.321815) · [Work and span in HyperLU](docs/experiments/C10-021/README.md)

- Rose, D. J., Tarjan, R. E., and Lueker, G. S. (1976). Algorithmic aspects of vertex elimination on graphs. *SIAM Journal on Computing*, 5(2), 266–283. [DOI](https://doi.org/10.1137/0205021) · [Independent sets in HyperLU](docs/experiments/C10-020/README.md)

- Liu, J. W. H. (1990). The role of elimination trees in sparse factorization. *SIAM Journal on Matrix Analysis and Applications*, 11(1), 134–172. [DOI](https://doi.org/10.1137/0611010) · [Tree renumbering and ownership in HyperLU](docs/experiments/H1-004/README.md)

- Gilbert, J. R., and Peierls, T. (1988). Sparse partial pivoting in time proportional to arithmetic operations. *SIAM Journal on Scientific and Statistical Computing*, 9(5), 862–874. [DOI](https://doi.org/10.1137/0909058)
- Amestoy, P. R., Davis, T. A., and Duff, I. S. (1996). An approximate minimum degree ordering algorithm. *SIAM Journal on Matrix Analysis and Applications*, 17(4), 886–905. [DOI](https://doi.org/10.1137/S0895479894278952)
- Davis, T. A., and Duff, I. S. (1997). An unsymmetric-pattern multifrontal method for sparse LU factorization. *SIAM Journal on Matrix Analysis and Applications*, 18(1), 140–158. [DOI](https://doi.org/10.1137/S0895479894246905)

## Data and comparison solvers

- Davis, T. A., and Hu, Y. (2011). The University of Florida Sparse Matrix Collection. *ACM Transactions on Mathematical Software*, 38(1), Article 1. [Matrix collection](https://sparse.tamu.edu/) · [DOI](https://doi.org/10.1145/2049662.2049663)
- Davis, T. A., and Palamadai Natarajan, E. (2010). Algorithm 907: KLU, a direct sparse solver for circuit simulation problems. *ACM Transactions on Mathematical Software*, 37(3), Article 36. [KLU](https://github.com/DrTimothyAldenDavis/SuiteSparse/tree/dev/KLU) · [DOI](https://doi.org/10.1145/1824801.1824814)
- [UMFPACK in SuiteSparse](https://github.com/DrTimothyAldenDavis/SuiteSparse/tree/dev/UMFPACK)
- [NICSLU](https://github.com/chenxm1986/nicslu)
- [CKTSO](https://github.com/chenxm1986/cktso)

## Methods in the source

The sources below describe the underlying methods. HyperLU combines them with its own candidate selection, fill limits, and execution kernels.

| Method | HyperLU implementation | Reference |
| --- | --- | --- |
| Left-looking sparse LU and sparse reach | [Real factorization](hyperlu_factor_real.c), [complex factorization](hyperlu_factor_complex.c), [symbolic analysis](hyperlu_symbolic.c) | Gilbert and Peierls (1988), listed above |
| Approximate minimum degree and quotient graphs | [Ordering](hyperlu_order.c) | Amestoy, Davis, and Duff (1996), listed above |
| Column approximate minimum degree | [Ordering](hyperlu_order.c) | Davis, Gilbert, Larimore, and Ng (2004). A column approximate minimum degree ordering algorithm. *ACM TOMS*, 30(3), 353–376. [DOI](https://doi.org/10.1145/1024074.1024079) |
| Weighted matching for the diagonal | [Ordering](hyperlu_order.c) | Duff and Koster (2001). On algorithms for permuting large entries to the diagonal of a sparse matrix. *SIAM Journal on Matrix Analysis and Applications*, 22(4), 973–996. [DOI](https://doi.org/10.1137/S0895479899358443) |
| Block triangular form via strongly connected components | [Ordering](hyperlu_order.c) | Tarjan (1972). Depth-first search and linear graph algorithms. *SIAM Journal on Computing*, 1(2), 146–160. [DOI](https://doi.org/10.1137/0201010) |
| Elimination tree counts | [Ordering](hyperlu_order.c), [symbolic analysis](hyperlu_symbolic.c) | Gilbert, Ng, and Peyton (1994). An efficient algorithm to compute row and column counts for sparse Cholesky factorization. *SIAM Journal on Matrix Analysis and Applications*, 15(4), 1075–1091. [DOI](https://doi.org/10.1137/0615076) |
| Multilevel nested dissection and coarsening | [Nested dissection](hyperlu_nd.c) | Karypis and Kumar (1998). A fast and high quality multilevel scheme for partitioning irregular graphs. *SIAM Journal on Scientific Computing*, 20(1), 359–392. [DOI](https://doi.org/10.1137/S1064827595287997) |
| Multifrontal LU and Schur complement updates | [Real fronts](hyperlu_mf_real.c), [complex fronts](hyperlu_mf_complex.c), [Schur complement](hyperlu_schur.c) | Davis and Duff (1997), listed above |
