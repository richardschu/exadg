# Batched matrix-free kernels for GPUs

Headers from [dealii-X/portable-multigrid](https://github.com/dealii-X/portable-multigrid) by
Ivan Prusak, Enes Soydan, Martin Kronbichler and others (commit eaff58f, December 2026, folder
`include`), distributed under the Apache License 2.0, see `LICENSE`. See also: I. Prusak, E. Soydan,
I. Pribec, M. Kronbichler, Mixed-precision GPU algorithms for efficient turbulent flow simulations
with Raviart-Thomas finite elements, arXiv 2609.19828.

They are written with Kokkos only and provide the interface of `dealii::Portable::FEEvaluation`, but
process several cells per team. The authors contribute them to deal.II step by step. Once
deal.II contains the cell loop and `FEEvaluation` for batches of cells, this folder can be removed.

Only the general kernels are included (any quadrature, several components, hanging nodes, arbitrary
operations in the quadrature points), not the kernels written for the Laplace operator only.

Changes for ExaDG:
- include paths
- storage for one instead of five `DoFHandler`s (up to three times faster)
- the search for hanging nodes is skipped if a mesh has none
- ghost values are only exchanged if there are any
