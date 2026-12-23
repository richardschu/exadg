/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2026 by the ExaDG authors
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program. If not, see <https://www.gnu.org/licenses/>.
 *  ______________________________________________________________________
 */

/*
 * Divergence-free level of the vertex patch multigrid method (2d,
 * quadrilaterals), Schwarz::DivergenceFreeLevel, on the active mesh and on a
 * multigrid level:
 * - number of stream function slots of each patch (free on the domain
 *   boundary, 4 x 4 cells): (2k-1)^2 for the patch not touching the boundary,
 *   (2k-1)^2 + 2k-1 for interior vertices next to one side, (2k-1)^2 + 4k-1
 *   next to a corner, k(2k-1) + k for boundary vertices next to a corner,
 *   k(2k-1) for the other boundary vertices, k^2 at corners,
 * - C^T is the transpose of C,
 * - the Galerkin operator C^T A C of the Stokes-type operator A (viscous
 *   term plus grad-div term) is symmetric,
 * - the DG grad-div operator G (Neumann boundaries, i.e., no penalty on the
 *   normal component) vanishes on C psi up to round-off on affine meshes:
 *   |G_P C psi| / |A_P C psi| for random psi, while the ratio is of order
 *   one for random discontinuous vectors. On non-affine meshes, C psi is
 *   only an interpolation of a divergence-free field, and the ratio is
 *   printed,
 * - the dense LU of C^T A C (Schwarz::ContinuousLevelDenseLU) sees all slots
 *   of each patch, including those of ghost cells, and solves:
 *   M (M^{-1} b) = b for M = C^T A C and random b,
 * - on affine meshes, the kernel of the dense patch matrix G_P of G has the
 *   dimension of the stream function space of the patch (number of slots),
 *   on all patches. With C G-orthogonal to everything (G C psi = 0, see
 *   above) and injective (C^T A C invertible), ker G_P = range C on each
 *   patch. A boundary with a penalty on the normal velocity only shrinks
 *   ker G_P, so range C contains ker G_P for every boundary condition.
 */

#include "vertex_patch_test_utilities.h"

#include <deal.II/lac/lapack_full_matrix.h>

#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_divergence_free_level.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_multigrid.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_solvers.h>

using namespace ExaDG;
using namespace ExaDG::VertexPatchTest;

typedef dealii::LinearAlgebra::distributed::BlockVector<double> BlockVectorType;

/*
 * Grad-div operator (gamma = 1) with Neumann boundaries only.
 */
template<int dim, typename Number>
std::shared_ptr<IncNS::GradDivOperator<dim, Number>>
create_grad_div_operator(Setup<dim, Number> const & setup)
{
  auto bc = std::make_shared<IncNS::BoundaryDescriptorU<dim>>();
  bc->neumann_bc.insert({0, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim)});
  bc->neumann_bc.insert({1, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim)});

  IncNS::GradDivOperatorData<dim> data;
  data.dof_index         = 0;
  data.quad_index        = 0;
  data.bc                = bc;
  data.kernel_data.gamma = 1.0;

  auto op = std::make_shared<IncNS::GradDivOperator<dim, Number>>();
  op->initialize(setup.matrix_free, setup.constraints, data);
  return op;
}

template<int dim>
void
test(MeshType const     mesh_type,
     unsigned int const n_refinements,
     unsigned int const degree,
     unsigned int const level = dealii::numbers::invalid_unsigned_int)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

  Setup<dim, double> setup(mesh_type, n_refinements, degree, dim, level);
  pcout << to_string(mesh_type) << ": " << setup.describe() << std::endl;

  auto const stokes   = create_grad_div_stokes_operator<dim, double>(setup, 1.0);
  auto const grad_div = create_grad_div_operator<dim, double>(setup);

  Schwarz::PatchLayout<dim, double> layout;
  layout.reinit(setup.matrix_free, stokes->get_dof_index(), Schwarz::PatchType::Vertex);

  unsigned int const n_copies = layout.n_copies;
  unsigned int const rank     = dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);

  auto const initialize_dg_vector = [&](BlockVectorType & vector) {
    vector.reinit(n_copies);
    for(unsigned int i = 0; i < n_copies; ++i)
      stokes->initialize_dof_vector(vector.block(i));
    vector.collect_sizes();
  };

  Schwarz::DivergenceFreeLevel<dim, double> df_level;
  df_level.reinit(layout, (*setup.fe)[0]);

  // slots per patch: number of patches with a given number of slots
  std::vector<double> counts;
  {
    BlockVectorType ones;
    df_level.initialize_dof_vector(ones);
    ones = 1.0;

    BlockVectorType const * x = &ones;
    df_level.get_space().dots(&x, &x, 1, counts);

    std::vector<double> histogram(100, 0.0);
    for(unsigned int p = 0; p < layout.patch_partitioner->locally_owned_size(); ++p)
      histogram[static_cast<unsigned int>(counts[p] + 0.5)] += 1.0;
    MPI_Allreduce(
      MPI_IN_PLACE, histogram.data(), histogram.size(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    pcout << "  slots " << ones.size() << ", patches with n slots:";
    for(unsigned int n = histogram.size(); n-- > 0;)
      if(histogram[n] > 0.0)
        pcout << " " << histogram[n] << " x " << n;
    pcout << std::endl;
  }

  BlockVectorType psi, y, result_level;
  df_level.initialize_dof_vector(psi);
  df_level.initialize_dof_vector(y);
  df_level.initialize_dof_vector(result_level);
  fill_random(psi.block(0), 5 * rank + 1);
  fill_random(y.block(0), 7 * rank + 2);

  BlockVectorType dg_src, dg_dst, dg_a, dg_g;
  initialize_dg_vector(dg_src);
  initialize_dg_vector(dg_dst);
  initialize_dg_vector(dg_a);
  initialize_dg_vector(dg_g);

  // <C^T x, y> = <x, C y>
  {
    for(unsigned int i = 0; i < n_copies; ++i)
      fill_random(dg_src.block(i), 31 * rank + i);

    result_level = 0.0;
    df_level.restrict_from_dg(result_level, dg_src);
    df_level.prolongate_to_dg(dg_dst, y);
    double const restrict_dot   = result_level * y;
    double const prolongate_dot = dg_src * dg_dst;

    pcout << "  C^T = transpose of C: "
          << check(std::abs(restrict_dot - prolongate_dot) / std::abs(restrict_dot), 1e-12)
          << std::endl;
  }

  Schwarz::ContinuousLevelMatrix<IncNS::MomentumOperator<dim, double>,
                                 Schwarz::DivergenceFreeLevel<dim, double>>
    matrix(*stokes, layout, df_level, initialize_dg_vector);

  // <C^T A C x, y> = <x, C^T A C y>
  {
    BlockVectorType matrix_psi, matrix_y;
    df_level.initialize_dof_vector(matrix_psi);
    df_level.initialize_dof_vector(matrix_y);
    matrix.vmult(matrix_psi, psi);
    matrix.vmult(matrix_y, y);
    double const a = matrix_psi * y;
    double const b = psi * matrix_y;

    pcout << "  C^T A C symmetric: " << check(std::abs(a - b) / std::abs(a), 1e-12) << std::endl;
  }

  std::vector<std::vector<dealii::types::global_dof_index>> const patch_slots =
    df_level.get_stream_level().compute_patch_slots();

  // dense LU of C^T A C
  {
    Schwarz::ContinuousLevelDenseLU<dim, double> solver;
    solver.reinit(df_level.get_stream_level());
    solver.update(matrix);

    // slots of each patch = slots of the patch in the patch space
    bool same_slots = (patch_slots.size() == layout.patch_partitioner->locally_owned_size());
    for(unsigned int p = 0; p < patch_slots.size() and same_slots; ++p)
      same_slots = (patch_slots[p].size() == static_cast<unsigned int>(counts[p] + 0.5));
    same_slots = layout.reduction.all(same_slots);

    pcout << "  dense LU: probes " << solver.get_n_probes()
          << ", slots of each patch incl. ghost cells: " << (same_slots ? "ok" : "no");

    BlockVectorType b, x, matrix_x;
    df_level.initialize_dof_vector(b);
    df_level.initialize_dof_vector(x);
    df_level.initialize_dof_vector(matrix_x);
    fill_random(b.block(0), 11 * rank + 3);

    solver.vmult(x, b);
    matrix.vmult(matrix_x, x);
    matrix_x -= b;

    pcout << ", M (M^-1 b) = b: " << check(matrix_x.l2_norm() / b.l2_norm(), 1e-12) << std::endl;
  }

  // |G_P C psi| / |A_P C psi|
  {
    df_level.prolongate_to_dg(dg_src, psi);
    stokes->apply_patch_operator(dg_a, dg_src, layout);
    grad_div->apply_patch_operator(dg_g, dg_src, layout);
    double const ratio = dg_g.linfty_norm() / dg_a.linfty_norm();

    pcout << "  |G_P C psi| / |A_P C psi|: ";
    if(mesh_type == MeshType::Deformed)
      pcout << std::scientific << std::setprecision(1) << ratio << std::defaultfloat
            << std::setprecision(6) << " (non-affine)";
    else
      pcout << check(ratio, 1e-12);
    pcout << std::endl;

    // the same for a random discontinuous vector, which is not in the kernel
    for(unsigned int i = 0; i < n_copies; ++i)
      fill_random(dg_src.block(i), 37 * rank + i);
    stokes->apply_patch_operator(dg_a, dg_src, layout);
    grad_div->apply_patch_operator(dg_g, dg_src, layout);
    double const ratio_random = dg_g.linfty_norm() / dg_a.linfty_norm();
    pcout << "  |G_P u| / |A_P u| for random u above 0.1: " << (ratio_random > 0.1 ? "ok" : "no")
          << std::endl;
  }

  // dim ker G_P = slots of the patch
  if(mesh_type != MeshType::Deformed)
  {
    Schwarz::PatchDoFs<dim, double> patch_dofs;
    patch_dofs.reinit(layout);
    std::vector<dealii::FullMatrix<double>> matrices;
    grad_div->compute_patch_matrices(patch_dofs.global_indices, matrices);

    bool same_dimension = (matrices.size() == patch_slots.size());
    for(unsigned int p = 0; p < matrices.size() and same_dimension; ++p)
    {
      dealii::LAPACKFullMatrix<double> matrix(matrices[p].m());
      matrix = matrices[p];
      matrix.compute_eigenvalues();

      double max_eigenvalue = 0.0;
      for(unsigned int i = 0; i < matrix.m(); ++i)
        max_eigenvalue = std::max(max_eigenvalue, std::abs(matrix.eigenvalue(i)));

      unsigned int n_kernel = 0;
      for(unsigned int i = 0; i < matrix.m(); ++i)
        if(std::abs(matrix.eigenvalue(i)) < 1e-9 * max_eigenvalue)
          ++n_kernel;

      same_dimension = (n_kernel == patch_slots[p].size());
    }
    same_dimension = layout.reduction.all(same_dimension);

    pcout << "  dim ker G_P = slots on each patch: " << (same_dimension ? "ok" : "no") << std::endl;
  }

  pcout << std::endl;
}

int
main(int argc, char * argv[])
{
  try
  {
    dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

    for(MeshType const mesh_type : {MeshType::Cartesian, MeshType::Sheared, MeshType::Deformed})
    {
      test<2>(mesh_type, 1, 2);
      test<2>(mesh_type, 1, 3);
    }
    test<2>(MeshType::Sheared, 1, 4);

    // multigrid level 1 (4 x 4 cells) of a mesh with 8 x 8 cells
    test<2>(MeshType::Sheared, 2, 3, 1);
  }
  catch(std::exception & exc)
  {
    std::cerr << std::endl
              << std::endl
              << "----------------------------------------------------" << std::endl;
    std::cerr << "Exception on processing: " << std::endl
              << exc.what() << std::endl
              << "Aborting!" << std::endl
              << "----------------------------------------------------" << std::endl;
    return 1;
  }
  catch(...)
  {
    std::cerr << std::endl
              << std::endl
              << "----------------------------------------------------" << std::endl;
    std::cerr << "Unknown exception!" << std::endl
              << "Aborting!" << std::endl
              << "----------------------------------------------------" << std::endl;
    return 1;
  }

  return 0;
}
