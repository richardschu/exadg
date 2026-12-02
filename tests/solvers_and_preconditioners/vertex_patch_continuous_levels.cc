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
 * Continuous levels of the patch multigrid method (p-sequence Bisect):
 * - the diagonal of the Galerkin operator P^T A P computed from local
 *   quadratic forms equals e_i^T P^T A P e_i obtained by probing,
 * - the restrictions are the transposes of the prolongations, between the
 *   discontinuous patch space and each continuous level and between
 *   consecutive continuous levels.
 */

#include "vertex_patch_test_utilities.h"

#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_continuous_level.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_layout.h>

using namespace ExaDG;
using namespace ExaDG::VertexPatchTest;

typedef dealii::LinearAlgebra::distributed::Vector<double>      VectorType;
typedef dealii::LinearAlgebra::distributed::BlockVector<double> BlockVectorType;

template<int dim, typename Operator>
void
check_levels(Operator const &                   op,
             Setup<dim, double> const &         setup,
             std::string const &                name,
             dealii::ConditionalOStream const & pcout)
{
  pcout << "  " << name << std::endl;

  Schwarz::PatchLayout<dim, double> layout;
  layout.reinit(setup.matrix_free, op.get_dof_index(), Schwarz::PatchType::Vertex);

  unsigned int const n_copies = 1 << dim;
  unsigned int const rank     = dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);

  auto const initialize_dg_vector = [&](BlockVectorType & vector) {
    vector.reinit(n_copies);
    for(unsigned int i = 0; i < n_copies; ++i)
      op.initialize_dof_vector(vector.block(i));
    vector.collect_sizes();
  };

  // 1d support points of the discontinuous element and positions of the
  // component-wise lexicographic values within the cell
  dealii::FiniteElement<dim> const & fe           = *setup.fe;
  dealii::FiniteElement<dim> const & fe_base      = fe.base_element(0);
  unsigned int const                 degree       = fe_base.degree;
  unsigned int const                 n_components = fe.n_components();
  unsigned int const                 n_dg         = dealii::Utilities::pow(degree + 1, dim);

  std::vector<double> dg_points(degree + 1);
  for(unsigned int q = 0; q <= degree; ++q)
    dg_points[q] = fe_base.get_unit_support_points()[q][0];

  std::vector<unsigned int> dg_positions(n_components * n_dg);
  for(unsigned int j = 0; j < fe.n_dofs_per_cell(); ++j)
  {
    auto const [component, base_index]          = fe.system_to_component_index(j);
    dg_positions[component * n_dg + base_index] = j;
  }

  // degrees of the continuous levels (Bisect), coarse to fine
  std::vector<unsigned int> degrees;
  for(unsigned int p = degree;; p = std::max(p / 2, 1u))
  {
    degrees.push_back(p);
    if(p == 1)
      break;
  }
  std::reverse(degrees.begin(), degrees.end());

  std::vector<std::unique_ptr<Schwarz::ContinuousLevel<dim, double>>> levels;
  for(unsigned int const level_degree : degrees)
  {
    levels.push_back(std::make_unique<Schwarz::ContinuousLevel<dim, double>>());
    levels.back()->reinit(layout, level_degree, n_components, dg_points, dg_positions);
  }

  BlockVectorType dg_src, dg_dst;
  initialize_dg_vector(dg_src);
  initialize_dg_vector(dg_dst);

  for(unsigned int l = 0; l < levels.size(); ++l)
  {
    auto const & level = *levels[l];

    BlockVectorType diagonal_level, probe_level, result_level;
    level.compute_diagonal(op, diagonal_level);
    level.initialize_dof_vector(probe_level);
    level.initialize_dof_vector(result_level);
    VectorType const & diagonal = diagonal_level.block(0);
    VectorType &       probe    = probe_level.block(0);
    VectorType &       result   = result_level.block(0);

    // diagonal by probing: e_i^T P^T A P e_i
    double max_error = 0.0;
    for(dealii::types::global_dof_index i = 0; i < probe.size(); ++i)
    {
      probe = 0.0;
      if(probe.in_local_range(i))
        probe(i) = 1.0;

      dg_src = 0.0;
      level.prolongate_to_dg(dg_src, probe_level);
      op.apply_patch_operator(dg_dst, dg_src, layout);
      result = 0.0;
      level.restrict_from_dg(result_level, dg_dst);

      if(result.in_local_range(i))
        max_error = std::max(max_error, std::abs(result(i) - diagonal(i)));
    }
    max_error = dealii::Utilities::MPI::max(max_error, MPI_COMM_WORLD);

    // <P^T x, y> = <x, P y> between the discontinuous space and the level
    for(unsigned int i = 0; i < n_copies; ++i)
      fill_random(dg_src.block(i), 31 * rank + i);
    BlockVectorType y_level;
    level.initialize_dof_vector(y_level);
    VectorType & y = y_level.block(0);
    fill_random(y, 7 * rank + 1);

    result = 0.0;
    level.restrict_from_dg(result_level, dg_src);
    dg_dst = 0.0;
    level.prolongate_to_dg(dg_dst, y_level);
    double const restrict_dot   = result * y;
    double const prolongate_dot = dg_src * dg_dst;

    pcout << "    level degree " << level.get_degree() << ": slots " << std::setw(5) << probe.size()
          << ", diagonal " << check(max_error / diagonal.linfty_norm(), 1e-12)
          << ", transfer to discontinuous "
          << check(std::abs(restrict_dot - prolongate_dot) / std::abs(restrict_dot), 1e-12);

    // <R x_f, y_c> = <x_f, P y_c> between this level and the next coarser
    if(l > 0)
    {
      auto const & coarse = *levels[l - 1];

      BlockVectorType x_fine, y_coarse, restricted, prolongated;
      level.initialize_dof_vector(x_fine);
      level.initialize_dof_vector(prolongated);
      coarse.initialize_dof_vector(y_coarse);
      coarse.initialize_dof_vector(restricted);
      fill_random(x_fine.block(0), 11 * rank + 2);
      fill_random(y_coarse.block(0), 13 * rank + 3);

      level.restrict_and_add_to(coarse, restricted, x_fine);
      level.prolongate_and_add_from(coarse, prolongated, y_coarse);
      double const a = restricted * y_coarse;
      double const b = x_fine * prolongated;

      pcout << ", transfer to degree " << coarse.get_degree() << " "
            << check(std::abs(a - b) / std::abs(a), 1e-12);
    }
    pcout << std::endl;
  }
}

template<int dim, int n_components>
void
test(MeshType const mesh_type, unsigned int const n_refinements, unsigned int const degree)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

  Setup<dim, double> setup(mesh_type, n_refinements, degree, n_components);
  pcout << to_string(mesh_type) << ": " << setup.describe() << std::endl;

  check_levels<dim>(*create_laplace_operator<dim, double, n_components>(setup),
                    setup,
                    "Laplace",
                    pcout);

  if constexpr(n_components == 1)
    check_levels<dim>(*create_convection_diffusion_operator<dim, double>(setup),
                      setup,
                      "ConvectionDiffusion",
                      pcout);

  pcout << std::endl;
}

int
main(int argc, char * argv[])
{
  try
  {
    dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

    test<2, 1>(MeshType::Deformed, 1, 4);
    test<2, 2>(MeshType::Deformed, 1, 4);
    test<2, 1>(MeshType::Cartesian, 1, 3);
    test<2, 1>(MeshType::NonStandardOrientation, 0, 3);

    test<3, 1>(MeshType::Cartesian, 0, 3);
    test<3, 3>(MeshType::Deformed, 0, 2);
    test<3, 1>(MeshType::NonStandardOrientation, 1, 2);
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
