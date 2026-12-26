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
 * Compares the matrix-vector products of the Laplace operator with discontinuous
 * elements on the device (GPU, or CPU if deal.II is not compiled for a GPU) with the ones on the
 * CPU for random vectors on meshes with curved cells, hanging nodes, and all orientations of the
 * faces, and on simplices. The operator has Dirichlet and Neumann boundaries.
 */

// C/C++
#include <cmath>
#include <iostream>
#include <memory>
#include <random>

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/distributed/shared_tria.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_fe.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/fe/mapping_q_cache.h>
#include <deal.II/grid/grid_generator.h>

// ExaDG
#include <exadg/matrix_free/matrix_free_data.h>
#include <exadg/poisson/device/laplace_operator_device.h>

namespace ExaDG
{
namespace
{
// Two cells of which one is rotated, i.e. the meshes for all values of `orientation` cover all
// orientations of the faces, seen from both sides. In 2D, all faces have the standard orientation
// (refined meshes with other orientations are not supported by deal.II).
unsigned int constexpr n_orientations_2d = 1;
unsigned int constexpr n_orientations_3d = 16;

void
create_mesh(dealii::Triangulation<2> & triangulation, unsigned int const)
{
  dealii::GridGenerator::non_standard_orientation_mesh(triangulation, 0);
}

void
create_mesh(dealii::Triangulation<3> & triangulation, unsigned int const orientation)
{
  dealii::GridGenerator::non_standard_orientation_mesh(
    triangulation, orientation & 1, orientation & 2, orientation & 4, orientation & 8);
}

template<int dim, int n_components, typename Number>
bool
test(unsigned int const           degree,
     unsigned int const           orientation,
     bool const                   is_simplex,
     dealii::ConditionalOStream & pcout)
{
  static int constexpr rank = n_components == 1 ? 0 : 1;

  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorHost;

  MPI_Comm const mpi_comm = MPI_COMM_WORLD;

  // mesh, p4est does not accept all orientations
  dealii::parallel::shared::Triangulation<dim> triangulation(
    mpi_comm,
    dealii::Triangulation<dim>::none,
    true /* allow_artificial_cells */,
    dealii::parallel::shared::Triangulation<dim>::partition_zorder);
  if(is_simplex)
  {
    dealii::Triangulation<dim> hypercubes;
    create_mesh(hypercubes, orientation);
    dealii::GridGenerator::convert_hypercube_to_simplex_mesh(hypercubes, triangulation);
  }
  else
    create_mesh(triangulation, orientation);
  for(auto const & cell : triangulation.cell_iterators())
    for(unsigned int const f : cell->face_indices())
      if(cell->face(f)->at_boundary())
        cell->face(f)->set_boundary_id(cell->face(f)->center()[1] < 1.0e-10 ? 1 : 0);
  triangulation.refine_global(1);
  for(auto const & cell : triangulation.active_cell_iterators())
    if(not(is_simplex) and cell->center()[0] > 1.0 and cell->center()[1] > 0.5)
      cell->set_refine_flag();
  triangulation.execute_coarsening_and_refinement();

  std::shared_ptr<dealii::Mapping<dim>> mapping;
  if(is_simplex)
    mapping = std::make_shared<dealii::MappingFE<dim>>(dealii::FE_SimplexP<dim>(1));
  else
  {
    auto const mapping_cache = std::make_shared<dealii::MappingQCache<dim>>(2);
    mapping_cache->initialize(
      dealii::MappingQ1<dim>(),
      triangulation,
      [](auto const &, dealii::Point<dim> const & p) {
        dealii::Point<dim> displacement;
        for(unsigned int d = 0; d < dim; ++d)
          displacement[d] =
            0.04 * std::sin(2.0 * p[0] + 3.0 * p[1] + (dim == 3 ? p[dim - 1] : 0.0) + d);
        return displacement;
      },
      true);
    mapping = mapping_cache;
  }

  // discretization
  std::shared_ptr<dealii::FiniteElement<dim>> fe;
  if(is_simplex)
    fe = std::make_shared<dealii::FESystem<dim>>(dealii::FE_SimplexDGP<dim>(degree), n_components);
  else
    fe = std::make_shared<dealii::FESystem<dim>>(dealii::FE_DGQ<dim>(degree), n_components);
  dealii::DoFHandler<dim> dof_handler(triangulation);
  dof_handler.distribute_dofs(*fe);
  dealii::AffineConstraints<Number> constraints;
  constraints.close();

  MatrixFreeData<dim, Number> matrix_free_data;
  matrix_free_data.append_mapping_flags(
    Poisson::Operators::LaplaceKernel<dim, Number, n_components>::get_mapping_flags(true, true));
  matrix_free_data.insert_dof_handler(&dof_handler, "dof");
  matrix_free_data.insert_constraint(&constraints, "dof");
  if(is_simplex)
    matrix_free_data.insert_quadrature(dealii::QGaussSimplex<dim>(degree + 1), "quad");
  else
    matrix_free_data.insert_quadrature(dealii::QGauss<1>(degree + 1), "quad");

  dealii::MatrixFree<dim, Number> matrix_free;
  matrix_free.reinit(*mapping,
                     matrix_free_data.get_dof_handler_vector(),
                     matrix_free_data.get_constraint_vector(),
                     matrix_free_data.get_quadrature_vector(),
                     matrix_free_data.data);

  // operators
  auto const bc   = std::make_shared<Poisson::BoundaryDescriptor<rank, dim>>();
  auto const zero = std::make_shared<dealii::Functions::ZeroFunction<dim>>(n_components);
  bc->dirichlet_bc.emplace(0, zero);
  bc->neumann_bc.emplace(1, zero);

  Poisson::LaplaceOperatorData<rank, dim> data;
  data.dof_index  = 0;
  data.quad_index = 0;
  data.bc         = bc;

  Poisson::LaplaceOperator<dim, Number, n_components> laplace_operator;
  laplace_operator.initialize(matrix_free, constraints, data, false /* assemble_matrix */);

  auto const laplace_operator_device =
    Poisson::create_laplace_operator_device<dim, n_components, Number>(laplace_operator);

  // comparison
  VectorHost src, dst, dst_device;
  for(VectorHost * const vector : {&src, &dst, &dst_device})
    laplace_operator.initialize_dof_vector(*vector);

  std::mt19937 generator(dealii::Utilities::MPI::this_mpi_process(mpi_comm));
  std::uniform_real_distribution<Number> distribution(-1.0, 1.0);
  for(unsigned int i = 0; i < src.locally_owned_size(); ++i)
    src.local_element(i) = distribution(generator);

  laplace_operator.vmult(dst, src);

  Portable::VectorDevice<Number> src_portable, dst_portable;
  laplace_operator_device->initialize_dof_vector(src_portable);
  laplace_operator_device->initialize_dof_vector(dst_portable);
  laplace_operator_device->get_group_partitioner().copy_to_device(src_portable, src);
  laplace_operator_device->update_if_needed();
  laplace_operator_device->vmult(dst_portable, src_portable);
  laplace_operator_device->get_group_partitioner().copy_to_host(dst_device, dst_portable);

  double const norm = dst.l2_norm();
  dst_device -= dst;
  double const difference = dst_device.l2_norm() / norm;

  bool const success = norm > 0.0 and difference < (std::is_same_v<Number, double> ? 1e-12 : 1e-5);

  if(not(success) or std::getenv("VERBOSE") != nullptr)
    pcout << "    degree " << degree << ", mesh " << orientation << ": " << dof_handler.n_dofs()
          << " dofs, norm " << norm << ", difference " << difference << std::endl;

  return success;
}

template<int dim, int n_components, typename Number>
void
run(bool const is_simplex)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

  for(unsigned int degree = 1; degree <= (is_simplex ? 3 : 4); ++degree)
  {
    bool success = true;
    for(unsigned int i = 0; i < (dim == 2 ? n_orientations_2d : n_orientations_3d); ++i)
      success = test<dim, n_components, Number>(degree, i, is_simplex, pcout) and success;

    pcout << dim << "D, " << (is_simplex ? "simplices, " : "") << "degree " << degree << ", "
          << n_components << " component(s), "
          << (std::is_same_v<Number, double> ? "double" : "float") << ": "
          << (success ? "OK" : "FAILED") << std::endl;
  }
}
} // namespace
} // namespace ExaDG

int
main(int argc, char ** argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

  for(bool const is_simplex : {false, true})
  {
    ExaDG::run<2, 1, double>(is_simplex);
    ExaDG::run<2, 2, double>(is_simplex);
    ExaDG::run<2, 1, float>(is_simplex);
    ExaDG::run<3, 1, double>(is_simplex);
    ExaDG::run<3, 3, double>(is_simplex);
    ExaDG::run<3, 1, float>(is_simplex);
  }

  return 0;
}
