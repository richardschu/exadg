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
 * Verify vector deserialization onto an incrementally refined 3D distributed
 * triangulation with a multigrid hierarchy when local cell traversal order
 * differs from a one-step deserialized checkpoint triangulation.
 */

// C/C++
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

// deal.II
#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/distributed/tria.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/numerics/vector_tools.h>

// ExaDG
#include <exadg/structure/spatial_discretization/operator.h>
#include <exadg/time_integration/restart.h>

namespace ExaDG
{
namespace
{
constexpr int dim = 3;
using Number      = double;
using VectorType  = dealii::LinearAlgebra::distributed::Vector<Number>;

class VectorPolynomial : public dealii::Function<dim>
{
public:
  VectorPolynomial() : dealii::Function<dim>(dim)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const c) const override
  {
    if(c == 0)
      return 1.0 + 2.0 * p[0] - 0.5 * p[1] * p[2] + p[0] * p[0];
    if(c == 1)
      return -0.75 + p[1] + 1.5 * p[0] * p[2] - 0.25 * p[1] * p[1];
    return 0.5 - 1.25 * p[2] + p[0] * p[1] + 0.75 * p[2] * p[2];
  }
};

class ScalarPolynomial : public dealii::Function<dim>
{
public:
  ScalarPolynomial() : dealii::Function<dim>(1)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const) const override
  {
    return 0.25 + 1.5 * p[0] - 0.75 * p[1] + 2.25 * p[2];
  }
};

std::shared_ptr<dealii::parallel::distributed::Triangulation<dim>>
create_multigrid_triangulation(MPI_Comm const & mpi_comm)
{
  auto tria = std::make_shared<dealii::parallel::distributed::Triangulation<dim>>(
    mpi_comm,
    dealii::Triangulation<dim>::limit_level_difference_at_vertices,
    dealii::parallel::distributed::Triangulation<dim>::construct_multigrid_hierarchy);

  std::vector<unsigned int> const repetitions{6, 2, 1};
  dealii::GridGenerator::subdivided_hyper_rectangle(*tria,
                                                    repetitions,
                                                    dealii::Point<dim>(0.0, 0.0, 0.0),
                                                    dealii::Point<dim>(6.0, 2.0, 1.0));

  // Refine the right half to level 2 first, then bring the remaining cells to
  // uniform level 2 so that local level-1/level-2 cell creation order differs
  // from one-step deserialization.
  for(unsigned int step = 0; step < 2; ++step)
  {
    for(auto const & cell : tria->active_cell_iterators())
      if(cell->is_locally_owned() and cell->center()[0] > 3.0)
        cell->set_refine_flag();
    tria->execute_coarsening_and_refinement();
  }

  for(unsigned int step = 0; step < 2; ++step)
  {
    for(auto const & cell : tria->active_cell_iterators())
      if(cell->is_locally_owned() and cell->level() < 2)
        cell->set_refine_flag();
    tria->execute_coarsening_and_refinement();
  }

  return tria;
}

void
run_test(MPI_Comm const & mpi_comm)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);

  RestartData restart_cg;
  restart_cg.directory                      = "./output_restart_cell_order/";
  restart_cg.directory_coarse_triangulation = restart_cg.directory;
  restart_cg.filename                       = "cg_checkpoint";
  restart_cg.n_snapshots_keep               = 1;
  restart_cg.discretization_identical       = true;
  restart_cg.consider_mapping_write         = false;

  RestartData restart_dg = restart_cg;
  restart_dg.filename    = "dg_checkpoint";

  create_directories(restart_cg.directory, mpi_comm);

  unsigned int constexpr degree_cg = 2;
  unsigned int constexpr degree_dg = 1;

  // Serialize continuous and discontinuous fields from an incrementally refined
  // distributed triangulation with multigrid hierarchy.
  {
    auto tria_write = create_multigrid_triangulation(mpi_comm);

    dealii::FESystem<dim>   fe_cg(dealii::FE_Q<dim>(degree_cg), dim);
    dealii::DoFHandler<dim> dof_cg(*tria_write);
    dof_cg.distribute_dofs(fe_cg);

    VectorType vec_cg(dof_cg.locally_owned_dofs(),
                      dealii::DoFTools::extract_locally_relevant_dofs(dof_cg),
                      mpi_comm);
    dealii::VectorTools::interpolate(dof_cg, VectorPolynomial(), vec_cg);

    DeserializationParameters params_cg;
    params_cg.degree                 = degree_cg;
    params_cg.mapping_degree         = 1;
    params_cg.consider_mapping_write = false;
    params_cg.triangulation_type     = TriangulationType::Distributed;
    params_cg.n_vectors_u            = 1;
    params_cg.n_vectors_p            = 0;
    write_deserialization_parameters(mpi_comm, restart_cg, params_cg);

    std::vector<dealii::DoFHandler<dim> const *> dof_handlers_cg{&dof_cg};
    std::vector<std::vector<VectorType const *>> vecs_cg{{&vec_cg}};
    store_vectors_in_triangulation_and_serialize(restart_cg, dof_handlers_cg, vecs_cg);
    save_coarse_triangulation_from_level_0<dim>(restart_cg, *tria_write);

    dealii::FE_DGQ<dim>     fe_dg(degree_dg);
    dealii::DoFHandler<dim> dof_dg(*tria_write);
    dof_dg.distribute_dofs(fe_dg);

    VectorType vec_dg(dof_dg.locally_owned_dofs(),
                      dealii::DoFTools::extract_locally_relevant_dofs(dof_dg),
                      mpi_comm);
    dealii::VectorTools::interpolate(dof_dg, ScalarPolynomial(), vec_dg);

    std::vector<dealii::DoFHandler<dim> const *> dof_handlers_dg{&dof_dg};
    std::vector<std::vector<VectorType const *>> vecs_dg{{&vec_dg}};
    store_vectors_in_triangulation_and_serialize(restart_dg, dof_handlers_dg, vecs_dg);
    save_coarse_triangulation_from_level_0<dim>(restart_dg, *tria_write);
  }

  // Deserialize onto a fresh multigrid triangulation and compare against exact
  // interpolation on both owned and ghost degrees of freedom.
  {
    auto tria_target = create_multigrid_triangulation(mpi_comm);

    auto tria_checkpoint =
      deserialize_triangulation<dim>(restart_dg, TriangulationType::Distributed, mpi_comm);

    std::vector<typename dealii::CellId::binary_type> target_ids, checkpoint_ids;
    for(auto const & cell : tria_target->active_cell_iterators())
      if(cell->is_locally_owned())
        target_ids.push_back(cell->id().template to_binary<dim>());
    for(auto const & cell : tria_checkpoint->active_cell_iterators())
      if(cell->is_locally_owned())
        checkpoint_ids.push_back(cell->id().template to_binary<dim>());

    bool const local_order_differs = (target_ids != checkpoint_ids);
    bool const any_order_differs =
      dealii::Utilities::MPI::logical_or(local_order_differs, mpi_comm);
    AssertThrow(any_order_differs,
                dealii::ExcMessage("Test setup did not trigger distinct local cell ordering."));
    pcout << "Local active-cell traversal order differs on >= 1 rank: "
          << (any_order_differs ? "true" : "false") << std::endl;

    // 1. Structure::Operator::read_vectors (continuous FE_Q^dim)
    dealii::FESystem<dim>   fe_cg(dealii::FE_Q<dim>(degree_cg), dim);
    dealii::DoFHandler<dim> dof_cg(*tria_target);
    dof_cg.distribute_dofs(fe_cg);
    dealii::IndexSet const relevant_cg = dealii::DoFTools::extract_locally_relevant_dofs(dof_cg);

    VectorType read_cg(dof_cg.locally_owned_dofs(), relevant_cg, mpi_comm);
    VectorType exact_cg(read_cg);
    dealii::VectorTools::interpolate(dof_cg, VectorPolynomial(), exact_cg);
    exact_cg.update_ghost_values();

    Structure::Parameters struct_param;
    struct_param.degree                  = degree_cg;
    struct_param.grid.element_type       = ElementType::Hypercube;
    struct_param.grid.triangulation_type = TriangulationType::Distributed;

    std::vector<VectorType *> read_cg_ptrs{&read_cg};
    Structure::Operator<dim, Number>::read_vectors(
      struct_param, restart_cg, dof_cg, read_cg_ptrs, mpi_comm);
    read_cg.update_ghost_values();

    double max_cg_diff = 0.0;
    for(auto const idx : relevant_cg)
      max_cg_diff = std::max(max_cg_diff, std::abs(read_cg(idx) - exact_cg(idx)));
    max_cg_diff = dealii::Utilities::MPI::max(max_cg_diff, mpi_comm);
    AssertThrow(max_cg_diff < 1.e-13,
                dealii::ExcMessage("Continuous vector mismatch after read_vectors: " +
                                   std::to_string(max_cg_diff)));
    pcout << "Continuous FE_Q vector deserialization exact: OK" << std::endl;

    // 2. copy_vectors_by_cell_id (discontinuous FE_DGQ)
    dealii::FE_DGQ<dim>     fe_dg(degree_dg);
    dealii::DoFHandler<dim> checkpoint_dof_dg(*tria_checkpoint);
    checkpoint_dof_dg.distribute_dofs(fe_dg);

    VectorType checkpoint_dg(checkpoint_dof_dg.locally_owned_dofs(), mpi_comm);
    std::vector<dealii::DoFHandler<dim> const *> checkpoint_dofs_dg{&checkpoint_dof_dg};
    std::vector<std::vector<VectorType *>>       checkpoint_vecs_dg{{&checkpoint_dg}};
    load_vectors(checkpoint_vecs_dg, checkpoint_dofs_dg);

    dealii::DoFHandler<dim> dof_dg(*tria_target);
    dof_dg.distribute_dofs(fe_dg);
    dealii::IndexSet const relevant_dg = dealii::DoFTools::extract_locally_relevant_dofs(dof_dg);

    VectorType read_dg(dof_dg.locally_owned_dofs(), relevant_dg, mpi_comm);
    read_dg.update_ghost_values();
    std::vector<VectorType *> read_dg_ptrs{&read_dg};
    copy_vectors_by_cell_id(checkpoint_dof_dg, checkpoint_vecs_dg[0], dof_dg, read_dg_ptrs);
    AssertThrow(read_dg.has_ghost_elements(),
                dealii::ExcMessage("Ghost state of target vector was not preserved."));

    VectorType exact_dg(dof_dg.locally_owned_dofs(), relevant_dg, mpi_comm);
    dealii::VectorTools::interpolate(dof_dg, ScalarPolynomial(), exact_dg);
    exact_dg.update_ghost_values();

    double max_dg_diff = 0.0;
    for(auto const idx : relevant_dg)
      max_dg_diff = std::max(max_dg_diff, std::abs(read_dg(idx) - exact_dg(idx)));
    max_dg_diff = dealii::Utilities::MPI::max(max_dg_diff, mpi_comm);
    AssertThrow(max_dg_diff < 1.e-13,
                dealii::ExcMessage("Discontinuous vector mismatch after copy_vectors_by_cell_id: " +
                                   std::to_string(max_dg_diff)));
    pcout << "Discontinuous FE_DGQ vector deserialization exact: OK" << std::endl;
  }
}
} // namespace
} // namespace ExaDG

int
main(int argc, char ** argv)
{
  try
  {
    dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
    ExaDG::run_test(MPI_COMM_WORLD);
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
