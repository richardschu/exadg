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
 * Coloring of the vertex patches (Schwarz::PatchColoring):
 * - patches of the same color are not coupled by the operator. Discontinuous
 *   elements: for vectors with values on the patches of one color, the
 *   operator is equal to the patch operator on these patches. Continuous
 *   elements: no cell contains degrees of freedom of two patches of the same
 *   color,
 * - downwind colors increase in the direction of the velocity,
 * - the colors do not depend on the partitioning: the checksum of the colors
 *   is the same for all numbers of processes.
 */

#include "vertex_patch_test_utilities.h"

#include <deal.II/dofs/dof_tools.h>

#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_coloring.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_layout.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_solvers.h>

using namespace ExaDG;
using namespace ExaDG::VertexPatchTest;

typedef dealii::LinearAlgebra::distributed::Vector<double>      VectorType;
typedef dealii::LinearAlgebra::distributed::BlockVector<double> BlockVectorType;

std::string
check_coupling(double const error)
{
  return error < 1e-12 ? "ok" : "COUPLED";
}

/*
 * Maximum difference between the operator and the patch operator on the
 * patches of one color, relative to the largest value, over all colors.
 */
template<int dim, typename Operator>
double
coupling_dg(Operator const &                          op,
            Schwarz::PatchLayout<dim, double> const & layout,
            Schwarz::PatchColoring<dim> const &       coloring)
{
  unsigned int const n_copies = layout.n_copies;

  VectorType x, y;
  op.initialize_dof_vector(x);
  op.initialize_dof_vector(y);

  BlockVectorType random(n_copies), src(n_copies), dst(n_copies);
  for(auto * vector : {&random, &src, &dst})
  {
    for(unsigned int i = 0; i < n_copies; ++i)
      op.initialize_dof_vector(vector->block(i));
    vector->collect_sizes();
  }
  for(unsigned int i = 0; i < n_copies; ++i)
    fill_random(random.block(i), 17 * dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) + i);

  // calls function(copy, local index) for the copies that belong to patches
  // of a color
  auto const for_each_entry = [&](unsigned int const color, auto const & function) {
    for(unsigned int cell = 0; cell < layout.n_cells; ++cell)
      if(layout.is_cell_valid(cell))
        for(unsigned int i = 0; i < n_copies; ++i)
          if(coloring.get_colors()[layout.cell_patch[cell * n_copies + i]] == color)
            for(unsigned int j = 0; j < layout.dofs_per_cell; ++j)
              function(i, layout.cell_dof_start[cell] + j);
  };

  double max_error = 0.0, max_value = 0.0;
  for(unsigned int color = 0; color < coloring.get_n_colors(); ++color)
  {
    src = 0.0;
    x   = 0.0;
    for_each_entry(color, [&](unsigned int const i, unsigned int const j) {
      src.block(i).local_element(j) = random.block(i).local_element(j);
      x.local_element(j) += random.block(i).local_element(j);
    });

    op.vmult(y, x);
    op.apply_patch_operator(dst, src, layout);

    for_each_entry(color, [&](unsigned int const i, unsigned int const j) {
      max_error = std::max(max_error, std::abs(dst.block(i).local_element(j) - y.local_element(j)));
      max_value = std::max(max_value, std::abs(y.local_element(j)));
    });
  }

  return dealii::Utilities::MPI::max(max_error, MPI_COMM_WORLD) /
         dealii::Utilities::MPI::max(max_value, MPI_COMM_WORLD);
}

/*
 * Number of (cell, pair of distinct patches in the 2-face-hop clique of the
 * cell) pairs that share a color.
 */
template<int dim>
double
coupling_dg_2hop(Schwarz::PatchLayout<dim, double> const & layout,
                 Schwarz::PatchColoring<dim> const &       coloring)
{
  typedef dealii::types::global_dof_index PatchIndex;
  unsigned int const                      n_copies = layout.n_copies;

  auto const get_cell_patches = [&](auto const & cell, std::vector<PatchIndex> & patches) {
    patches.resize(n_copies);
    if(layout.on_level)
      cell->get_mg_dof_indices(patches);
    else
      cell->get_dof_indices(patches);
  };

  std::vector<std::vector<PatchIndex>> cliques;
  std::vector<PatchIndex>              patches;

  auto const collect_cell = [&](auto const & cell) {
    std::vector<PatchIndex> clique;
    get_cell_patches(cell, patches);
    clique.insert(clique.end(), patches.begin(), patches.end());

    for(unsigned int const f : cell->face_indices())
    {
      if(not cell->at_boundary(f))
      {
        get_cell_patches(cell->neighbor(f), patches);
        clique.insert(clique.end(), patches.begin(), patches.end());
      }
    }

    std::sort(clique.begin(), clique.end());
    clique.erase(std::unique(clique.begin(), clique.end()), clique.end());
    cliques.push_back(std::move(clique));
  };

  if(layout.on_level)
  {
    for(auto const & cell : layout.dof_handler_patches.mg_cell_iterators_on_level(layout.level))
      if(cell->is_locally_owned_on_level())
        collect_cell(cell);
  }
  else
  {
    for(auto const & cell : layout.dof_handler_patches.active_cell_iterators())
      if(cell->is_locally_owned())
        collect_cell(cell);
  }

  dealii::IndexSet const & owned = layout.patch_partitioner->locally_owned_range();
  dealii::IndexSet         ghosts(owned.size());
  for(auto const & clique : cliques)
    ghosts.add_indices(clique.begin(), clique.end());
  ghosts.subtract_set(owned);

  VectorType color_vec(owned, ghosts, MPI_COMM_WORLD);
  for(unsigned int p = 0; p < owned.n_elements(); ++p)
    color_vec.local_element(p) = double(coloring.get_colors()[p]);
  color_vec.update_ghost_values();

  unsigned int n_errors = 0;
  for(auto const & clique : cliques)
    for(unsigned int i = 0; i < clique.size(); ++i)
      for(unsigned int j = i + 1; j < clique.size(); ++j)
        if(color_vec(clique[i]) == color_vec(clique[j]))
          ++n_errors;

  return dealii::Utilities::MPI::sum(n_errors, MPI_COMM_WORLD);
}

/*
 * Number of (cell, color) pairs for which the cell contains degrees of
 * freedom of more than one patch of the color.
 */
template<int dim>
double
coupling_continuous(Schwarz::PatchLayout<dim, double> const & layout,
                    Schwarz::PatchColoring<dim> const &       coloring)
{
  dealii::DoFHandler<dim> const & dof_handler =
    layout.get_matrix_free().get_dof_handler(layout.get_dof_index());

  Schwarz::PatchDoFs<dim, double> patch_dofs;
  patch_dofs.reinit(layout);

  // number of patches and sum of the patch numbers of each degree of freedom
  VectorType count(patch_dofs.partitioner), patch_number(patch_dofs.partitioner);

  VectorType count_relevant(dof_handler.locally_owned_dofs(),
                            dealii::DoFTools::extract_locally_relevant_dofs(dof_handler),
                            MPI_COMM_WORLD);
  VectorType patch_number_relevant(count_relevant.get_partitioner());

  unsigned int n_errors = 0;
  for(unsigned int color = 0; color < coloring.get_n_colors(); ++color)
  {
    count        = 0.0;
    patch_number = 0.0;
    for(unsigned int p = 0; p < patch_dofs.local_indices.size(); ++p)
    {
      if(coloring.get_colors()[p] == color)
      {
        for(unsigned int const i : patch_dofs.local_indices[p])
        {
          count.local_element(i) += 1.0;
          patch_number.local_element(i) += layout.patch_partitioner->local_to_global(p) + 1.0;
        }
      }
    }
    count.compress(dealii::VectorOperation::add);
    patch_number.compress(dealii::VectorOperation::add);

    count_relevant.copy_locally_owned_data_from(count);
    count_relevant.update_ghost_values();
    patch_number_relevant.copy_locally_owned_data_from(patch_number);
    patch_number_relevant.update_ghost_values();

    std::vector<dealii::types::global_dof_index> dofs(dof_handler.get_fe().n_dofs_per_cell());
    for(auto const & cell : dof_handler.active_cell_iterators())
    {
      if(cell->is_locally_owned())
      {
        cell->get_dof_indices(dofs);
        double patch     = 0.0;
        bool   is_shared = false;
        for(auto const i : dofs)
        {
          if(count_relevant(i) == 0.0)
            continue;
          if(count_relevant(i) > 1.0 or (patch > 0.0 and patch_number_relevant(i) != patch))
            is_shared = true;
          patch = patch_number_relevant(i);
        }
        if(is_shared)
          ++n_errors;
      }
    }
    count_relevant.zero_out_ghost_values();
    patch_number_relevant.zero_out_ghost_values();
  }

  return dealii::Utilities::MPI::sum(n_errors, MPI_COMM_WORLD);
}

/*
 * Sum over the vertices of all cells of the color times a number that
 * depends on the cell id and the vertex only.
 */
template<int dim>
unsigned int
checksum(Schwarz::PatchLayout<dim, double> const & layout,
         Schwarz::PatchColoring<dim> const &       coloring)
{
  unsigned long long sum = 0;
  for(unsigned int cell = 0; cell < layout.n_cells; ++cell)
  {
    if(layout.is_cell_valid(cell))
    {
      typename dealii::Triangulation<dim>::cell_iterator const cell_it(
        &layout.dof_handler_patches.get_triangulation(),
        layout.cell_level_index[cell].first,
        layout.cell_level_index[cell].second);

      unsigned long long number = 0;
      for(char const c : cell_it->id().to_string())
        number = (131 * number + c) % 1000003;

      for(unsigned int i = 0; i < layout.n_copies; ++i)
        sum += (number * (i + 1) % 10007) *
               (coloring.get_colors()[layout.cell_patch[cell * layout.n_copies + i]] + 1);
    }
  }
  return dealii::Utilities::MPI::sum(sum, MPI_COMM_WORLD) % 1000000;
}

/*
 * Whether the colors of the vertices of each cell increase in the direction
 * of a constant velocity.
 */
template<int dim>
bool
is_downwind(Schwarz::PatchLayout<dim, double> const & layout,
            Schwarz::PatchColoring<dim> const &       coloring,
            dealii::Tensor<1, dim> const &            velocity)
{
  bool ok = true;
  for(unsigned int cell = 0; cell < layout.n_cells; ++cell)
  {
    if(layout.is_cell_valid(cell))
    {
      typename dealii::Triangulation<dim>::cell_iterator const cell_it(
        &layout.dof_handler_patches.get_triangulation(),
        layout.cell_level_index[cell].first,
        layout.cell_level_index[cell].second);

      for(unsigned int i = 0; i < layout.n_copies; ++i)
        for(unsigned int j = 0; j < layout.n_copies; ++j)
          if((cell_it->vertex(i) - cell_it->vertex(j)) * velocity > 1e-8 and
             coloring.get_colors()[layout.cell_patch[cell * layout.n_copies + i]] <=
               coloring.get_colors()[layout.cell_patch[cell * layout.n_copies + j]])
            ok = false;
    }
  }
  return dealii::Utilities::MPI::min(ok ? 1 : 0, MPI_COMM_WORLD) == 1;
}

template<int dim, typename Coupling>
void
check_colorings(Schwarz::PatchLayout<dim, double> const & layout,
                Coupling const &                          coupling,
                dealii::ConditionalOStream const &        pcout,
                unsigned int const                        conflict_hops = 1)
{
  Schwarz::PatchColoring<dim> coloring;
  coloring.reinit(layout, conflict_hops);

  auto const print = [&](std::string const & name) {
    unsigned int const sum   = checksum(layout, coloring);
    double const       error = coupling(coloring);
    pcout << "  " << std::left << std::setw(18) << name << std::right << "colors " << std::setw(3)
          << coloring.get_n_colors() << ", checksum " << std::setw(6) << sum << ", "
          << check_coupling(error);
  };

  coloring.compute_colors();
  print("No direction");
  pcout << std::endl;

  std::vector<dealii::Tensor<1, dim>> const vertices = coloring.get_vertices();
  std::vector<dealii::Tensor<1, dim>>       velocity(vertices.size());

  // zero velocity: the same colors as without direction
  coloring.compute_downwind_colors(velocity);
  print("Zero velocity");
  pcout << std::endl;

  for(bool const aligned : {true, false})
  {
    dealii::Tensor<1, dim> constant_velocity;
    for(unsigned int d = 0; d < dim; ++d)
      constant_velocity[d] = aligned ? (d == 0 ? 1.0 : 0.0) : 2.0 / (d + 1.0);
    std::fill(velocity.begin(), velocity.end(), constant_velocity);

    coloring.compute_downwind_colors(velocity);
    print(aligned ? "Velocity e_x" : "Oblique velocity");
    pcout << ", downwind " << (is_downwind(layout, coloring, constant_velocity) ? "ok" : "FAILED")
          << ", violated " << coloring.n_violated_conflicts() << std::endl;
  }

  // closed streamlines
  for(unsigned int p = 0; p < vertices.size(); ++p)
  {
    velocity[p]    = dealii::Tensor<1, dim>();
    velocity[p][0] = -vertices[p][1] - 0.05;
    velocity[p][1] = vertices[p][0] + 0.02;
  }
  coloring.compute_downwind_colors(velocity);
  print("Rotation");
  pcout << ", violated " << coloring.n_violated_conflicts() << std::endl;
}

template<int dim>
void
test(MeshType const     mesh_type,
     unsigned int const n_refinements,
     ElementType const  element_type = ElementType::Hypercube,
     unsigned int const level        = dealii::numbers::invalid_unsigned_int)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

  unsigned int const degree = 2;

  Setup<dim, double> setup(mesh_type, n_refinements, degree, 1, level, false, element_type);
  pcout << to_string(mesh_type) << ": " << setup.describe() << std::endl;

  {
    auto const op = create_convection_diffusion_operator<dim, double>(setup);

    Schwarz::PatchLayout<dim, double> layout;
    layout.reinit(setup.matrix_free, op->get_dof_index(), Schwarz::PatchType::Vertex);

    pcout << " discontinuous" << std::endl;
    check_colorings<dim>(
      layout,
      [&](auto const & coloring) { return coupling_dg<dim>(*op, layout, coloring); },
      pcout);

    pcout << " discontinuous (2-hop)" << std::endl;
    check_colorings<dim>(
      layout,
      [&](auto const & coloring) { return coupling_dg_2hop<dim>(layout, coloring); },
      pcout,
      2);
  }

  if(level == dealii::numbers::invalid_unsigned_int)
  {
    auto const              fe = create_finite_element<dim>(element_type, false, 1, degree);
    dealii::DoFHandler<dim> dof_handler(setup.tria);
    distribute_dofs(dof_handler, *fe);

    dealii::MatrixFree<dim, double> matrix_free;
    matrix_free.reinit(*setup.mapping,
                       dof_handler,
                       setup.constraints,
                       *create_quadrature<dim>(element_type, degree + 1),
                       typename dealii::MatrixFree<dim, double>::AdditionalData());

    Schwarz::PatchLayout<dim, double> layout;
    layout.reinit(matrix_free, 0, Schwarz::PatchType::Vertex);

    pcout << " continuous" << std::endl;
    check_colorings<dim>(
      layout,
      [&](auto const & coloring) { return coupling_continuous<dim>(layout, coloring); },
      pcout);
  }

  pcout << std::endl;
}

int
main(int argc, char * argv[])
{
  try
  {
    dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

    test<2>(MeshType::Cartesian, 3);
    test<2>(MeshType::Sheared, 2);
    test<2>(MeshType::Deformed, 3);
    test<2>(MeshType::NonStandardOrientation, 0);
    test<3>(MeshType::NonStandardOrientation, 1);
    test<2>(MeshType::Cartesian, 3, ElementType::Hypercube, 2);

    test<3>(MeshType::Cartesian, 1);
    test<3>(MeshType::Deformed, 1);

    test<2>(MeshType::Deformed, 2, ElementType::Simplex);
    test<3>(MeshType::Cartesian, 0, ElementType::Simplex);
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
