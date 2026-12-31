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

// deal.II
#include <deal.II/base/exceptions.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe.h>
#include <deal.II/fe/fe_tools.h>
#include <deal.II/lac/full_matrix.h>

// ExaDG
#include <exadg/matrix_free/portable/general_operator.h>
#include <exadg/matrix_free/portable/vector.h>
#include <exadg/solvers_and_preconditioners/portable/polynomial_transfer.h>

// C/C++
#include <vector>

namespace ExaDG
{
namespace Portable
{
template<int dim, typename Number>
void
PolynomialTransfer<dim, Number>::reinit(
  dealii::DoFHandler<dim> const &           dof_handler_fine,
  dealii::DoFHandler<dim> const &           dof_handler_coarse,
  dealii::AffineConstraints<Number> const & constraints_fine,
  dealii::AffineConstraints<Number> const & constraints_coarse,
  GroupPartitioner const &                  partitioner_fine,
  GroupPartitioner const &                  partitioner_coarse)
{
  AssertThrow(&dof_handler_fine.get_triangulation() == &dof_handler_coarse.get_triangulation(),
              dealii::ExcMessage("The transfer needs the same mesh on both levels."));

  // The components of H(div) elements are coupled, i.e. all unknowns of a cell are treated as one
  // component.
  bool const is_vector_valued = has_vector_valued_shape_functions(dof_handler_fine.get_fe(0));
  n_components = is_vector_valued ? 1 : dof_handler_fine.get_fe_collection().n_components();

  RankGroup const & ranks = partitioner_fine.get_group();

  // One group of cells for each finite element (e.g. for different types of cells). The groups are
  // the same on all ranks that share the device.
  std::vector<std::vector<typename dealii::DoFHandler<dim>::active_cell_iterator>> cells(
    dof_handler_fine.get_fe_collection().size());

  ConstrainedDoFsBuilder<Number> coarse_dofs_builder(constraints_coarse, partitioner_coarse);

  std::vector<dealii::types::global_dof_index> indices_fine, indices_coarse;

  for(auto const & cell : dof_handler_fine.active_cell_iterators())
    if(cell->is_locally_owned())
    {
      cells[cell->active_fe_index()].push_back(cell);

      auto const coarse_cell = cell->as_dof_handler_iterator(dof_handler_coarse);
      indices_coarse.resize(coarse_cell->get_fe().n_dofs_per_cell());
      coarse_cell->get_dof_indices(indices_coarse);
      for(auto const index : indices_coarse)
        coarse_dofs_builder.add(index);
    }

  coarse_dofs = coarse_dofs_builder.finalize();

  VectorHost<Number> valence(dof_handler_fine.locally_owned_dofs(),
                             dealii::DoFTools::extract_locally_relevant_dofs(dof_handler_fine),
                             dof_handler_fine.get_mpi_communicator());

  groups.clear();
  for(unsigned int fe_index = 0; fe_index < cells.size(); ++fe_index)
  {
    auto const & group_cells = cells[fe_index];

    auto const [first_cell, n_cells] = ranks.get_offset_and_sum(group_cells.size());
    if(n_cells == 0)
      continue;

    dealii::FiniteElement<dim> const & fe_fine = dof_handler_fine.get_fe(fe_index);
    // ranks without cells do not know the element on the coarse level
    unsigned int const fe_index_coarse = dealii::Utilities::MPI::max(
      group_cells.empty() ?
        0u :
        static_cast<unsigned int>(
          group_cells.front()->as_dof_handler_iterator(dof_handler_coarse)->active_fe_index()),
      ranks.get_communicator());
    dealii::FiniteElement<dim> const & fe_coarse = dof_handler_coarse.get_fe(fe_index_coarse);

    CellGroup group;
    group.n_cells       = ranks.is_owner() ? n_cells : 0;
    group.n_dofs_fine   = fe_fine.n_dofs_per_cell() / n_components;
    group.n_dofs_coarse = fe_coarse.n_dofs_per_cell() / n_components;

    auto const matrix =
      create_shared_view(ranks, group.matrix, "matrix", group.n_dofs_fine, group.n_dofs_coarse);
    if(is_vector_valued)
    {
      dealii::FullMatrix<double> projection(group.n_dofs_fine, group.n_dofs_coarse);
      dealii::FETools::get_projection_matrix(fe_coarse, fe_fine, projection);
      for(unsigned int i = 0; i < group.n_dofs_fine; ++i)
        for(unsigned int j = 0; j < group.n_dofs_coarse; ++j)
          matrix(i, j) = projection(i, j);
    }
    else
    {
      for(unsigned int i = 0; i < group.n_dofs_fine; ++i)
        for(unsigned int j = 0; j < group.n_dofs_coarse; ++j)
          matrix(i, j) = fe_coarse.shape_value_component(fe_coarse.component_to_system_index(0, j),
                                                         fe_fine.unit_support_point(
                                                           fe_fine.component_to_system_index(0, i)),
                                                         0);
    }
    matrix.copy_to_device(group.matrix);

    auto const dof_indices_fine = create_shared_view(
      ranks, group.dof_indices_fine, "dof_indices_fine", fe_fine.n_dofs_per_cell(), n_cells);
    auto const dof_indices_coarse = create_shared_view(
      ranks, group.dof_indices_coarse, "dof_indices_coarse", fe_coarse.n_dofs_per_cell(), n_cells);

    indices_fine.resize(fe_fine.n_dofs_per_cell());
    indices_coarse.resize(fe_coarse.n_dofs_per_cell());

    // number of a shape function in the cell
    auto const get_index = [&](dealii::FiniteElement<dim> const & fe,
                               unsigned int const                 component,
                               unsigned int const                 i) {
      return is_vector_valued ? i : fe.component_to_system_index(component, i);
    };

    std::size_t c = first_cell;
    for(auto const & cell : group_cells)
    {
      cell->get_dof_indices(indices_fine);
      cell->as_dof_handler_iterator(dof_handler_coarse)->get_dof_indices(indices_coarse);

      for(unsigned int d = 0; d < n_components; ++d)
      {
        for(unsigned int i = 0; i < group.n_dofs_fine; ++i)
        {
          auto const         index = indices_fine[get_index(fe_fine, d, i)];
          unsigned int const entry = d * group.n_dofs_fine + i;
          if(constraints_fine.is_constrained(index))
            dof_indices_fine(entry, c) = dealii::numbers::invalid_unsigned_int;
          else
          {
            dof_indices_fine(entry, c) = partitioner_fine.get_index(index);
            valence(index) += Number(1.0);
          }
        }
        for(unsigned int i = 0; i < group.n_dofs_coarse; ++i)
          dof_indices_coarse(d * group.n_dofs_coarse + i, c) =
            coarse_dofs_builder.get_index(indices_coarse[get_index(fe_coarse, d, i)]);
      }
      ++c;
    }
    dof_indices_fine.copy_to_device(group.dof_indices_fine);
    dof_indices_coarse.copy_to_device(group.dof_indices_coarse);

    if(is_vector_valued)
    {
      auto const copy_signs = [&](dealii::FiniteElement<dim> const &     fe,
                                  Kokkos::View<Number **, MemorySpace> & signs_device) {
        auto const signs =
          create_shared_view(ranks, signs_device, "signs", fe.n_dofs_per_cell(), n_cells);

        std::vector<double> signs_cell;
        std::size_t         cell_index = first_cell;
        for(auto const & cell : group_cells)
        {
          dealii::FETools::get_dof_sign_changes(
            fe, typename dealii::Triangulation<dim>::cell_iterator(cell), signs_cell);
          for(unsigned int i = 0; i < signs_cell.size(); ++i)
            signs(i, cell_index) = signs_cell[i];
          ++cell_index;
        }
        signs.copy_to_device(signs_device);
      };
      copy_signs(fe_fine, group.signs_fine);
      copy_signs(fe_coarse, group.signs_coarse);
    }

    groups.push_back(group);
  }

  valence.compress(dealii::VectorOperation::add);
  for(Number & value : valence)
    value = value > Number(0.5) ? Number(1.0) / value : Number(0.0);

  weights.reinit(partitioner_fine.get_partitioner());
  partitioner_fine.copy_to_device(weights, valence);
  weights.update_ghost_values();
}

template<int dim, typename Number>
template<bool prolongate>
void
PolynomialTransfer<dim, Number>::loop(VectorType & dst, VectorType const & src) const
{
  typedef Kokkos::TeamPolicy<ExecutionSpace> TeamPolicy;
  typedef typename TeamPolicy::member_type   TeamMember;
  typedef Kokkos::View<Number *,
                       typename ExecutionSpace::scratch_memory_space,
                       Kokkos::MemoryTraits<Kokkos::Unmanaged>>
    ScratchView;

  src.update_ghost_values();

  Number const * src_ptr = src.get_values();
  Number *       dst_ptr = dst.get_values();

  unsigned int const n_components = this->n_components;
  Number const *     weights      = this->weights.get_values();
  auto const         coarse_dofs  = this->coarse_dofs;

  for(CellGroup const & group : groups)
  {
    unsigned int const n_fine             = group.n_dofs_fine;
    unsigned int const n_coarse           = group.n_dofs_coarse;
    auto const         matrix             = group.matrix;
    auto const         dof_indices_fine   = group.dof_indices_fine;
    auto const         dof_indices_coarse = group.dof_indices_coarse;
    auto const         signs_src          = prolongate ? group.signs_coarse : group.signs_fine;
    auto const         signs_dst          = prolongate ? group.signs_fine : group.signs_coarse;
    bool const         has_signs          = group.signs_fine.size() > 0;

    unsigned int const n_src = (prolongate ? n_coarse : n_fine) * n_components;
    unsigned int const n_dst = (prolongate ? n_fine : n_coarse) * n_components;

    // The team size chosen automatically by Kokkos is slow on NVIDIA GPUs.
    bool constexpr is_device =
      not(std::is_same_v<ExecutionSpace, Kokkos::DefaultHostExecutionSpace>);
    TeamPolicy policy =
      is_device ? TeamPolicy(group.n_cells, 32) : TeamPolicy(group.n_cells, Kokkos::AUTO);
    policy.set_scratch_size(0, Kokkos::PerTeam(ScratchView::shmem_size(n_src)));

    Kokkos::parallel_for(
      "ExaDG::Portable::PolynomialTransfer", policy, KOKKOS_LAMBDA(TeamMember const & team_member) {
        int const         cell = team_member.league_rank();
        ScratchView const local(team_member.team_scratch(0), n_src);

        Kokkos::parallel_for(Kokkos::TeamThreadRange(team_member, n_src), [&](int const i) {
          Number value = 0.0;
          if constexpr(prolongate)
          {
            value = coarse_dofs.read(src_ptr, dof_indices_coarse(i, cell));
          }
          else
          {
            unsigned int const index = dof_indices_fine(i, cell);
            if(index != dealii::numbers::invalid_unsigned_int)
              value = src_ptr[index] * weights[index];
          }
          local(i) = has_signs ? value * signs_src(i, cell) : value;
        });
        team_member.team_barrier();

        Kokkos::parallel_for(Kokkos::TeamThreadRange(team_member, n_dst), [&](int const i) {
          if constexpr(prolongate)
          {
            unsigned int const index = dof_indices_fine(i, cell);
            if(index != dealii::numbers::invalid_unsigned_int)
            {
              unsigned int const row   = i % n_fine;
              unsigned int const begin = (i / n_fine) * n_coarse;

              Number sum = 0.0;
              for(unsigned int j = 0; j < n_coarse; ++j)
                sum += matrix(row, j) * local(begin + j);
              if(has_signs)
                sum *= signs_dst(i, cell);
              Kokkos::atomic_add(&dst_ptr[index], sum * weights[index]);
            }
          }
          else
          {
            unsigned int const column = i % n_coarse;
            unsigned int const begin  = (i / n_coarse) * n_fine;

            Number sum = 0.0;
            for(unsigned int j = 0; j < n_fine; ++j)
              sum += matrix(j, column) * local(begin + j);
            if(has_signs)
              sum *= signs_dst(i, cell);
            coarse_dofs.add(dst_ptr, dof_indices_coarse(i, cell), sum);
          }
        });
      });
  }
  Kokkos::fence();

  compress_add(dst);
  src.zero_out_ghost_values();
}

template<int dim, typename Number>
void
PolynomialTransfer<dim, Number>::prolongate_and_add(VectorType & dst, VectorType const & src) const
{
  loop<true>(dst, src);
}

template<int dim, typename Number>
void
PolynomialTransfer<dim, Number>::restrict_and_add(VectorType & dst, VectorType const & src) const
{
  loop<false>(dst, src);
}

template class PolynomialTransfer<2, float>;
template class PolynomialTransfer<2, double>;
template class PolynomialTransfer<3, float>;
template class PolynomialTransfer<3, double>;

} // namespace Portable
} // namespace ExaDG
