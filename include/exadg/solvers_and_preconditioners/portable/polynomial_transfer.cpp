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
#include <deal.II/fe/fe.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/portable/polynomial_transfer.h>

// C/C++
#include <map>
#include <vector>

namespace ExaDG
{
namespace Portable
{
template<int dim, typename Number>
void
PolynomialTransfer<dim, Number>::reinit(
  dealii::DoFHandler<dim> const &            dof_handler_fine,
  dealii::DoFHandler<dim> const &            dof_handler_coarse,
  dealii::AffineConstraints<Number> const &  constraints_fine,
  dealii::AffineConstraints<Number> const &  constraints_coarse,
  std::shared_ptr<Partitioner const> const & partitioner_fine,
  std::shared_ptr<Partitioner const> const & partitioner_coarse)
{
  AssertThrow(&dof_handler_fine.get_triangulation() == &dof_handler_coarse.get_triangulation(),
              dealii::ExcMessage("The transfer needs the same mesh on both levels."));

  n_components = dof_handler_fine.get_fe_collection().n_components();

  // one group of cells for each finite element (e.g. for different types of cells)
  std::map<unsigned int, std::vector<typename dealii::DoFHandler<dim>::active_cell_iterator>> cells;
  for(auto const & cell : dof_handler_fine.active_cell_iterators())
    if(cell->is_locally_owned())
      cells[cell->active_fe_index()].push_back(cell);

  ConstrainedDoFsBuilder<Number> coarse_dofs_builder(constraints_coarse, *partitioner_coarse);

  VectorHost<Number> valence(partitioner_fine);

  groups.clear();
  for(auto const & [fe_index, group_cells] : cells)
  {
    dealii::FiniteElement<dim> const & fe_fine = dof_handler_fine.get_fe(fe_index);
    dealii::FiniteElement<dim> const & fe_coarse =
      group_cells.front()->as_dof_handler_iterator(dof_handler_coarse)->get_fe();

    CellGroup group;
    group.n_cells       = group_cells.size();
    group.n_dofs_fine   = fe_fine.n_dofs_per_cell() / n_components;
    group.n_dofs_coarse = fe_coarse.n_dofs_per_cell() / n_components;

    group.matrix =
      Kokkos::View<Number **, MemorySpace>("matrix", group.n_dofs_fine, group.n_dofs_coarse);
    auto const matrix = Kokkos::create_mirror_view(group.matrix);
    for(unsigned int i = 0; i < group.n_dofs_fine; ++i)
      for(unsigned int j = 0; j < group.n_dofs_coarse; ++j)
        matrix(i, j) = fe_coarse.shape_value_component(fe_coarse.component_to_system_index(0, j),
                                                       fe_fine.unit_support_point(
                                                         fe_fine.component_to_system_index(0, i)),
                                                       0);
    Kokkos::deep_copy(group.matrix, matrix);

    group.dof_indices_fine = Kokkos::View<unsigned int **, MemorySpace>("dof_indices_fine",
                                                                        fe_fine.n_dofs_per_cell(),
                                                                        group.n_cells);
    group.dof_indices_coarse =
      Kokkos::View<unsigned int **, MemorySpace>("dof_indices_coarse",
                                                 fe_coarse.n_dofs_per_cell(),
                                                 group.n_cells);
    auto const dof_indices_fine   = Kokkos::create_mirror_view(group.dof_indices_fine);
    auto const dof_indices_coarse = Kokkos::create_mirror_view(group.dof_indices_coarse);

    std::vector<dealii::types::global_dof_index> indices_fine(fe_fine.n_dofs_per_cell());
    std::vector<dealii::types::global_dof_index> indices_coarse(fe_coarse.n_dofs_per_cell());

    for(unsigned int c = 0; c < group.n_cells; ++c)
    {
      auto const & cell = group_cells[c];
      cell->get_dof_indices(indices_fine);
      cell->as_dof_handler_iterator(dof_handler_coarse)->get_dof_indices(indices_coarse);

      for(unsigned int d = 0; d < n_components; ++d)
      {
        for(unsigned int i = 0; i < group.n_dofs_fine; ++i)
        {
          auto const         index = indices_fine[fe_fine.component_to_system_index(d, i)];
          unsigned int const entry = d * group.n_dofs_fine + i;
          if(constraints_fine.is_constrained(index))
            dof_indices_fine(entry, c) = dealii::numbers::invalid_unsigned_int;
          else
          {
            dof_indices_fine(entry, c) = partitioner_fine->global_to_local(index);
            valence.local_element(dof_indices_fine(entry, c)) += Number(1.0);
          }
        }
        for(unsigned int i = 0; i < group.n_dofs_coarse; ++i)
          dof_indices_coarse(d * group.n_dofs_coarse + i, c) = coarse_dofs_builder.get_index(
            indices_coarse[fe_coarse.component_to_system_index(d, i)]);
      }
    }
    Kokkos::deep_copy(group.dof_indices_fine, dof_indices_fine);
    Kokkos::deep_copy(group.dof_indices_coarse, dof_indices_coarse);

    groups.push_back(group);
  }

  coarse_dofs = coarse_dofs_builder.copy_to_device();

  valence.compress(dealii::VectorOperation::add);
  valence.update_ghost_values();
  weights                 = Kokkos::View<Number *, MemorySpace>("weights",
                                                partitioner_fine->locally_owned_size() +
                                                  partitioner_fine->n_ghost_indices());
  auto const weights_host = Kokkos::create_mirror_view(weights);
  for(unsigned int i = 0; i < weights_host.extent(0); ++i)
    weights_host(i) =
      valence.local_element(i) > Number(0.5) ? Number(1.0) / valence.local_element(i) : Number(0.0);
  Kokkos::deep_copy(weights, weights_host);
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
  auto const         weights      = this->weights;
  auto const         coarse_dofs  = this->coarse_dofs;

  for(CellGroup const & group : groups)
  {
    unsigned int const n_fine             = group.n_dofs_fine;
    unsigned int const n_coarse           = group.n_dofs_coarse;
    auto const         matrix             = group.matrix;
    auto const         dof_indices_fine   = group.dof_indices_fine;
    auto const         dof_indices_coarse = group.dof_indices_coarse;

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
              value = src_ptr[index] * weights(index);
          }
          local(i) = value;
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
              Kokkos::atomic_add(&dst_ptr[index], sum * weights(index));
            }
          }
          else
          {
            unsigned int const column = i % n_coarse;
            unsigned int const begin  = (i / n_coarse) * n_fine;

            Number sum = 0.0;
            for(unsigned int j = 0; j < n_fine; ++j)
              sum += matrix(j, column) * local(begin + j);
            coarse_dofs.add(dst_ptr, dof_indices_coarse(i, cell), sum);
          }
        });
      });
  }
  Kokkos::fence();

  dst.compress(dealii::VectorOperation::add);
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
