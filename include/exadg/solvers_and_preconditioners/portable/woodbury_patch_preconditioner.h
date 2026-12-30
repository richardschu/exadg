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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_WOODBURY_PATCH_PRECONDITIONER_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_WOODBURY_PATCH_PRECONDITIONER_H_

// ExaDG
#include <exadg/solvers_and_preconditioners/portable/augmented_operator.h>
#include <exadg/solvers_and_preconditioners/portable/batched_linear_algebra.h>
#include <exadg/solvers_and_preconditioners/portable/patch_preconditioner_base.h>
#include <exadg/utilities/profiler.h>

// C/C++
#include <algorithm>
#include <map>
#include <utility>
#include <vector>

namespace ExaDG
{
namespace Portable
{
/**
 * Patches with VertexPatchSolver::Woodbury for the operator A + gamma B^T M^{-1} B, see
 * create_patch_preconditioner() and AugmentedOperator.
 */
template<int dim, typename Number, typename NumberPatch>
class WoodburyPatchPreconditioner : public PatchPreconditionerBase<dim, Number, NumberPatch>
{
public:
  typedef PatchPreconditionerBase<dim, Number, NumberPatch> Base;
  typedef typename Base::VectorType                         VectorType;
  typedef typename Base::Values                             Values;
  typedef typename Base::MemorySpace                        MemorySpace;
  typedef typename Base::ExecutionSpace                     ExecutionSpace;

  WoodburyPatchPreconditioner(std::shared_ptr<AugmentedOperator<dim, Number>> augmented_operator,
                              dealii::MatrixFree<dim, Number> const &         matrix_free,
                              unsigned int const                              dof_index,
                              VertexPatchData const &                         data)
    : Base(augmented_operator,
           matrix_free,
           dof_index,
           PreconditionerSmoother::VertexPatch,
           data,
           2 /* conflict_hops */),
      augmented_operator(augmented_operator)
  {
    dealii::DoFHandler<dim> const & dof_handler = matrix_free.get_dof_handler(dof_index);

    CellColoring<dim> const coloring(dof_handler.get_triangulation(), false /* two_hops */);
    this->initialize_colors_of_cells(dof_handler, coloring);

    initialize_blocks(dof_handler);
    for(unsigned int color = 0; color < this->n_patch_colors; ++color)
      sets.push_back(create_set(this->patches.select(color)));

    solution_values = Values("woodbury_solution", block_numbers.extent(0) * block_size);
    rhs_values      = Values("woodbury_rhs", block_numbers.extent(0) * block_size);
  }

  void
  update() final
  {
    ProfilerScope const scope("Update patches (GPU)");

    this->compute_blocks(*augmented_operator->get_base_operator(),
                         [](unsigned int const, unsigned int const, Number const * const) {});
    {
      ProfilerScope const scope_cells("Invert cells");
      invert_matrices(this->cell_blocks);
    }
    {
      ProfilerScope const scope_assembly("Schur complements");
      compute_mass_matrices();
      DenseMatrices<NumberPatch> const products = compute_cell_matrices();
      for(PatchSet const & set : sets)
        assemble_schur_complements(set, products);
    }
    {
      ProfilerScope const scope_patches("Invert Schur complements");
      for(PatchSet const & set : sets)
        invert_matrices(set.schur_complements);
    }
  }

private:
  typedef typename Base::CellIterator CellIterator;

  /**
   * Patches whose problems are solved at the same time. The unknowns of a patch are the rows of all
   * cells Q with a block B_Qc for a cell c of the patch.
   */
  struct PatchSet
  {
    // cells of every patch
    Indices cell_offsets, cells;

    // For every cell of the patches: first entry in `positions`, which contains the first unknown
    // in the patch for every block of the cell.
    Indices position_offsets, positions;

    // cells Q of every patch
    Indices row_offsets, rows;

    // number of patches that contain a cell
    Indices multiplicities;

    // inverse of 1 / gamma M + B D^{-1} B^T for every patch
    DenseMatrices<NumberPatch> schur_complements;

    unsigned int max_size = 0;
  };

  /**
   * Blocks B_Qc of all cells c
   */
  void
  initialize_blocks(dealii::DoFHandler<dim> const & dof_handler)
  {
    RankGroup const & group = this->partitioner->get_group();

    block_size = augmented_operator->get_block_size().first;

    // Several ranks of the group may have the same ghost cells, and write the same numbers.
    unsigned int const n_cells = this->cell_partitioner->size();

    SharedView<Indices> const n_blocks(group, false /* pinned */, n_cells);

    auto const for_each_cell = [&](auto const & function) {
      for(auto const & cell : dof_handler.active_cell_iterators())
        if(cell->is_locally_owned() or (this->has_ghost_cells and cell->is_ghost()))
          function(this->get_cell_index(cell),
                   augmented_operator->get_blocks_of_column(cell->global_active_cell_index()));
    };

    for_each_cell(
      [&](unsigned int const cell, auto const & blocks) { n_blocks(cell) = blocks.size(); });
    n_blocks.synchronize();

    std::vector<unsigned int> offsets(1, 0);
    for(unsigned int cell = 0; cell < n_cells; ++cell)
      offsets.push_back(offsets.back() + n_blocks(cell));

    auto const offsets_shared = create_shared_view(group, block_offsets, "offsets", n_cells + 1);
    if(group.is_owner())
      for(unsigned int cell = 0; cell < n_cells + 1; ++cell)
        offsets_shared(cell) = offsets[cell];
    offsets_shared.copy_to_device(block_offsets);

    auto const numbers = create_shared_view(group, block_numbers, "numbers", offsets.back());
    for_each_cell([&](unsigned int const cell, auto const & blocks) {
      for(unsigned int b = 0; b < blocks.size(); ++b)
        numbers(offsets[cell] + b) = augmented_operator->get_block_number(blocks[b]);
    });
    numbers.copy_to_device(block_numbers);
  }

  PatchSet
  create_set(std::vector<unsigned int> const & selected) const
  {
    typedef std::vector<unsigned int> List;

    List n_cells, cells, n_positions, positions, n_rows, rows, sizes;
    for(unsigned int const p : selected)
    {
      std::map<dealii::types::global_cell_index, unsigned int> row_of_cell;
      for(CellIterator const & cell : this->patches.cells[p])
      {
        auto const & blocks =
          augmented_operator->get_blocks_of_column(cell->global_active_cell_index());
        for(auto const & block : blocks)
        {
          auto const [it, is_new] = row_of_cell.insert({block.row_cell, row_of_cell.size()});
          if(is_new)
            rows.push_back(augmented_operator->get_row_number(block.row_cell));
          positions.push_back(it->second * block_size);
        }
        cells.push_back(this->get_cell_index(cell));
        n_positions.push_back(blocks.size());
      }
      n_cells.push_back(this->patches.cells[p].size());
      n_rows.push_back(row_of_cell.size());
      sizes.push_back(row_of_cell.size() * block_size);
    }

    RankGroup const & group = this->partitioner->get_group();

    PatchSet set;
    set.cell_offsets     = gather_offsets(group, n_cells);
    set.cells            = gather(group, "patch_cells", cells);
    set.position_offsets = gather_offsets(group, n_positions);
    set.positions        = gather(group, "positions", positions);
    set.row_offsets      = gather_offsets(group, n_rows);
    set.rows             = gather(group, "patch_rows", rows);

    Indices const patch_sizes = gather(group, "patch_sizes", sizes);
    set.schur_complements.reinit("schur_complements", patch_sizes, patch_sizes);
    set.max_size = dealii::Utilities::MPI::max(
      sizes.empty() ? 0u : *std::max_element(sizes.begin(), sizes.end()), group.get_communicator());

    set.multiplicities = Indices("multiplicities", this->cell_sizes.extent(0));
    count_cells(set);

    return set;
  }

public:
  // public since lambda functions executed on the device can not be part of private functions

  static void
  count_cells(PatchSet const & set)
  {
    Kokkos::parallel_for(
      "ExaDG::Portable::WoodburyPatchPreconditioner::count_cells",
      Kokkos::RangePolicy<ExecutionSpace>(0, set.cells.extent(0)),
      KOKKOS_LAMBDA(int const i) { Kokkos::atomic_add(&set.multiplicities(set.cells(i)), 1u); });
    Kokkos::fence();
  }

  /**
   * Computes M from M^{-1}, which is the only given matrix.
   */
  void
  compute_mass_matrices()
  {
    auto const inverse = augmented_operator->get_inverse_mass_values();

    unsigned int const n = inverse.extent(0) / (std::size_t(block_size) * block_size);
    Indices const      sizes("mass_sizes", n);
    Kokkos::deep_copy(sizes, block_size);

    if(mass_matrices.size() != n)
      mass_matrices.reinit("mass_matrices", sizes, sizes);

    auto const values = mass_matrices.values;
    Kokkos::parallel_for(
      "ExaDG::Portable::WoodburyPatchPreconditioner::copy_inverse_mass",
      Kokkos::RangePolicy<ExecutionSpace>(0, values.extent(0)),
      KOKKOS_LAMBDA(int const i) { values(i) = inverse(i); });
    Kokkos::fence();
    invert_matrices(mass_matrices);
  }

  /**
   * Computes B_c D_c^{-1} B_c^T for every cell c, where B_c are all blocks B_Qc.
   */
  DenseMatrices<NumberPatch>
  compute_cell_matrices() const
  {
    unsigned int const n_cells = this->cell_sizes.extent(0);
    unsigned int const n_p     = block_size;
    unsigned int const n_u     = augmented_operator->get_block_size().second;

    auto const offsets = block_offsets;
    auto const numbers = block_numbers;
    auto const blocks  = augmented_operator->get_block_values();
    auto const inverse = this->cell_blocks;

    Indices const sizes("cell_matrix_sizes", n_cells);
    unsigned int  max_size = 0;
    Kokkos::parallel_reduce(
      "ExaDG::Portable::WoodburyPatchPreconditioner::sizes",
      Kokkos::RangePolicy<ExecutionSpace>(0, n_cells),
      KOKKOS_LAMBDA(int const c, unsigned int & max) {
        sizes(c) = (offsets(c + 1) - offsets(c)) * n_p;
        max      = max > sizes(c) ? max : sizes(c);
      },
      Kokkos::Max<unsigned int>(max_size));

    DenseMatrices<NumberPatch> products;
    products.reinit("cell_matrices", sizes, sizes);
    if(n_cells == 0)
      return products;

    typedef typename ExecutionSpace::scratch_memory_space ScratchSpace;
    typedef Kokkos::View<NumberPatch *, ScratchSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      ScratchValues;

    auto policy = create_batched_policy(n_cells);
    policy.set_scratch_size(1, Kokkos::PerTeam(ScratchValues::shmem_size(max_size * n_u)));
    typedef typename decltype(policy)::member_type Member;

    Kokkos::parallel_for(
      "ExaDG::Portable::WoodburyPatchPreconditioner::compute_cell_matrices",
      policy,
      KOKKOS_LAMBDA(Member const & member) {
        unsigned int const c      = member.league_rank();
        unsigned int const n      = sizes(c);
        NumberPatch *      result = products.get(c);

        auto const get_row = [&](unsigned int const i) {
          return blocks.data() + (std::size_t(numbers(offsets(c) + i / n_p)) * n_p + i % n_p) * n_u;
        };

        // B_c D_c^{-1}
        ScratchValues const left(member.team_scratch(1), n * n_u);
        NumberPatch const * D = inverse.get(c);
        Kokkos::parallel_for(Kokkos::TeamThreadRange(member, n), [&](unsigned int const i) {
          Number const * const row = get_row(i);
          Kokkos::parallel_for(Kokkos::ThreadVectorRange(member, n_u), [&](unsigned int const j) {
            NumberPatch sum = 0.0;
            for(unsigned int k = 0; k < n_u; ++k)
              sum += NumberPatch(row[k]) * D[k * n_u + j];
            left(i * n_u + j) = sum;
          });
        });
        member.team_barrier();

        Kokkos::parallel_for(Kokkos::TeamThreadRange(member, n), [&](unsigned int const i) {
          Kokkos::parallel_for(Kokkos::ThreadVectorRange(member, n), [&](unsigned int const j) {
            Number const * const row = get_row(j);
            NumberPatch          sum = 0.0;
            for(unsigned int k = 0; k < n_u; ++k)
              sum += left(i * n_u + k) * NumberPatch(row[k]);
            result[i * n + j] = sum;
          });
        });
      });
    Kokkos::fence();

    return products;
  }

  /**
   * Computes 1 / gamma M + B D^{-1} B^T for every patch, where the second part is the sum of the
   * matrices of the cells.
   */
  void
  assemble_schur_complements(PatchSet const &                   set,
                             DenseMatrices<NumberPatch> const & cell_matrices) const
  {
    if(set.schur_complements.size() == 0)
      return;

    Kokkos::deep_copy(set.schur_complements.values, NumberPatch(0.0));

    unsigned int const n_p           = block_size;
    NumberPatch const  inverse_gamma = 1.0 / augmented_operator->get_gamma();
    auto const         mass          = mass_matrices;

    auto const policy = create_batched_policy(set.schur_complements.size());
    typedef typename std::remove_const_t<decltype(policy)>::member_type Member;

    Kokkos::parallel_for(
      "ExaDG::Portable::WoodburyPatchPreconditioner::assemble_schur_complements",
      policy,
      KOKKOS_LAMBDA(Member const & member) {
        unsigned int const  patch  = member.league_rank();
        unsigned int const  n      = set.schur_complements.n_rows(patch);
        NumberPatch * const matrix = set.schur_complements.get(patch);

        unsigned int const first_row = set.row_offsets(patch);
        Kokkos::parallel_for(Kokkos::TeamThreadRange(member, n), [&](unsigned int const i) {
          unsigned int const        block = i / n_p;
          NumberPatch const * const row =
            mass.get(set.rows(first_row + block)) + std::size_t(i % n_p) * n_p;
          Kokkos::parallel_for(Kokkos::ThreadVectorRange(member, n_p), [&](unsigned int const j) {
            matrix[std::size_t(i) * n + block * n_p + j] = inverse_gamma * row[j];
          });
        });
        member.team_barrier();

        for(unsigned int k = set.cell_offsets(patch); k < set.cell_offsets(patch + 1); ++k)
        {
          unsigned int const         cell      = set.cells(k);
          unsigned int const         n_cell    = cell_matrices.n_rows(cell);
          NumberPatch const * const  values    = cell_matrices.get(cell);
          unsigned int const * const positions = set.positions.data() + set.position_offsets(k);

          Kokkos::parallel_for(Kokkos::TeamThreadRange(member, n_cell), [&](unsigned int const i) {
            NumberPatch * const row = matrix + std::size_t(positions[i / n_p] + i % n_p) * n;
            Kokkos::parallel_for(Kokkos::ThreadVectorRange(member, n_cell),
                                 [&](unsigned int const j) {
                                   row[positions[j / n_p] + j % n_p] += values[i * n_cell + j];
                                 });
          });
          member.team_barrier();
        }
      });
    Kokkos::fence();
  }

  /**
   * B_c D_c^{-1} b_c for all cells c of the patches
   */
  void
  compute_rhs(Number const * const src, PatchSet const & set) const
  {
    unsigned int const n_cells = this->cell_sizes.extent(0);
    if(n_cells == 0)
      return;

    unsigned int const n_p = block_size;
    unsigned int const n_u = augmented_operator->get_block_size().second;

    auto const offsets    = block_offsets;
    auto const numbers    = block_numbers;
    auto const blocks     = augmented_operator->get_block_values();
    auto const inverse    = this->cell_blocks;
    auto const first_dofs = this->first_dof_of_cell;
    auto const rhs        = rhs_values;

    typedef typename ExecutionSpace::scratch_memory_space ScratchSpace;
    typedef Kokkos::View<NumberPatch *, ScratchSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      ScratchValues;

    auto policy = create_batched_policy(n_cells);
    policy.set_scratch_size(0, Kokkos::PerTeam(ScratchValues::shmem_size(n_u)));
    typedef typename decltype(policy)::member_type Member;

    Kokkos::parallel_for(
      "ExaDG::Portable::WoodburyPatchPreconditioner::compute_rhs",
      policy,
      KOKKOS_LAMBDA(Member const & member) {
        unsigned int const c = member.league_rank();
        if(set.multiplicities(c) == 0)
          return;

        ScratchValues const x(member.team_scratch(0), n_u);
        multiply_matrix_vector<false>(
          member, inverse.get(c), n_u, n_u, NumberPatch(1.0), src + first_dofs(c), x.data());
        member.team_barrier();

        for(unsigned int b = offsets(c); b < offsets(c + 1); ++b)
          multiply_matrix_vector<false>(member,
                                        blocks.data() + std::size_t(numbers(b)) * n_p * n_u,
                                        n_p,
                                        n_u,
                                        NumberPatch(1.0),
                                        x.data(),
                                        rhs.data() + std::size_t(b) * n_p);
      });
  }

  /**
   * Solves the problems of all patches, and computes the sum of the solutions of all patches for
   * every block of the cells.
   */
  void
  solve_schur_complements(PatchSet const & set) const
  {
    if(set.max_size == 0 or set.schur_complements.size() == 0)
      return;

    unsigned int const n_p     = block_size;
    auto const         offsets = block_offsets;
    auto const         rhs     = rhs_values;
    auto const         sums    = solution_values;
    Kokkos::parallel_for(
      "ExaDG::Portable::WoodburyPatchPreconditioner::reset_solution",
      Kokkos::RangePolicy<ExecutionSpace>(0, sums.extent(0)),
      KOKKOS_LAMBDA(int const i) { sums(i) = NumberPatch(0.0); });

    typedef typename ExecutionSpace::scratch_memory_space ScratchSpace;
    typedef Kokkos::View<NumberPatch *, ScratchSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      ScratchValues;

    auto      policy        = create_batched_policy(set.schur_complements.size());
    int const n_bytes       = 2 * ScratchValues::shmem_size(set.max_size);
    int const scratch_level = n_bytes <= policy.scratch_size_max(0) ? 0 : 1;
    policy.set_scratch_size(scratch_level, Kokkos::PerTeam(n_bytes));
    typedef typename decltype(policy)::member_type Member;

    Kokkos::parallel_for(
      "ExaDG::Portable::WoodburyPatchPreconditioner::solve_schur_complements",
      policy,
      KOKKOS_LAMBDA(Member const & member) {
        unsigned int const patch = member.league_rank();
        unsigned int const n     = set.schur_complements.n_rows(patch);

        ScratchValues const b(member.team_scratch(scratch_level), n);
        ScratchValues const x(member.team_scratch(scratch_level), n);

        // calls function(position in the patch, position in the values of the cells)
        auto const for_each_entry = [&](auto const & function) {
          for(unsigned int k = set.cell_offsets(patch); k < set.cell_offsets(patch + 1); ++k)
          {
            unsigned int const         cell      = set.cells(k);
            unsigned int const         first     = offsets(cell);
            unsigned int const         n_blocks  = offsets(cell + 1) - first;
            unsigned int const * const positions = set.positions.data() + set.position_offsets(k);
            Kokkos::parallel_for(Kokkos::TeamVectorRange(member, n_blocks * n_p),
                                 [&](unsigned int const i) {
                                   function(positions[i / n_p] + i % n_p,
                                            std::size_t(first) * n_p + i);
                                 });
            member.team_barrier();
          }
        };

        Kokkos::parallel_for(Kokkos::TeamVectorRange(member, n),
                             [&](unsigned int const i) { b(i) = 0.0; });
        member.team_barrier();
        for_each_entry([&](unsigned int const i, std::size_t const j) { b(i) += rhs(j); });

        multiply_matrix_vector<false>(
          member, set.schur_complements.get(patch), n, n, NumberPatch(1.0), b.data(), x.data());
        member.team_barrier();

        for_each_entry(
          [&](unsigned int const i, std::size_t const j) { Kokkos::atomic_add(&sums(j), x(i)); });
      });
  }

  /**
   * D_c^{-1} (b_c - B_c^T y), summed over all patches
   */
  void
  compute_solution(Number * const dst, Number const * const src, PatchSet const & set) const
  {
    unsigned int const n_cells = this->cell_sizes.extent(0);
    if(n_cells == 0)
      return;

    unsigned int const n_p = block_size;
    unsigned int const n_u = augmented_operator->get_block_size().second;

    auto const offsets    = block_offsets;
    auto const numbers    = block_numbers;
    auto const blocks     = augmented_operator->get_block_values();
    auto const inverse    = this->cell_blocks;
    auto const first_dofs = this->first_dof_of_cell;
    auto const solution   = solution_values;

    typedef typename ExecutionSpace::scratch_memory_space ScratchSpace;
    typedef Kokkos::View<NumberPatch *, ScratchSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      ScratchValues;

    auto policy = create_batched_policy(n_cells);
    policy.set_scratch_size(0, Kokkos::PerTeam(ScratchValues::shmem_size(n_u)));
    typedef typename decltype(policy)::member_type Member;

    Kokkos::parallel_for(
      "ExaDG::Portable::WoodburyPatchPreconditioner::compute_solution",
      policy,
      KOKKOS_LAMBDA(Member const & member) {
        unsigned int const c = member.league_rank();
        if(set.multiplicities(c) == 0)
          return;

        NumberPatch const    multiplicity = set.multiplicities(c);
        Number const * const b            = src + first_dofs(c);

        ScratchValues const rhs(member.team_scratch(0), n_u);
        Kokkos::parallel_for(Kokkos::TeamVectorRange(member, n_u), [&](unsigned int const j) {
          NumberPatch sum = multiplicity * NumberPatch(b[j]);
          for(unsigned int block = offsets(c); block < offsets(c + 1); ++block)
          {
            Number const * const values =
              blocks.data() + std::size_t(numbers(block)) * n_p * n_u + j;
            for(unsigned int i = 0; i < n_p; ++i)
              sum -= NumberPatch(values[i * n_u]) * solution(std::size_t(block) * n_p + i);
          }
          rhs(j) = sum;
        });
        member.team_barrier();

        multiply_matrix_vector<false>(
          member, inverse.get(c), n_u, n_u, Number(1.0), rhs.data(), dst + first_dofs(c));
      });
    Kokkos::fence();
  }

private:
  void
  solve_patches(VectorType & dst, VectorType const & src, unsigned int const color) const final
  {
    PatchSet const & set = sets[color];

    Number const * const src_ptr = this->get_extended(src);
    Number * const       dst_ptr = this->begin_solution(dst).get_values();

    compute_rhs(src_ptr, set);
    solve_schur_complements(set);
    compute_solution(dst_ptr, src_ptr, set);

    this->finish_solution(dst);
  }

  std::shared_ptr<AugmentedOperator<dim, Number>> augmented_operator;

  // number of rows of the blocks B_Qc
  unsigned int block_size = 0;

  // blocks B_Qc for every locally owned or ghost cell c
  Indices block_offsets, block_numbers;

  DenseMatrices<NumberPatch> mass_matrices;

  // one set for the additive method, one set per color for the multiplicative ones
  std::vector<PatchSet> sets;

  // values for every row of the blocks of all cells c
  Values rhs_values, solution_values;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_WOODBURY_PATCH_PRECONDITIONER_H_ */
